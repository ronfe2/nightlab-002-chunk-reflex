#!/usr/bin/env python3
"""Chunk Reflex local server: static web app + recording + ASR + LLM diagnosis proxy.
Usage: .venv/bin/python server.py [port]   (default 8765) -> http://127.0.0.1:8765/
Env:
  NL002_DATA_DIR    where recordings are stored (default ./data/recordings)
  NL002_ASR_PYTHON  python with mlx_audio installed (default sys.executable)
  NL002_ASR_MODEL   MLX model path or HF repo id
  NL002_LLM_URL     OpenAI-compatible chat endpoint (default http://127.0.0.1:18080/v1/chat/completions)
"""
import http.server, socketserver, json, os, sys, time, urllib.parse, pathlib, subprocess, urllib.request, threading

BASE = pathlib.Path(__file__).resolve().parent
WEB = BASE / "web"
DEMO = BASE / "demo"
DATA = pathlib.Path(os.environ.get("NL002_DATA_DIR", BASE / "data" / "recordings"))
DATA.mkdir(parents=True, exist_ok=True)
ASR_PY = os.environ.get("NL002_ASR_PYTHON", sys.executable)
LLM_URL = os.environ.get("NL002_LLM_URL", "http://127.0.0.1:18080/v1/chat/completions")
LLM_BASE = LLM_URL.rsplit("/v1/", 1)[0]
LLM_LOCK = threading.Lock()

DIAG_SYSTEM = """你是英语口语教学诊断教练（Chunk Reflex）。只诊断一条10秒内口语作答，不写作文、不给整段重写。
输入说明：文本是本地ASR转写，可能有识别错误、重复、犹豫词；不要把这些当作语言能力缺陷，也不要把合理停顿/风格差异当错误。如果某处转写可疑，标 asr_uncertain。
评分维度：
- Goal: 交际意图是否完整准确（pass/partial/fail），引用原话证据。
- Reflex: 只能基于给定时间指标/自评（没有就写 unavailable），不编造。
- Chunkiness: 只列真正不自然/啰嗦/逐词组织/搭配问题；style_only 的不要算缺陷。
- ONE Upgrade: 至多1个最有价值的可迁移改善点；如果没有值得改的，one_upgrade 必须为 null（No Upgrade）。
- Transfer: 围绕 one_upgrade 生成 3 题：direct_extraction、slot_or_context、independent_transfer。若 one_upgrade=null 则 transfer=null。
规则：
- 接受自然替代表达；不强制唯一答案。
- Goal 与表达质量必须分开判定：Goal 只看交际意图是否达成（听者能理解并完成意图即 pass，哪怕有搭配/重复/停顿问题）；语法搭配/冗余/逐字翻译/重复起头归入 Chunkiness，不得因此把 Goal 降为 partial。
- 可接受但不最惯用的说法（例：before Friday 表截止、I want to express my interest）属风格/精确度偏好，标 style_only，不得标 true_issue，也不得据此扣 Goal。
只输出一个 JSON 对象，字段名固定：
{"goal":{"status":"pass|partial|fail","reason":"中文一句","evidence":"引用原话"},
 "reflex":{"self_report":null,"note":"中文或unavailable"},
 "chunkiness":{"issues":[{"quote":"...","kind":"true_issue|asr_uncertain|style_only","label":"...","note":"中文"}],"natural_alternative_ok":true},
 "one_upgrade":{"original":"...","replacement":"...","full_sentence":"...","why":"中文一句"},
 "transfer":{"direct_extraction":"...","slot_or_context":"...","independent_transfer":"..."},
 "feedback_zh":"2-3句中文反馈"}"""


def repair_json_quotes(s):
    out=[]; i=0; ins=False
    while i < len(s):
        ch=s[i]
        if ch=='"' and (i==0 or s[i-1] != '\\'):
            if not ins: ins=True; out.append(ch)
            else:
                j=i+1
                while j<len(s) and s[j] in ' \t\r\n': j+=1
                if j>=len(s) or s[j] in ',}]' or s[j]==':': ins=False; out.append(ch)
                else: out.append('\\"')
        else: out.append(ch)
        i+=1
    return ''.join(out)


def parse_json(text):
    txt=(text or '').strip(); err=''
    i0=txt.find('{'); j0=txt.rfind('}')
    candidates=[txt]
    if i0>=0 and j0>i0:
        candidates += [txt[i0:j0+1], repair_json_quotes(txt[i0:j0+1])]
    for attempt in candidates:
        try: return json.loads(attempt), ''
        except Exception as e: err=str(e)
    return None, err


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw): super().__init__(*a, directory=str(WEB), **kw)
    def log_message(self, *a): pass

    def _json(self, obj, code=200):
        b=json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-store")
        self.end_headers(); self.wfile.write(b)

    def _file(self, f):
        if not f.is_file(): self.send_error(404); return
        data=f.read_bytes()
        ext=f.suffix.lower()
        ctype={'.wav':'audio/wav','.json':'application/json; charset=utf-8','.html':'text/html; charset=utf-8','.js':'application/javascript','.css':'text/css'}.get(ext,'application/octet-stream')
        self.send_response(200); self.send_header("Content-Type",ctype); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        u=urllib.parse.urlparse(self.path)
        if u.path=="/api/list":
            rows=[]
            idx=DATA/"index.jsonl"
            if idx.exists():
                for l in idx.read_text(errors="ignore").splitlines():
                    try: rows.append(json.loads(l))
                    except Exception: pass
            return self._json({"count":len(rows),"items":rows[-100:]})
        if u.path=="/api/units":
            return self._json(json.loads((DEMO/"demo_session.json").read_text())["units"])
        if u.path=="/api/llm_health":
            try:
                with urllib.request.urlopen(LLM_BASE+"/health", timeout=2) as r:
                    return self._json({"ok": r.status==200})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)})
        if u.path.startswith("/saved/"):
            f=(DATA/urllib.parse.unquote(u.path[len("/saved/"):])).resolve()
            if not str(f).startswith(str(DATA.resolve())): self.send_error(404); return
            return self._file(f)
        if u.path.startswith("/demo/"):
            f=(BASE/urllib.parse.unquote(u.path.lstrip("/"))).resolve()
            if not str(f).startswith(str(DEMO.resolve())): self.send_error(404); return
            return self._file(f)
        return super().do_GET()

    def do_POST(self):
        u=urllib.parse.urlparse(self.path); q=urllib.parse.parse_qs(u.query)
        n=int(self.headers.get("Content-Length","0")); body=self.rfile.read(n)
        if u.path=="/save":
            name="".join(c for c in q.get("name",["clip"])[0] if c.isalnum() or c in "-_.")[:64] or "clip"
            stamp=time.strftime("%Y%m%d-%H%M%S"); d=DATA/stamp; d.mkdir(exist_ok=True)
            (d/(name+".wav")).write_bytes(body)
            meta={"file":f"{stamp}/{name}.wav","name":name,"bytes":len(body),"at":time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "self_report":q.get("self_report",[""])[0][:500],"reaction_ms":q.get("reaction_ms",[""])[0][:20]}
            with open(DATA/"index.jsonl","a") as f: f.write(json.dumps(meta,ensure_ascii=False)+"\n")
            return self._json({"ok":True,"saved":meta["file"],"bytes":len(body),"url":"/saved/"+meta["file"]})
        if u.path=="/api/confirm":
            try:
                req=json.loads(body.decode() or "{}")
                rec={"at":time.strftime("%Y-%m-%dT%H:%M:%S"),"id":str(req.get("id",""))[:80],"text":str(req.get("text",""))[:2000],"status":str(req.get("status","confirmed"))[:40]}
                with open(DATA/"confirmations.jsonl","a") as f: f.write(json.dumps(rec,ensure_ascii=False)+"\n")
                return self._json({"ok":True,"saved":rec})
            except Exception as e:
                return self._json({"ok":False,"error":str(e)},500)
        if u.path=="/api/asr":
            try:
                req=json.loads(body.decode() or "{}"); rel=req.get("file","")
                f=(DATA/rel).resolve()
                if not str(f).startswith(str(DATA.resolve())) or not f.is_file():
                    return self._json({"ok":False,"error":"file not found"},404)
                lang=req.get("lang") or ("zh" if f.name.startswith("zh") else "en")
                p=subprocess.run([ASR_PY, str(BASE/"asr_once.py"), str(f), lang, "verbatim"], capture_output=True, text=True, timeout=300, cwd=str(BASE))
                lines=(p.stdout or "").strip().splitlines()
                res=json.loads(lines[-1]) if lines else {"ok":False,"error":"no output: "+(p.stderr or "")[-300:]}
                res["file"]=rel
                return self._json(res)
            except Exception as e:
                return self._json({"ok":False,"error":str(e)},500)
        if u.path=="/api/diagnose":
            try:
                req=json.loads(body.decode() or "{}")
                task=req.get("task",""); transcript=req.get("transcript",""); metrics=req.get("metrics",{}); self_report=req.get("self_report")
                user=(f"任务情境（10秒内作答）：{task}\nASR转写（verbatim）：{transcript}\n"
                      f"可观察时间指标：{json.dumps(metrics, ensure_ascii=False)}\n"
                      f"用户提取难度自评：{self_report if self_report not in (None,'') else '无'}\n请直接输出诊断 JSON（不要输出推理过程或多余文字）。")
                def call_once(max_tokens):
                    payload={"model":"local","messages":[{"role":"system","content":DIAG_SYSTEM},{"role":"user","content":user}],"temperature":0.2,"max_tokens":max_tokens}
                    rq=urllib.request.Request(LLM_URL,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
                    t0=time.perf_counter()
                    with urllib.request.urlopen(rq,timeout=600) as r: d=json.loads(r.read())
                    el=round(time.perf_counter()-t0,2)
                    ch=d["choices"][0]; content=ch["message"].get("content") or ""
                    parsed, err=parse_json(content)
                    return {"ok":parsed is not None,"parsed":parsed,"raw":content,"latency_sec":el,
                            "finish_reason":ch.get("finish_reason"),"truncated":ch.get("finish_reason")=="length",
                            "usage":d.get("usage",{}),"parse_error":err}
                attempts=1
                with LLM_LOCK:
                    res=call_once(3000)
                    if (not res["ok"]) or res["truncated"]:
                        attempts=2; res=call_once(4000)
                res["attempts"]=attempts
                return self._json(res)
            except Exception as e:
                return self._json({"ok":False,"error":f"LLM unavailable: {e}"},503)
        return self._json({"ok":False,"error":"not found"},404)


if __name__=="__main__":
    port=int(sys.argv[1]) if len(sys.argv)>1 else 8765
    socketserver.ThreadingTCPServer.allow_reuse_address=True
    with socketserver.ThreadingTCPServer(("127.0.0.1",port),H) as s:
        print(f"Chunk Reflex: http://127.0.0.1:{port}  (data -> {DATA})")
        s.serve_forever()
