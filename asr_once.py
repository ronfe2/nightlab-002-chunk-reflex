#!/usr/bin/env python3
"""Single-file ASR worker for Chunk Reflex.
Usage: python asr_once.py <audio.wav> [lang=en] [mode=verbatim]
Model: Cohere Transcribe 2.0 Nano (MLX bf16) by default; override with NL002_ASR_MODEL.
"""
import sys, json, time, os, wave
import numpy as np

DEFAULT_MODEL = "mlx-community/cohere-transcribe-2.0-nano-bf16"

def audio_metrics(path):
    w = wave.open(path); sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    dur = len(x) / sr; fl = int(0.02 * sr); n = len(x) // fl
    if n < 1:
        return {"dur": round(dur, 2), "speech_onset_sec": 0, "active_speech_sec": 0, "pause_count": 0}
    fr = x[:n * fl].reshape(n, fl)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1) + 1e-12) + 1e-9)
    th = max(db.max() - 35, -50); voiced = db > th; idx = np.where(voiced)[0]
    if len(idx) == 0:
        return {"dur": round(dur, 2), "speech_onset_sec": None, "active_speech_sec": 0, "pause_count": 0}
    onset = round(float(idx[0] * 0.02), 2); gaps = 0; run = 0
    for v in voiced[idx[0]:idx[-1] + 1]:
        if not v: run += 1
        else:
            if run * 0.02 >= 0.30: gaps += 1
            run = 0
    return {"dur": round(dur, 2), "speech_onset_sec": onset,
            "active_speech_sec": round(float(voiced.sum() * 0.02), 2), "pause_count": gaps}

def main():
    f = sys.argv[1]
    lang = sys.argv[2] if len(sys.argv) > 2 else "auto"
    mode = sys.argv[3] if len(sys.argv) > 3 else "verbatim"
    model_id = os.environ.get("NL002_ASR_MODEL", DEFAULT_MODEL)
    t0 = time.perf_counter()
    from mlx_audio.stt import load
    m = load(model_id)
    t1 = time.perf_counter()
    r = m.generate(f, language=lang, transcript_mode=mode, word_timestamps=True)
    t2 = time.perf_counter()
    words = []
    for seg in getattr(r, "segments", []) or []:
        for w in seg.get("words", []) or []:
            words.append({"w": w.get("word", w.get("text")), "s": round(float(w.get("start", 0)), 2),
                          "e": round(float(w.get("end", 0)), 2)})
    print(json.dumps({"ok": True, "text": r.text, "lang": lang, "mode": mode,
                      "load_sec": round(t1 - t0, 2), "infer_sec": round(t2 - t1, 2),
                      "audio": audio_metrics(f), "words": words}, ensure_ascii=False))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
