# Chunk Reflex (NightLab NL-002)

**Turn the English you know into the English you actually use.**

Chunk Reflex is a local-first English speaking experiment: it mines your real expression needs, diagnoses short spoken answers, and drills one targeted "chunk upgrade" at a time until you can produce it in a fresh situation without being told which structure to use.

Status: **v0.1.0** — a three-hour NightLab prototype frozen for publication. Not a commercial product; long-term learning gains have **not** been scientifically validated.

![Chunk Reflex demo screenshot](docs/demo-screenshot.png)

## The real problem

Many learners (the author included) can read and understand a lot of English, yet freeze in the first seconds of real speech:

- they know a word or grammar rule, but cannot *retrieve it in time* under 10-second pressure;
- Chinese-to-English word-by-word assembly produces phrasing such as *"I very interest this job"* or *"please send before Friday arrives"*;
- generic courses are not about *their* recurring communicative intents, so they memorize answers they never use.

Chunk Reflex treats speaking as **chunk retrieval under time pressure**, not vocabulary translation. It focuses on *transferable* expression mechanisms (e.g. `be interested in ...`, `I agree with you, but let's talk through the details.`, `Could we move it to ...? Would that work for you?`) rather than one canonical answer.

## Two loops

```
Slow loop (personal demand → teaching material)
  real personal speech/text  →  expression-intent families (Chunk Bank)
  →  cross-language differences & common Chinese-English traps  →  targeted drills

Fast loop (daily training)
  scenario prompt → timed spoken answer (10 s soft target)
  → ASR (verbatim) → diagnosis: Goal / Reflex / Chunkiness / ONE Upgrade
  → targeted practice (imitation → extraction → slot → variant → interleaved)
  → independent transfer → before/after comparison
```

## How it works

| Component | Choice | Notes |
|---|---|---|
| ASR | **Cohere Transcribe 2.0 Nano** MLX bf16 via **mlx-audio** | 0.45B, verbatim mode keeps fillers/repetitions, word timestamps |
| Local LLM | Any OpenAI-compatible local endpoint; tested with **llama.cpp + Qwen4-35B-A3B GGUF** | slow (~20–45 s/answer), used as async/batch coach, not realtime |
| TTS | macOS `say` (demo audio) or none | zero-cost, offline; no local neural TTS required for core loop |
| Deterministic chunk check | regex rules per training unit | instant per-exercise feedback; reports **structure hit**, explicitly *not* semantic correctness |

### Diagnosis contract
Each answer is diagnosed along five dimensions, inheriting the Goal / Fluency / ONE Upgrade philosophy:

- **Goal** — was the communicative intent achieved? (kept strictly separate from surface quality)
- **Reflex** — observable timing: speech onset, duration, pauses (self-report optional)
- **Chunkiness** — unnatural phrasing, redundancy, word-by-word assembly; explicitly distinguishes `true_issue`, `asr_uncertain`, `style_only`
- **ONE Upgrade** — at most one transferable improvement; `No Upgrade` is allowed when the answer is already natural
- **Transfer** — new-context tasks generated around that upgrade

Other principles: no reference answer before answering; natural alternatives are accepted; filler words / ASR errors / reasonable pauses are not treated as ability deficits.

### Training ladder per unit
`imitation → direct extraction ×2 → slot substitution ×2 → contextual variants ×2 → interleaved extraction → independent transfer`
Independent transfer shows no answer and does not name the target chunk. Missing a target structure in a practice item is **not** marked wrong — it may be a natural alternative.

## Install & run

Requires macOS (Apple Silicon for MLX), Python 3.12, `uv` (or any venv tool), and git.

```bash
# 1) environment (pinned mlx-audio commit containing Cohere Transcribe 2 support)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  "mlx-audio @ git+https://github.com/Blaizzy/mlx-audio.git@41fef3e98702bf59c75f2994a6227afdffefa62d"
# 2) ASR model is downloaded from Hugging Face on first use (≈0.9 GB):
#    mlx-community/cohere-transcribe-2.0-nano-bf16
#    override with NL002_ASR_MODEL=/path/to/local/model
# 3) start the local web app
.venv/bin/python server.py 8765
# open http://127.0.0.1:8765/
```

For live LLM diagnosis, start any local OpenAI-compatible chat server and point `NL002_LLM_URL` at it (default `http://127.0.0.1:18080/v1/chat/completions`). Our tested setup:

```bash
# llama.cpp (MIT) with a quantized Qwen4-35B-A3B GGUF, single slot, 8k context
llama-server -m /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --host 127.0.0.1 --port 18080 --ctx-size 8192 --n-gpu-layers 999 --jinja --no-webui
```

Optional env vars: `NL002_DATA_DIR` (recordings, default `./data/recordings`), `NL002_ASR_PYTHON` (python with mlx-audio), `NL002_ASR_MODEL`, `NL002_LLM_URL`.

Privacy: recordings, transcripts and confirmations stay under `data/` (git-ignored). Nothing is sent to external APIs; ASR runs locally via MLX and diagnosis talks only to your local LLM endpoint.

## Demo data (synthetic, original)

The bundled page preloads `demo/demo_session.json`: three **synthetic** demo answers + macOS-TTS demo audio + three training units (9 exercises each). Their diagnoses were generated by a local Qwen4-35B-A3B model on those demo texts. Nothing in `demo/` is a real user recording or real user transcript. You can record your own answers; they are stored only on your machine.

## Measured performance & known limitations

Measured on a MacBook Pro M3 Max (40-core GPU, 64 GB RAM), 2026-12-14:

- **ASR (Nano, MLX bf16)**: first load ~1.8–2.0 s cold, ~0.25 s warm; short English clips 0.07–0.15 s inference; 6.2 s Chinese 0.21 s; 110 s Chinese 1.13 s; peak RSS ~1.0–1.2 GB.
- **Word timestamps**: matched synthetic ground-truth word boundaries within 20–31 ms; verbatim preserved fillers/repetitions, clean mode removed them.
- **Local LLM (Qwen4-35B-A3B Q4_K_M via llama.cpp)**: model load ~11.7 s, resident memory ≈24 GiB; diagnosis 17.6–44.9 s per answer (mean ~35 s) — **the main UX bottleneck**.
- **Deterministic practice check**: instant; a regex "structure hit" is a rough proxy, not a measure of meaning.

Known limits:
- LLM diagnosis is slow and memory-heavy; not always-on realtime.
- Fixed slot drills can degrade into mechanical repetition; 9 exercises per unit is fixed in v0.1.0 and should become adaptive.
- Deterministic rule feedback is shallow compared with LLM teaching feedback.
- Long-term retention/transfer has **not** been validated; observed improvements are single-session and anecdotal.
- The first recording UI used a hard 10 s cutoff; later versions use a 10 s soft target / 20 s hard cap.

## NightLab context

NightLab NL-002 was built in about 3 hours across five phases: P0 environment & asset audit, P1 corpus/chunk-bank & first diagnosis validation, P2 real recordings & minimal training loop, P3 real-user trial, P4 stability fixes & practice reinforcement, P5 publication. Phases were driven by one real user's recordings (kept private, not in this repository) and one local design partner (the author). Real measurements, personal experience feedback, and unverified learning claims are kept separate.

## License

Code and demo materials: MIT (see `LICENSE`). Third-party dependencies and design acknowledgements: `THIRD_PARTY_NOTICES.md`.

<!-- nightlab:begin -->

---

![夜航 NightLab](assets/NightLab-banner.png)

**NightLab is the part of my weekend I save for curiosity.**

I pick a question I keep coming back to and spend a few evening hours building something with AI that I can try for myself. I run it on my own computer whenever I can. At the end of the weekend, I share what I made, what went wrong, and what I still haven’t figured out.

I follow my curiosity from one project to the next. If you’re curious too, welcome aboard.

[001 · PlayerScope](https://github.com/ronfe2/nightlab-001-playerscope) · [002 · Chunk Reflex](https://github.com/ronfe2/nightlab-002-chunk-reflex) · [003 · MoodFM](https://github.com/ronfe2/nightlab-003-moodfm)

<!-- nightlab:end -->
