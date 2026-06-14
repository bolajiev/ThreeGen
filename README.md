---
title: ThreeGen
emoji: 🧊
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
---

# 🧊 ThreeGen

Text → 3D. A small model writes a **JSON scene graph**; a deterministic compiler
turns it into clean **Three.js** with a **live preview** and **copy-code**.

Built for the Build Small Hackathon — the whole point is that a *tiny* model
(default `Qwen/Qwen2.5-Coder-1.5B-Instruct`) only has to emit a narrow, validated
format. The compiler does the rest, so the preview never breaks on a bad token.

## Why it's reliable
```
prompt → small model → scene JSON → validate/clamp/repair → compile → Three.js
```
The model never writes Three.js directly (small models hallucinate the API).
It emits the constrained schema in `scene.py`, we repair anything off, and
`compiler.py` emits guaranteed-valid code. Preview and "copy code" use the
*same* HTML string, so what you see is what you copy.

## Run
```bash
pip install -r requirements.txt

# Fast UI iteration, no model download, no GPU:
MOCK=1 python app.py

# Real model (downloads on first generate):
python app.py
```

## Pick the model
Set `MODEL_ID` to trade size for quality:
```bash
MODEL_ID=Qwen/Qwen2.5-Coder-0.5B-Instruct python app.py   # smallest, best pitch (fine-tune first)
MODEL_ID=Qwen/Qwen2.5-Coder-1.5B-Instruct python app.py   # default, works out of the box
MODEL_ID=Qwen/Qwen2.5-Coder-3B-Instruct  python app.py   # safety net
```
Recommended order: ship 1.5B → if time allows, fine-tune 0.5B on synthetic
prompt→JSON pairs and swap it in as the headline.

## Deploy to HF Spaces
- SDK: **gradio**. Hardware: **ZeroGPU** (the `@gpu` decorator in `app.py` is a
  no-op locally and a `spaces.GPU` call on Spaces).
- Files map 1:1 to a Space repo. `app.py` is the entrypoint.

## Files
| file | role |
|---|---|
| `scene.py` | the scene DSL schema + validation/repair |
| `llm.py` | model load, JSON generation, mock fallback |
| `compiler.py` | scene → standalone Three.js HTML + iframe preview |
| `app.py` | Gradio UI wiring it together |
| `CLAUDE_CODE_BRIEF.md` | what to build next, for Claude Code |

## Notes
- If the preview ever renders blank, remove `allow-same-origin` (or the whole
  `sandbox` attribute) from `iframe()` in `compiler.py` — some browsers gate
  module imports inside sandboxed data-URI frames.
- The "Code" tab is a complete `.html` file: save it, double-click, done.
