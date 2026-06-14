"""
ThreeGen — text -> JSON scene graph (tiny model) -> Three.js -> live preview + copy code.

Run locally:   MOCK=1 python app.py        (no model download, instant UI)
Run with model:        python app.py        (downloads MODEL_ID on first call)
On HF Spaces:  set the SDK to gradio; ZeroGPU handles the @gpu decorator.
"""
from __future__ import annotations

import json
import logging
import os

import gradio as gr

from compiler import compile_html, iframe
from llm import MAX_PROMPT_CHARS, mock_scene_json, run_llm
from scene import build_scene, extract_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

# ---- ZeroGPU decorator (no-op when `spaces` isn't installed / running local) ----
try:
    import spaces

    def gpu(fn):
        return spaces.GPU(duration=120)(fn)
except Exception:
    def gpu(fn):
        return fn


@gpu
def _generate_json(prompt: str) -> str:
    return run_llm(prompt)


EXAMPLES = [
    "a faceted crystal — one large icosahedron, electric blue, metallic",
    "a glowing wireframe torus knot on a black background",
    "a chunky cartoon mushroom: red dome sphere on a white cylinder stem",
    "a molten-gold torus knot, high metalness, low roughness",
    "three glowing neon-green cubes stacked into a tower",
    "a chrome icosahedron orbited by small glowing purple spheres",
    "a single low-poly diamond, cyan, slowly rotating",
    "a red wireframe sphere inside a larger blue wireframe sphere",
]


def generate(prompt: str, glow: bool, glow_strength: float, style: str, motion: str):
    prompt = (prompt or "").strip()
    if not prompt:
        return gr.update(), gr.update(), gr.update(), "Type a prompt first."
    if len(prompt) > MAX_PROMPT_CHARS:
        return gr.update(), gr.update(), gr.update(), f"Prompt too long — keep it under {MAX_PROMPT_CHARS} chars."

    try:
        raw = mock_scene_json(prompt) if os.environ.get("MOCK") else _generate_json(prompt)
        note = "Rendered."
    except Exception as e:
        log.error("LLM error, falling back to mock: %s", e, exc_info=True)
        raw = mock_scene_json(prompt)
        note = f"Fallback ({type(e).__name__})."

    scene = build_scene(extract_json(raw))
    if motion != "auto":
        scene.animation.type = motion
    html = compile_html(scene, glow=glow, glow_strength=glow_strength, style=style)
    pretty = json.dumps(scene.model_dump(), indent=2)
    return iframe(html), html, pretty, note


def _initial():
    raw = mock_scene_json("a glass torus knot floating in the dark")
    scene = build_scene(extract_json(raw))
    html = compile_html(scene)
    return iframe(html), html, json.dumps(scene.model_dump(), indent=2), "Demo scene."


_LOGO = os.path.exists("logo.png")

with gr.Blocks(title="ThreeGen", theme=gr.themes.Soft()) as demo:
    with gr.Row():
        if _LOGO:
            gr.Image("logo.png", height=64, show_label=False, container=False)
        gr.Markdown("# 🧊 ThreeGen — text → 3D, live preview, copy code")
    gr.Markdown(
        "A tiny model writes a JSON scene graph; we compile it to clean Three.js. "
        "Drag the preview to orbit. Copy the standalone HTML and open it anywhere."
    )

    with gr.Row():
        with gr.Column(scale=4):
            prompt = gr.Textbox(
                label="Describe a 3D scene", lines=3,
                placeholder="neon low-poly tree, slowly rotating",
            )
            btn = gr.Button("Generate", variant="primary")
            with gr.Row():
                glow = gr.Checkbox(label="Glow", value=True)
                glow_strength = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="Glow strength")
            with gr.Row():
                style = gr.Dropdown(
                    ["realistic", "flat", "wireframe", "toon"],
                    value="realistic", label="Style")
                motion = gr.Dropdown(
                    ["auto", "none", "rotate", "float", "orbit"],
                    value="auto", label="Motion")
            gr.Examples(examples=EXAMPLES, inputs=prompt)
            status = gr.Markdown("")

        with gr.Column(scale=6):
            with gr.Tabs():
                with gr.Tab("Preview"):
                    preview = gr.HTML()
                with gr.Tab("Code"):
                    code = gr.Code(
                        language="html",
                        label="Standalone HTML — save as scene.html and open",
                    )

    with gr.Accordion("Scene JSON (raw model output)", open=False):
        scene_json = gr.Code(language="json", label="scene graph")

    outputs = [preview, code, scene_json, status]
    btn.click(generate, [prompt, glow, glow_strength, style, motion], outputs)
    prompt.submit(generate, [prompt, glow, glow_strength, style, motion], outputs)
    demo.load(_initial, None, outputs)


if __name__ == "__main__":
    demo.launch()
