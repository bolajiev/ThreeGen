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
import re

import gradio as gr

from compiler import compile_html, iframe
from llm import MAX_PROMPT_CHARS, mock_scene_json, run_llm
from scene import TEMPLATES, build_scene, extract_json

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


_NESTED_SPHERE_PATTERNS = ("wireframe sphere inside", "sphere inside", "nested sphere")

# Detect "a <shape> badge with the text <WORD>" patterns deterministically.
# Group 1 = shape, group 2 = text word (converted to uppercase).
_BADGE_TEXT_RE = re.compile(
    r'\b(star|shield|hexagon|badge|heart)\b.{0,60}'
    r'\b(?:text|saying|word|label)\b\s*["\']?([A-Za-z0-9]{1,20})["\']?',
    re.IGNORECASE,
)


def _detect_badge_template(prompt: str):
    """Return (shape, text) if prompt matches badge-with-text, else (None, None)."""
    m = _BADGE_TEXT_RE.search(prompt)
    if m:
        return m.group(1).lower(), m.group(2).upper()
    return None, None


def generate(prompt: str, glow: bool, glow_strength: float, style: str, motion: str,
             lighting: str, shadows: bool):
    prompt = (prompt or "").strip()
    if not prompt:
        return gr.update(), gr.update(), gr.update(), "Type a prompt first.", None
    if len(prompt) > MAX_PROMPT_CHARS:
        return gr.update(), gr.update(), gr.update(), f"Prompt too long — keep it under {MAX_PROMPT_CHARS} chars.", None

    lo = prompt.lower()

    badge_shape, badge_text = _detect_badge_template(lo)
    if badge_shape and badge_text:
        scene = build_scene({
            "background": "#0d1117",
            "template": {
                "name": "badge_with_text",
                "shape": badge_shape,
                "text": badge_text,
            },
            "lights": [
                {"type": "ambient", "intensity": 0.4},
                {"type": "directional", "color": "#ffffff", "intensity": 2.0,
                 "position": [4, 6, 4]},
            ],
            "animation": {"type": "rotate", "speed": 0.5, "axis": "y"},
        })
        note = "Template (badge with text)."
    elif any(pat in lo for pat in _NESTED_SPHERE_PATTERNS):
        scene = build_scene({
            "background": "#0b0e14",
            "objects": [o.model_dump() for o in TEMPLATES["nested_spheres"]({})],
            "lights": [
                {"type": "ambient", "intensity": 0.5},
                {"type": "directional", "intensity": 1.3, "position": [5, 8, 6]},
            ],
            "animation": {"type": "rotate", "speed": 0.8, "axis": "y"},
        })
        note = "Template (nested spheres)."
    else:
        try:
            if os.environ.get("MOCK"):
                raw = mock_scene_json(prompt)
            else:
                raw = _generate_json(prompt)
                if extract_json(raw) is None:
                    log.warning("Bad JSON on first attempt — retrying")
                    raw = _generate_json(prompt)
            note = "Rendered."
        except Exception as e:
            log.error("LLM error, falling back to mock: %s", e, exc_info=True)
            raw = mock_scene_json(prompt)
            note = f"Fallback ({type(e).__name__})."

        parsed = extract_json(raw)
        if parsed is None:
            log.warning("Both LLM attempts returned bad JSON — using mock")
            raw = mock_scene_json(prompt)
            note = "Fallback (bad JSON)."
            parsed = extract_json(raw)

        scene = build_scene(parsed)

    if motion != "auto":
        scene.animation.type = motion
    html = compile_html(scene, glow=glow, glow_strength=glow_strength,
                        style=style, lighting=lighting, shadows=shadows)
    pretty = json.dumps(scene.model_dump(), indent=2)
    return iframe(html), html, pretty, note, scene


def rerender(scene, glow: bool, glow_strength: float, style: str, motion: str,
             lighting: str, shadows: bool):
    if scene is None:
        return gr.update(), gr.update(), "Generate a scene first."
    if motion != "auto":
        s = scene.model_copy(deep=True)
        s.animation.type = motion
    else:
        s = scene
    html = compile_html(s, glow=glow, glow_strength=glow_strength,
                        style=style, lighting=lighting, shadows=shadows)
    return iframe(html), html, "Re-rendered."


def _initial():
    raw = mock_scene_json("a glass torus knot floating in the dark")
    scene = build_scene(extract_json(raw))
    html = compile_html(scene)
    return iframe(html), html, json.dumps(scene.model_dump(), indent=2), "Demo scene.", scene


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
            with gr.Row():
                lighting = gr.Dropdown(
                    ["studio", "soft", "neon", "dramatic"],
                    value="studio", label="Lighting")
                shadows = gr.Checkbox(label="Shadows", value=True)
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

    scene_state = gr.State(None)

    gen_inputs  = [prompt, glow, glow_strength, style, motion, lighting, shadows]
    gen_outputs = [preview, code, scene_json, status, scene_state]
    btn.click(generate, gen_inputs, gen_outputs)
    prompt.submit(generate, gen_inputs, gen_outputs)
    demo.load(_initial, None, gen_outputs)

    re_inputs  = [scene_state, glow, glow_strength, style, motion, lighting, shadows]
    re_outputs = [preview, code, status]
    style.change(rerender, re_inputs, re_outputs)
    motion.change(rerender, re_inputs, re_outputs)
    lighting.change(rerender, re_inputs, re_outputs)
    shadows.change(rerender, re_inputs, re_outputs)
    glow.change(rerender, re_inputs, re_outputs)
    glow_strength.change(rerender, re_inputs, re_outputs)


if __name__ == "__main__":
    demo.launch()
