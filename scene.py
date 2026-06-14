"""
Scene DSL: the constrained format the small model must emit.

The model never writes Three.js directly. It emits this JSON, which we then
validate + clamp + repair here, and compile to Three.js in compiler.py.
That separation is what keeps the live preview from ever breaking.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

log = logging.getLogger(__name__)

SHAPES = {
    "box", "sphere", "cylinder", "cone", "torus", "torusKnot", "plane",
    "tetrahedron", "icosahedron", "dodecahedron", "octahedron",
}
MATERIALS = {"standard", "basic", "phong", "wireframe"}
LIGHT_TYPES = {"ambient", "directional", "point"}
ANIM_TYPES = {"none", "rotate", "float", "orbit"}
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class Obj(BaseModel):
    shape: str = "box"
    position: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    scale: List[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    color: str = "#88ccff"
    material: str = "standard"
    metalness: float = 0.3
    roughness: float = 0.4
    emissive: str = "#000000"
    params: Dict[str, float] = Field(default_factory=dict)

    @field_validator("shape")
    @classmethod
    def _shape(cls, v: Any) -> str:
        v = str(v)
        return v if v in SHAPES else "box"

    @field_validator("material")
    @classmethod
    def _material(cls, v: Any) -> str:
        v = str(v)
        return v if v in MATERIALS else "standard"

    @field_validator("position", "rotation", "scale")
    @classmethod
    def _vec3(cls, v: Any, info) -> List[float]:
        fill = 1.0 if info.field_name == "scale" else 0.0
        out: List[float] = []
        try:
            for x in list(v)[:3]:
                out.append(float(x))
        except Exception:
            out = []
        while len(out) < 3:
            out.append(fill)
        return out

    @field_validator("color", "emissive")
    @classmethod
    def _hex(cls, v: Any, info) -> str:
        v = str(v)
        if HEX.match(v):
            return v
        return "#88ccff" if info.field_name == "color" else "#000000"

    @field_validator("metalness", "roughness")
    @classmethod
    def _unit(cls, v: Any) -> float:
        try:
            return _clamp(float(v), 0.0, 1.0)
        except Exception:
            return 0.4

    @field_validator("params")
    @classmethod
    def _params(cls, v: Any) -> Dict[str, float]:
        clean: Dict[str, float] = {}
        if isinstance(v, dict):
            for k, val in v.items():
                try:
                    clean[str(k)] = _clamp(float(val), -50.0, 50.0)
                except Exception:
                    continue
        return clean


class Light(BaseModel):
    type: str = "directional"
    color: str = "#ffffff"
    intensity: float = 1.0
    position: List[float] = Field(default_factory=lambda: [5.0, 8.0, 6.0])

    @field_validator("type")
    @classmethod
    def _type(cls, v: Any) -> str:
        v = str(v)
        return v if v in LIGHT_TYPES else "directional"

    @field_validator("color")
    @classmethod
    def _hex(cls, v: Any) -> str:
        v = str(v)
        return v if HEX.match(v) else "#ffffff"

    @field_validator("intensity")
    @classmethod
    def _intensity(cls, v: Any) -> float:
        try:
            return _clamp(float(v), 0.0, 10.0)
        except Exception:
            return 1.0

    @field_validator("position")
    @classmethod
    def _vec3(cls, v: Any) -> List[float]:
        out: List[float] = []
        try:
            for x in list(v)[:3]:
                out.append(float(x))
        except Exception:
            out = []
        while len(out) < 3:
            out.append(5.0)
        return out


class Animation(BaseModel):
    type: str = "rotate"
    speed: float = 1.0
    axis: str = "y"

    @field_validator("type")
    @classmethod
    def _type(cls, v: Any) -> str:
        v = str(v)
        return v if v in ANIM_TYPES else "rotate"

    @field_validator("speed")
    @classmethod
    def _speed(cls, v: Any) -> float:
        try:
            return _clamp(float(v), 0.0, 5.0)
        except Exception:
            return 1.0

    @field_validator("axis")
    @classmethod
    def _axis(cls, v: Any) -> str:
        v = str(v)
        return v if v in {"x", "y", "z"} else "y"


class Scene(BaseModel):
    background: str = "#0b0e14"
    objects: List[Obj] = Field(default_factory=list)
    lights: List[Light] = Field(default_factory=list)
    animation: Animation = Field(default_factory=Animation)

    @field_validator("background")
    @classmethod
    def _bg(cls, v: Any) -> str:
        v = str(v)
        return v if HEX.match(v) else "#0b0e14"


def extract_json(text: str) -> Optional[dict]:
    """Pull the first balanced JSON object out of a raw model response."""
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return None


def build_scene(data: Optional[dict]) -> Scene:
    """Validate/repair into a Scene, guaranteeing something renderable."""
    if not isinstance(data, dict):
        log.warning("build_scene: no valid dict, using empty scene")
        data = {}
    try:
        scene = Scene(**data)
    except Exception as e:
        log.warning("Scene validation failed (%s), falling back to default", type(e).__name__)
        scene = Scene()
    if not scene.objects:
        log.warning("build_scene: no objects, inserting default box")
        scene.objects = [Obj()]
    if not scene.lights:
        log.warning("build_scene: no lights, inserting defaults")
        scene.lights = [
            Light(type="ambient", intensity=0.5),
            Light(type="directional", intensity=1.1, position=[5, 8, 6]),
        ]
    return scene
