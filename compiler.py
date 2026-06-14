"""
Deterministic compiler: validated Scene -> clean, standalone Three.js HTML.

The SAME html string is used for both the live preview (wrapped in an iframe)
and the "copy code" tab, so what the user sees is exactly what they copy.
"""
from __future__ import annotations

import base64
from typing import Any

from scene import Animation, LayoutGrid, LayoutRow, LayoutStack, Obj, Scene, _shape_extent


def _col_str(color: str) -> str:
    """Wrap a sanitized color value for JS: 'new THREE.Color("<value>")'."""
    return f'new THREE.Color("{color}")'


def geometry_js(o: Obj) -> str:
    p = o.params or {}
    def g(k: str, d: float) -> float:
        return float(p.get(k, d))

    s = o.shape
    if s == "box":
        return f"new THREE.BoxGeometry({g('width', 1)}, {g('height', 1)}, {g('depth', 1)})"
    if s == "sphere":
        return f"new THREE.SphereGeometry({g('radius', 0.6)}, 32, 16)"
    if s == "cylinder":
        return (f"new THREE.CylinderGeometry({g('radiusTop', 0.5)}, "
                f"{g('radiusBottom', 0.5)}, {g('height', 1)}, 32)")
    if s == "cone":
        return f"new THREE.ConeGeometry({g('radius', 0.5)}, {g('height', 1)}, 32)"
    if s == "torus":
        return f"new THREE.TorusGeometry({g('radius', 0.5)}, {g('tube', 0.2)}, 16, 48)"
    if s == "torusKnot":
        return f"new THREE.TorusKnotGeometry({g('radius', 0.5)}, {g('tube', 0.15)}, 100, 16)"
    if s == "plane":
        return f"new THREE.PlaneGeometry({g('width', 5)}, {g('height', 5)})"
    poly = {
        "tetrahedron": "TetrahedronGeometry",
        "icosahedron": "IcosahedronGeometry",
        "dodecahedron": "DodecahedronGeometry",
        "octahedron": "OctahedronGeometry",
    }
    if s in poly:
        return f"new THREE.{poly[s]}({g('radius', 0.6)}, 0)"
    if s == "capsule":
        return f"new THREE.CapsuleGeometry({g('radius', 0.4)}, {g('length', 1.0)}, 8, 16)"
    if s == "ring":
        return f"new THREE.RingGeometry({g('innerRadius', 0.3)}, {g('outerRadius', 0.6)}, 32)"
    if s == "circle":
        return f"new THREE.CircleGeometry({g('radius', 0.6)}, 32)"
    if s == "tube":
        r = g('radius', 0.1)
        return (
            f"(()=>{{ const _c=new THREE.CatmullRomCurve3(["
            f"new THREE.Vector3(-0.4,-0.6,0),"
            f"new THREE.Vector3(0.4,-0.2,0),"
            f"new THREE.Vector3(-0.4,0.2,0),"
            f"new THREE.Vector3(0.4,0.6,0)"
            f"]); return new THREE.TubeGeometry(_c,64,{r},12,false); }})()"
        )
    if s == "roundedBox":
        return (f"new RoundedBoxGeometry({g('width', 1.0)}, {g('height', 1.0)}, "
                f"{g('depth', 1.0)}, 4, {g('radius', 0.1)})")
    return "new THREE.BoxGeometry(1, 1, 1)"


def material_js(o: Obj, style: str = "realistic") -> str:
    col = _col_str(o.color)
    emi = _col_str(o.emissive)
    if style == "wireframe":
        return f"new THREE.MeshStandardMaterial({{ color: {col}, wireframe: true }})"
    if style == "toon":
        return f"new THREE.MeshToonMaterial({{ color: {col}, emissive: {emi} }})"
    if style == "flat":
        return (f"new THREE.MeshStandardMaterial({{ color: {col}, emissive: {emi}, "
                f"metalness: {o.metalness}, roughness: {o.roughness}, flatShading: true }})")
    # realistic — honour per-object material field
    if o.material == "basic":
        return f"new THREE.MeshBasicMaterial({{ color: {col} }})"
    if o.material == "phong":
        return f"new THREE.MeshPhongMaterial({{ color: {col}, emissive: {emi}, shininess: 80 }})"
    if o.material == "wireframe":
        return f"new THREE.MeshStandardMaterial({{ color: {col}, wireframe: true }})"
    return (f"new THREE.MeshStandardMaterial({{ color: {col}, emissive: {emi}, "
            f"metalness: {o.metalness}, roughness: {o.roughness} }})")


def objects_js(scene: Scene, style: str = "realistic") -> str:
    lines = []
    for i, o in enumerate(_flatten(scene.objects)):
        px, py, pz = o.position
        rx, ry, rz = o.rotation
        sx, sy, sz = o.scale
        lines += [
            f"const mesh{i} = new THREE.Mesh({geometry_js(o)}, {material_js(o, style)});",
            f"mesh{i}.position.set({px}, {py}, {pz});",
            f"mesh{i}.rotation.set({rx}, {ry}, {rz});",
            f"mesh{i}.scale.set({sx}, {sy}, {sz});",
            f"group.add(mesh{i});",
        ]
    return "\n      ".join(lines)


def lights_js(scene: Scene) -> str:
    lines = []
    for l in scene.lights:
        c = f'"{l.color}"'
        x, y, z = l.position
        if l.type == "ambient":
            lines.append(f"scene.add(new THREE.AmbientLight({c}, {l.intensity}));")
        elif l.type == "point":
            lines.append(
                f"{{ const L = new THREE.PointLight({c}, {l.intensity}); "
                f"L.position.set({x}, {y}, {z}); scene.add(L); }}")
        else:
            lines.append(
                f"{{ const L = new THREE.DirectionalLight({c}, {l.intensity}); "
                f"L.position.set({x}, {y}, {z}); scene.add(L); }}")
    return "\n      ".join(lines)


def animation_js(a: Animation) -> str:
    if a.type == "none":
        return ""
    if a.type == "rotate":
        return f"group.rotation.{a.axis} += 0.01 * {a.speed};"
    if a.type == "float":
        return f"group.position.y = Math.sin(t * {a.speed}) * 0.3;"
    if a.type == "orbit":
        return (f"group.rotation.y += 0.01 * {a.speed}; "
                f"group.position.x = Math.sin(t * {a.speed}) * 0.5;")
    return ""


# ---- Layout resolver: flattens containers into positioned Obj list ----

def _node_axis_size(node: Any, axis: int) -> float:
    """Estimate the bounding-box size of a node along one axis (0=x,1=y,2=z)."""
    if isinstance(node, Obj):
        return _shape_extent(node.shape, node.params)[axis]
    if isinstance(node, LayoutStack):
        ai = {"x": 0, "y": 1, "z": 2}.get(node.axis, 1)
        sizes = [_node_axis_size(c, ai) for c in node.children]
        return sum(sizes) + max(0, len(sizes) - 1) * node.gap if sizes else 1.0
    return 1.0


def _flatten(items: list, ox: float = 0.0, oy: float = 0.0, oz: float = 0.0) -> list:
    """Recursively resolve layout containers into a flat list of positioned Obj."""
    result = []
    for item in items:
        if isinstance(item, Obj):
            result.append(item.model_copy(update={
                "position": [item.position[0] + ox,
                             item.position[1] + oy,
                             item.position[2] + oz]
            }))
        elif isinstance(item, LayoutStack):
            result.extend(_flatten_stack(item, ox, oy, oz))
        elif isinstance(item, LayoutRow):
            # Row = stack along x
            fake = LayoutStack(axis="x", gap=item.gap,
                               position=item.position, children=item.children)
            result.extend(_flatten_stack(fake, ox, oy, oz))
        elif isinstance(item, LayoutGrid):
            result.extend(_flatten_grid(item, ox, oy, oz))
    return result


def _flatten_stack(stack: LayoutStack, ox: float, oy: float, oz: float) -> list:
    ai = {"x": 0, "y": 1, "z": 2}.get(stack.axis, 1)
    base = [stack.position[0] + ox, stack.position[1] + oy, stack.position[2] + oz]
    sizes = [_node_axis_size(c, ai) for c in stack.children]
    total = sum(sizes) + max(0, len(sizes) - 1) * stack.gap
    cursor = -total / 2.0
    result = []
    for child, size in zip(stack.children, sizes):
        off = list(base)
        off[ai] += cursor + size / 2.0
        cursor += size + stack.gap
        result.extend(_flatten([child], *off))
    return result


def _flatten_grid(grid: LayoutGrid, ox: float, oy: float, oz: float) -> list:
    base = [grid.position[0] + ox, grid.position[1] + oy, grid.position[2] + oz]
    cols = max(1, grid.cols)
    rows = (len(grid.children) + cols - 1) // cols
    sx = -(cols - 1) * grid.gap_x / 2.0
    sz = -(rows - 1) * grid.gap_z / 2.0
    result = []
    for i, child in enumerate(grid.children):
        off = [base[0] + sx + (i % cols) * grid.gap_x,
               base[1],
               base[2] + sz + (i // cols) * grid.gap_z]
        result.extend(_flatten([child], *off))
    return result


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ThreeGen preview</title>
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; background: __BG__; }
  canvas { display: block; }
</style>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<script type="module">
  import * as THREE from 'three';
  import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
  import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
  import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
  import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
  import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('__BG__');

  const camera = new THREE.PerspectiveCamera(
    50, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(3, 2, 4);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  document.body.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  const group = new THREE.Group();
  scene.add(group);

  // ---- lights ----
      __LIGHTS__

  // ---- objects ----
      __OBJECTS__

  // ---- auto-frame camera to scene ----
  const box = new THREE.Box3().setFromObject(group);
  if (!box.isEmpty()) {
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z) || 1;
    const fov = camera.fov * (Math.PI / 180);
    const dist = (maxDim / 2) / Math.tan(fov / 2) * 1.6;
    camera.position.set(center.x + dist * 0.7,
                        center.y + dist * 0.45,
                        center.z + dist);
    camera.near = dist / 100;
    camera.far = dist * 100;
    camera.updateProjectionMatrix();
    controls.target.copy(center);
    controls.update();
  }

  // ---- bloom post-processing ----
  const USE_BLOOM = __USE_BLOOM__;
  const BLOOM_STRENGTH = __BLOOM_STRENGTH__;
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    BLOOM_STRENGTH,
    0.4,   // radius
    0.0    // threshold (0 = everything blooms a little)
  );
  composer.addPass(bloom);

  const clock = new THREE.Clock();
  function animate() {
    requestAnimationFrame(animate);
    const t = clock.getElapsedTime();
      __ANIM__
    controls.update();
    if (USE_BLOOM) composer.render();
    else renderer.render(scene, camera);
  }
  animate();

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
  });
</script>
</body>
</html>
"""


def compile_html(scene: Scene, glow: bool = True, glow_strength: float = 0.9, style: str = "realistic") -> str:
    html = TEMPLATE
    html = html.replace("__BG__", scene.background)
    html = html.replace("__LIGHTS__", lights_js(scene))
    html = html.replace("__OBJECTS__", objects_js(scene, style))
    html = html.replace("__ANIM__", animation_js(scene.animation))
    html = html.replace("__USE_BLOOM__", "true" if glow else "false")
    html = html.replace("__BLOOM_STRENGTH__", str(float(glow_strength)))
    return html


def iframe(html: str, height: int = 460) -> str:
    """Wrap the standalone HTML as a data-URI iframe for gr.HTML preview."""
    b64 = base64.b64encode(html.encode("utf-8")).decode("ascii")
    return (
        f'<iframe src="data:text/html;base64,{b64}" '
        f'style="width:100%;height:{height}px;border:0;border-radius:12px;" '
        f'sandbox="allow-scripts allow-same-origin"></iframe>'
    )
