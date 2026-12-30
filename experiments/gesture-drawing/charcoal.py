"""Charcoal gesture-drawing language: parse, validate, render.

The model writes one fenced ```python block. Every line is one call:

    joint("left_knee", 46, 70)                 # anchor on the 100x100 grid, not drawn
    charcoal_side(40, 30, 44, 52, 46, 70, pressure=0.5)   # a stroke through 2+ points

(0, 0) is the top-left corner, (100, 100) the bottom-right. A stroke is a smooth
curve through its points (Catmull-Rom). ``pressure`` (0.1-1.0) sets darkness and
width. The program is parsed with ``ast`` and never executed: anything other
than a call to a known tool with numeric literals is a compile error, so
"compiles" means the same thing for every model.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

GRID = 100
CANVAS = 600
SCALE = CANVAS / GRID
MAX_STROKES = 400
MAX_POINTS = 40
MIN_STROKES = 5

# name: (width in grid units, opacity, grain exponent, taper, description)
TOOLS: dict[str, tuple[float, float, float, float, str]] = {
    "pencil_fine": (0.35, 0.80, 0.3, 0.2, "hard graphite, thin crisp line for construction and fine detail"),
    "pencil_soft": (0.6, 0.90, 0.6, 0.3, "soft graphite, darker line for confident contours"),
    "charcoal_point": (0.9, 0.85, 1.0, 0.4, "sharpened vine charcoal tip, grainy expressive line"),
    "charcoal_line": (1.5, 0.85, 1.3, 0.5, "charcoal stick held normally, bold gesture line"),
    "charcoal_edge": (2.6, 0.75, 1.6, 0.8, "edge of a charcoal stick, thick-to-thin tapered accent"),
    "charcoal_side": (7.0, 0.6, 1.8, 0.3, "broad side of the stick, wide grainy tone for shadow masses"),
    "smudge": (6.0, 0.75, 0.0, 0.3, "finger/tortillon blend along the path, softens and spreads existing tone"),
    "eraser": (3.0, 0.85, 0.0, 0.2, "kneaded eraser, lifts tone to pull out highlights"),
}
JOINT = "joint"

_FENCE_RE = re.compile(r"```(?:python|py|draw)?[ \t]*\n(.*?)```", re.DOTALL)

LANGUAGE_DOC = "\n".join(
    [
        "Canvas: a 100 x 100 grid, (0, 0) top-left, (100, 100) bottom-right, toned off-white paper.",
        "Write ONE fenced ```python block. Every line is exactly one call, one call per stroke:",
        '  joint("left_knee", 46, 70)                     # anchor a body joint; name is a quoted string; not drawn',
        "  TOOL(x1, y1, x2, y2, ..., pressure=0.6)        # a smooth stroke through 2 or more points",
        "  e.g. charcoal_line(43, 26, 44, 40, 45, 50, pressure=0.7)",
        "Tools:",
        *[f"  {k:<15} {v[4]}" for k, v in TOOLS.items()],
        "pressure is 0.1 (barely touching) to 1.0 (full weight); it controls darkness and width.",
        f"Use only numeric literals. No variables, loops, functions, imports or comments-only blocks. "
        f"{MIN_STROKES}-{MAX_STROKES} strokes, at most {MAX_POINTS} points per stroke.",
    ]
)


@dataclass
class Stroke:
    tool: str
    points: list[tuple[float, float]]
    pressure: float


@dataclass
class Program:
    ok: bool
    strokes: list[Stroke] = field(default_factory=list)
    joints: dict[str, tuple[float, float]] = field(default_factory=dict)
    error: str | None = None
    clamped: int = 0
    source: str = ""


def extract_code(text: str) -> str | None:
    blocks = _FENCE_RE.findall(text or "")
    return blocks[-1] if blocks else None


def _num(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _num(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    raise ValueError("arguments must be numeric literals")


def parse(text: str) -> Program:
    code = extract_code(text)
    if code is None:
        return Program(False, error="no fenced ```python code block found")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return Program(False, error=f"SyntaxError line {e.lineno}: {e.msg}", source=code)

    strokes: list[Stroke] = []
    joints: dict[str, tuple[float, float]] = {}
    clamped = 0

    def clamp(v: float) -> float:
        nonlocal clamped
        if v < 0 or v > GRID:
            clamped += 1
            return min(GRID, max(0.0, v))
        return v

    for stmt in tree.body:
        line = getattr(stmt, "lineno", "?")
        try:
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
                raise ValueError("every line must be a single tool call")
            call = stmt.value
            if not isinstance(call.func, ast.Name):
                raise ValueError("call a tool by its bare name")
            name = call.func.id
            if name == JOINT:
                if len(call.args) != 3 or call.keywords:
                    raise ValueError("joint takes (name, x, y)")
                label = call.args[0]
                if not (isinstance(label, ast.Constant) and isinstance(label.value, str)):
                    raise ValueError("joint name must be a string")
                joints[label.value] = (clamp(_num(call.args[1])), clamp(_num(call.args[2])))
                continue
            if name not in TOOLS:
                raise ValueError(f"unknown tool {name!r}")
            nums = [_num(a) for a in call.args]
            if len(nums) < 4 or len(nums) % 2:
                raise ValueError(f"{name} needs an even number of coordinates, at least 2 points")
            if len(nums) // 2 > MAX_POINTS:
                raise ValueError(f"{name} has more than {MAX_POINTS} points")
            pressure = 0.6
            for kw in call.keywords:
                if kw.arg != "pressure":
                    raise ValueError(f"unknown keyword {kw.arg!r}")
                pressure = min(1.0, max(0.1, _num(kw.value)))
            pts = [(clamp(nums[i]), clamp(nums[i + 1])) for i in range(0, len(nums), 2)]
            strokes.append(Stroke(name, pts, pressure))
        except ValueError as e:
            return Program(False, error=f"line {line}: {e}", source=code)

    if len(strokes) < MIN_STROKES:
        return Program(False, error=f"only {len(strokes)} strokes (need {MIN_STROKES}+)", source=code)
    if len(strokes) > MAX_STROKES:
        return Program(False, error=f"{len(strokes)} strokes (max {MAX_STROKES})", source=code)
    return Program(True, strokes, joints, None, clamped, code)


# ---------------------------------------------------------------- rendering

def _catmull_rom(pts: list[tuple[float, float]], per_unit: float = 2 * SCALE) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float32)
    if len(p) == 2:
        n = max(2, int(np.linalg.norm(p[1] - p[0]) * per_unit))
        t = np.linspace(0, 1, n)[:, None]
        return p[0] * (1 - t) + p[1] * t
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        n = max(2, int(np.linalg.norm(p2 - p1) * per_unit))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3))
    out.append(p[-1:])
    return np.vstack(out)


def _paper(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fine = rng.random((CANVAS, CANVAS)).astype(np.float32)
    img = Image.fromarray((fine * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    tooth = np.asarray(img, dtype=np.float32) / 255.0
    tooth = (tooth - tooth.min()) / (tooth.max() - tooth.min() + 1e-6)
    return tooth


_PAPER = _paper()


def _stroke_mask(s: Stroke, width: float, taper: float) -> np.ndarray:
    path = _catmull_rom(s.points) * SCALE
    mask = Image.new("L", (CANVAS, CANVAS), 0)
    d = ImageDraw.Draw(mask)
    n = len(path)
    base = max(0.6, width * SCALE * (0.55 + 0.45 * s.pressure) / 2)
    step = max(1, int(base * SCALE / 6))
    for i in range(0, n, step):
        t = i / max(1, n - 1)
        r = base * (1 - taper * (2 * abs(t - 0.5)) ** 2)
        r = max(0.5, r)
        x, y = path[i]
        d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(0.6, base * 0.25)))
    return np.asarray(mask, dtype=np.float32) / 255.0


def render(program: Program) -> bytes:
    dark = np.zeros((CANVAS, CANVAS), dtype=np.float32)
    for s in program.strokes:
        width, opacity, grain, taper, _ = TOOLS[s.tool]
        m = _stroke_mask(s, width, taper)
        if s.tool == "smudge":
            blurred = np.asarray(
                Image.fromarray((dark * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(SCALE * 1.2)),
                dtype=np.float32) / 255.0
            k = m * opacity
            dark = dark * (1 - k) + blurred * k
            continue
        if s.tool == "eraser":
            dark = dark * (1 - m * opacity * s.pressure)
            continue
        tex = _PAPER ** grain if grain > 0 else 1.0
        alpha = np.clip(m * tex * opacity * (0.45 + 0.55 * s.pressure) * 1.25, 0, 1)
        dark = 1 - (1 - dark) * (1 - alpha)
    paper = np.array([242, 237, 226], dtype=np.float32) * (0.97 + 0.03 * _PAPER[..., None])
    ink = np.array([28, 26, 28], dtype=np.float32)
    rgb = paper * (1 - dark[..., None]) + ink * dark[..., None]
    buf = BytesIO()
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(buf, format="PNG", optimize=True)
    return buf.getvalue()
