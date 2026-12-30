"""Remote Lean 4 + Mathlib proof checking on E2B (nothing Lean-related runs on the Mac).

- Template: Ubuntu + elan + Lean v4.24.0 + Mathlib f897ebcf72cd (2025-10-14), with
  Mathlib's prebuilt .olean cache. The start command compiles `import Mathlib` once,
  so the template's memory snapshot is taken with Mathlib warm.
- Checking: `lake env lean` on header + model code + `#print axioms <thm>`. A proof
  passes only if Lean exits 0 with no errors, no `sorry`, the original theorem
  statement appears verbatim (whitespace-normalized), and the theorem depends only on
  the standard axioms (propext, Classical.choice, Quot.sound). That last check rejects
  sorryAx, native_decide (Lean.ofReduceBool) and any `axiom` the model declares.
"""

from __future__ import annotations

import base64
import concurrent.futures as cf
import re
import threading
import time
import uuid

from e2b import Sandbox, Template, wait_for_file

LEAN_TOOLCHAIN = "leanprover/lean4:v4.24.0"
MATHLIB_REV = "f897ebcf72cd16f89ab4577d0c826cd14afaafc7"
TEMPLATE_NAME = "minif2f-qwen27b-lean424"  # owned by this experiment only; cleanup filters on it
PROJ = "/home/user/proj"
ENV = 'export ELAN_HOME=/home/user/.elan; export PATH="$ELAN_HOME/bin:$PATH"; '
CPU, MEM_MB = 4, 16384
CHECK_TIMEOUT_S = 150
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

LAKEFILE = f'''name = "proj"
defaultTargets = ["Proj"]

[[require]]
name = "mathlib"
git = "https://github.com/leanprover-community/mathlib4"
rev = "{MATHLIB_REV}"

[[lean_lib]]
name = "Proj"
'''

SMOKE = "import Mathlib\nexample : (2:ℕ) + 2 = 4 := by norm_num\n"


def build_template(on_log=print):
    t = (
        Template()
        .from_ubuntu_image("22.04")
        .set_user("root")
        .apt_install(["curl", "git", "ca-certificates", "xz-utils", "build-essential"])
        .set_user("user")
        .run_cmd(
            "curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
            f" | ELAN_HOME=/home/user/.elan sh -s -- -y --no-modify-path --default-toolchain {LEAN_TOOLCHAIN}"
        )
        .run_cmd(f"mkdir -p {PROJ}/Proj && cd {PROJ} && echo '{LEAN_TOOLCHAIN}' > lean-toolchain"
                 f" && echo {base64.b64encode(LAKEFILE.encode()).decode()} | base64 -d > lakefile.toml"
                 " && echo 'import Mathlib' > Proj/Basic.lean && echo 'import Proj.Basic' > Proj.lean")
        .run_cmd(ENV + f"cd {PROJ} && lake update && lake exe cache get")
        .run_cmd(ENV + f"cd {PROJ} && echo {base64.b64encode(SMOKE.encode()).decode()} | base64 -d > /home/user/smoke.lean"
                 " && lake env lean /home/user/smoke.lean && echo SMOKE_OK")
        .set_start_cmd(
            ENV + f"cd {PROJ} && lake env lean /home/user/smoke.lean > /tmp/warm.log 2>&1; touch /tmp/warm.done; sleep infinity",
            wait_for_file("/tmp/warm.done"),
        )
    )
    return Template.build(t, alias=TEMPLATE_NAME, cpu_count=CPU, memory_mb=MEM_MB,
                          on_build_logs=lambda e: on_log(str(e)))


# ----------------------------------------------------------------------------- model output -> Lean

_BLOCK = re.compile(r"```(?:lean4|lean)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    """Last ```lean4 block of the final answer (text after </think> if present)."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    blocks = _BLOCK.findall(text)
    return blocks[-1].strip() if blocks else None


_BIG_OP_IN = re.compile(r"([∑∏]\s*[^,∈]*?)\s+in\s+")


def normalize_row(row: dict) -> dict:
    """Make a dataset statement compile on this Mathlib without changing its meaning.

    - 4 statements ship with a trailing `sorry` (mathd_algebra_24, mathd_algebra_487,
      amc12_2000_p6, mathd_algebra_109): drop it so every statement ends in `:= by`.
    - 6 use the removed big-operator syntax `∑ x in s, f x`: rewrite to `∑ x ∈ s, f x`.
    Known dataset defect left as is: mathd_numbertheory_198 (test) is malformed (missing
    the `:` before its conclusion) and cannot compile, so it is an automatic fail.
    """
    fs = row["formal_statement"].rstrip()
    fs = re.sub(r"\s*sorry$", "", fs).rstrip()
    fs = _BIG_OP_IN.sub(lambda m: m.group(1) + " ∈ ", fs)
    return {**row, "formal_statement": fs, "normalized": fs != row["formal_statement"].rstrip()}


def _norm(s: str) -> str:
    return " ".join(s.split())


def statement_core(formal_statement: str) -> str:
    s = formal_statement.strip()
    s = re.sub(r":=\s*by\s*$", "", s).strip()
    return _norm(s)


def build_file(row: dict, code: str) -> str:
    body = "\n".join(l for l in code.splitlines() if not l.strip().startswith("import "))
    return row["header"] + body + f"\n\n#print axioms {row['name']}\n"


def precheck(row: dict, code: str | None) -> str | None:
    """Reason to fail before compiling, or None."""
    if code is None:
        return "no_code_block"
    no_comments = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", code, flags=re.S))
    if not re.search(re.escape(statement_core(row["formal_statement"])) + r"\s*:=", _norm(no_comments)):
        return "statement_changed"
    if re.search(r"\b(sorry|admit)\b", code):
        return "sorry"
    return None


def judge(row: dict, exit_code: int, out: str) -> tuple[bool, str]:
    if exit_code == 124:
        return False, "timeout"
    if re.search(r":\d+:\d+: error", out) or exit_code != 0:
        return False, "lean_error"
    if "declaration uses 'sorry'" in out:
        return False, "sorry"
    m = re.search(rf"'{re.escape(row['name'])}' depends on axioms: \[(.*?)\]", out, re.S)
    if m:
        used = {a.strip() for a in m.group(1).split(",") if a.strip()}
        if not used <= ALLOWED_AXIOMS:
            return False, "bad_axioms:" + ",".join(sorted(used - ALLOWED_AXIOMS))
    elif f"'{row['name']}' does not depend on any axioms" not in out:
        return False, "axioms_unverified"
    return True, "ok"


# ----------------------------------------------------------------------------- sandbox pool


class LeanPool:
    """N warm sandboxes, `per_box` concurrent Lean processes each."""

    def __init__(self, n_boxes: int = 6, per_box: int = 3, timeout_s: int = 3600, log=print):
        self.log = log
        t0 = time.time()
        with cf.ThreadPoolExecutor(n_boxes) as ex:
            self.boxes = list(ex.map(lambda _: Sandbox.create(TEMPLATE_NAME, timeout=timeout_s,
                                                              metadata={"experiment": "minif2f-qwen27b"}),
                                     range(n_boxes)))
        self.log(f"{n_boxes} sandboxes up in {time.time() - t0:.0f}s: {[b.sandbox_id for b in self.boxes]}")
        t0 = time.time()
        with cf.ThreadPoolExecutor(n_boxes) as ex:  # fresh sandboxes load Mathlib cold (~150 s): warm before judging
            warm = list(ex.map(lambda b: b.commands.run(
                ENV + f"cd {PROJ} && timeout 900 lake env lean /home/user/smoke.lean; echo __EXIT=$?",
                timeout=960).stdout.strip()[-12:], self.boxes))
        assert all(w.endswith("__EXIT=0") for w in warm), f"warm-up failed: {warm}"
        self.log(f"warm-up done in {time.time() - t0:.0f}s")
        self.sems = [threading.Semaphore(per_box) for _ in self.boxes]
        self._rr = 0
        self._lock = threading.Lock()
        self.per_box = per_box

    @property
    def capacity(self):
        return len(self.boxes) * self.per_box

    def _pick(self):
        with self._lock:
            i = self._rr % len(self.boxes)
            self._rr += 1
        return i

    def run_lean(self, src: str) -> tuple[int, str, float]:
        i = self._pick()
        box, sem = self.boxes[i], self.sems[i]
        path = f"/tmp/p_{uuid.uuid4().hex}.lean"
        with sem:
            t0 = time.time()
            box.files.write(path, src)
            r = box.commands.run(
                ENV + f"cd {PROJ} && timeout {CHECK_TIMEOUT_S} lake env lean {path} 2>&1; echo \"__EXIT=$?\"; rm -f {path}",
                timeout=CHECK_TIMEOUT_S + 60,
            )
            dt = time.time() - t0
        out = r.stdout or ""
        m = re.search(r"__EXIT=(\d+)\s*$", out)
        code = int(m.group(1)) if m else -1
        return code, out[: m.start()] if m else out, dt

    def check(self, row: dict, code: str | None) -> dict:
        pre = precheck(row, code)
        if pre:
            return {"passed": False, "reason": pre, "lean_s": 0.0, "lean_out": ""}
        for attempt in range(3):
            try:
                exit_code, out, dt = self.run_lean(build_file(row, code))
                ok, reason = judge(row, exit_code, out)
                return {"passed": ok, "reason": reason, "lean_s": round(dt, 1), "lean_out": out[-4000:]}
            except Exception as e:  # sandbox hiccup: retry, then record as infra failure (not a model failure)
                err = repr(e)
                time.sleep(5 * (attempt + 1))
        return {"passed": None, "reason": "infra:" + err[:300], "lean_s": 0.0, "lean_out": ""}

    def close(self):
        for b in self.boxes:
            try:
                b.kill()
            except Exception:
                pass
