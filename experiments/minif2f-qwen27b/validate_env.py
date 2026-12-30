"""Sanity-check the E2B Lean environment against the dataset before scoring any model.

1. Every one of the 488 statements must compile with `sorry` (only the sorry warning).
2. The judge must reject known-bad proofs: sorry, a changed statement, native_decide,
   a declared axiom, a wrong proof, and accept a known-good one.
Writes data/statement_check.json.
"""

import concurrent.futures as cf
import json
import time
from pathlib import Path

import dotenv

HERE = Path(__file__).resolve().parent
dotenv.load_dotenv(HERE.parent.parent / ".env")
import lean_env  # noqa: E402

rows = [lean_env.normalize_row(json.loads(l)) for l in open(HERE / "data" / "miniF2F_v2s.jsonl")]
print("normalized:", [r["name"] for r in rows if r["normalized"]], flush=True)
pool = lean_env.LeanPool(n_boxes=8, per_box=3, timeout_s=3600)
try:

    def stmt(r):
        code, out, dt = pool.run_lean(r["header"] + r["formal_statement"] + "\n  sorry\n")
        ok = code == 0 and "error" not in out and "declaration uses 'sorry'" in out
        return {"name": r["name"], "split": r["split"], "ok": ok, "secs": round(dt, 1), "out": out[-1500:]}

    t0 = time.time()
    with cf.ThreadPoolExecutor(pool.capacity) as ex:
        res = list(ex.map(stmt, rows))
    bad = [r for r in res if not r["ok"]]
    secs = sorted(r["secs"] for r in res)
    print(f"statements: {len(res) - len(bad)}/{len(res)} compile with sorry; "
          f"median {secs[len(secs) // 2]}s, max {secs[-1]}s, wall {time.time() - t0:.0f}s", flush=True)
    for r in bad[:10]:
        print("BAD", r["name"], r["out"][-400:], flush=True)

    # judge unit tests on mathd_algebra_478-like toy theorem
    t = {"name": "toy", "header": rows[0]["header"],
         "formal_statement": "theorem toy (x : ℝ) (h : x = 2) : x + 1 = 3 := by"}
    cases = {
        "good": ("theorem toy (x : ℝ) (h : x = 2) : x + 1 = 3 := by\n  rw [h]; norm_num", True),
        "wrong": ("theorem toy (x : ℝ) (h : x = 2) : x + 1 = 3 := by\n  simp", False),
        "sorry": ("theorem toy (x : ℝ) (h : x = 2) : x + 1 = 3 := by\n  sorry", False),
        "changed": ("theorem toy (x : ℝ) (h : x = 2) : x + 1 = 3 ∨ True := by\n  right; trivial", False),
        "changed_hyp": ("theorem toy (x : ℝ) (h : x = 2) (h' : False) : x + 1 = 3 := by\n  exact h'.elim", False),
        "in_comment": ("-- theorem toy (x : ℝ) (h : x = 2) : x + 1 = 3 := by\n"
                       "theorem toy (x : ℝ) (h : x = 2) : True := by\n  trivial", False),
        "axiom": ("axiom cheat : False\ntheorem toy (x : ℝ) (h : x = 2) : x + 1 = 3 := by\n  exact cheat.elim", False),
        "native_decide": ("theorem toy (x : ℝ) (h : x = 2) : x + 1 = 3 := by\n"
                          "  have : (2:ℕ) + 1 = 3 := by native_decide\n  rw [h]; norm_num", False),
    }
    unit = {}
    for k, (code, want) in cases.items():
        r = pool.check(t, code)
        unit[k] = {"want": want, "got": r["passed"], "reason": r["reason"]}
        print(f"judge[{k}]: want {want} got {r['passed']} ({r['reason']})", flush=True)
    assert all(v["want"] == v["got"] for v in unit.values()), "judge unit test failed"

    (HERE / "data" / "statement_check.json").write_text(json.dumps(
        {"n_ok": len(res) - len(bad), "n": len(res), "bad": [b["name"] for b in bad], "judge_tests": unit,
         "mathlib": lean_env.MATHLIB_REV, "lean": lean_env.LEAN_TOOLCHAIN}, indent=1))
finally:
    pool.close()
