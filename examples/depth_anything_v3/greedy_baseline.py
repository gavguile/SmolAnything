"""Greedy baseline without an LLM, for comparison with the LLM-driven DA3 study.

Usage (after `bin/smol analyze examples/depth_anything_v3/baseline`):
    uv run --group examples examples/depth_anything_v3/greedy_baseline.py [--study DIR] [--target 0.017]
    uv run --group examples examples/depth_anything_v3/greedy_baseline.py --checkpoints 0.0061,0.0109,0.0161

Same tool, same data, same limits as the LLM study; only the decisions differ. No knowledge of the model:
1. Screen every region on the quick subset with a fixed ladder: `remove` for branches, `width` = 1/8, 1/4, 1/2
   and 3/4 of the hidden width for pairs, `rank` = 1/8, 1/4 and 1/2 of the break-even rank for linear ops.
2. Sort all candidates by parameters saved per error increase (the tool's own potential measure).
3. Walk the list: verify each candidate on the search split on top of the edits so far, exactly as
   `smol apply` does, and apply it if it stays within the per-finding limit and the global error stays
   within --target. One edit per region. Candidates whose screening increase already exceeds the
   per-finding limit are not verified.

Writes <study>/edits.json (replayable with `smol finalize`) and <study>/greedy.json (screening and every step).
With --checkpoints, evaluates NYUv2 AbsRel/δ1 of the longest greedy prefix within each global error.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import evaluate_session, make_session  # noqa: E402

from smolanything import metrics  # noqa: E402
from smolanything import transforms as T  # noqa: E402
from smolanything.commands import _ok, _Trial  # noqa: E402
from smolanything.study import Study  # noqa: E402
from smolanything.workspace import Workspace, chain_key  # noqa: E402

WIDTHS = (1 / 8, 1 / 4, 1 / 2, 3 / 4)
RANKS = (1 / 8, 1 / 4, 1 / 2)


def ladder(ws: Workspace, region) -> list[str]:
    if region.level == "branch":
        return ["remove"]
    if region.level == "pair":
        h = region.info["hidden"]
        return sorted({f"width={max(1, int(h * f))}" for f in WIDTHS})
    op = region.info["op"]
    n = op["out_features"]
    w = 1
    for d in ws.base.inits[op["weight"]].dims:
        w *= int(d)
    k = w // n                       # inputs per output (incl. kernel, per group)
    breakeven = k * n // (k + n)     # rank at which a factorization stops saving parameters
    return sorted({f"rank={max(1, int(breakeven * f))}" for f in RANKS})


def potential(params_saved: int, increase: float) -> float:
    return params_saved / (max(increase, 0.0) + 1e-4)


def screen(ws: Workspace, log) -> list[dict]:
    cands = []
    for k, region in enumerate(ws.regions, 1):
        try:
            tr = _Trial(ws, region.id, full=False)
        except T.TransformError as e:
            log(f"[{k}/{len(ws.regions)}] {region.id}: skipped ({e})")
            continue
        for spec in ladder(ws, region):
            try:
                _, c, _ = tr.run(T.Spec.parse(spec))
            except T.TransformError as e:
                log(f"[{k}/{len(ws.regions)}] {region.id} {spec}: skipped ({e})")
                continue
            if c.params_saved > 0:
                cands.append({"region": region.id, "spec": spec, "quick_increase": c.error_increase,
                              "params_saved": c.params_saved, "macs_saved": c.macs_saved,
                              "potential": potential(c.params_saved, c.error_increase)})
        log(f"[{k}/{len(ws.regions)}] {region.id} screened")
    return sorted(cands, key=lambda c: -c["potential"])


def greedy(ws: Workspace, cands: list[dict], target: float, log) -> list[dict]:
    steps = []
    done = set()
    for c in cands:
        if c["region"] in done or c["quick_increase"] > ws.study.finding_limit:
            continue
        t = time.time()
        try:
            tr = _Trial(ws, c["region"], full=True)
            _, cand, g2 = tr.run(T.Spec.parse(c["spec"]))
        except T.TransformError as e:
            steps.append({**c, "result": f"skipped: {e}"})
            continue
        accepted = _ok(ws, cand) and cand.global_error_after <= target
        steps.append({**c, "increase": cand.error_increase, "global_error_after": cand.global_error_after,
                      "params_saved_verified": cand.params_saved, "macs_saved_verified": cand.macs_saved,
                      "result": "applied" if accepted else "rejected", "edit": cand.id if accepted else None})
        if accepted:
            cand.finding = "greedy"
            ws.log.edits.append(cand)
            ws.log.save(ws.study.edits_path)
            g2.save(ws.cache / "current.onnx")
            (ws.cache / "current.json").write_text(json.dumps({"key": chain_key(ws.log.edits)}), encoding="utf-8",
                                                   newline="\n")
            done.add(c["region"])
        log(f"{c['region']} {cand.replacement}: +{100 * cand.error_increase:.3f}% → {100 * cand.global_error_after:.3f}% "
            f"{'APPLIED ' + cand.id if accepted else 'rejected'} ({time.time() - t:.0f}s)")
    return steps


def checkpoints(ws: Workspace, steps: list[dict], errors: list[float], log) -> list[dict]:
    edits = list(ws.log.edits)
    p0, m0 = metrics.count_params(ws.base), ws.macs(ws.base)
    after = [s["global_error_after"] for s in steps if s["result"] == "applied"]   # error of each greedy prefix
    assert len(after) == len(edits), "edits.json does not match greedy.json"
    rows = []
    for x in errors:
        n = max((k + 1 for k, e in enumerate(after) if e <= x), default=0)
        g = ws.build(edits[:n])
        absrel, d1 = evaluate_session(make_session(g.model.SerializeToString()))
        rows.append({"max_global_error": x, "edits": n, "global_error": after[n - 1] if n else 0.0,
                     "params_saved": (p0 - metrics.count_params(g)) / p0, "macs_saved": (m0 - ws.macs(g)) / m0,
                     "absrel": absrel, "delta1": d1})
        log(f"≤{100 * x:.2f}%: {n} edits, global {100 * rows[-1]['global_error']:.3f}%, params −{100 * rows[-1]['params_saved']:.1f}%, "
            f"MACs −{100 * rows[-1]['macs_saved']:.1f}%, AbsRel {absrel:.5f}, δ1 {d1:.5f}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", type=Path, default=HERE / "baseline")
    ap.add_argument("--target", type=float, default=0.017, help="maximum global error (search split)")
    ap.add_argument("--checkpoints", help="comma-separated global errors to evaluate the greedy prefixes at")
    args = ap.parse_args()

    ws = Workspace(Study.load(args.study))
    out = args.study / "greedy.json"
    state = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    if args.checkpoints:
        state["checkpoints"] = checkpoints(ws, state["steps"], [float(x) for x in args.checkpoints.split(",")], log)
    else:
        if ws.log.edits:
            raise SystemExit(f"{args.study} already has edits; start from an empty edits.json")
        t = time.time()
        state["screening"] = screen(ws, log)
        state["screening_seconds"] = round(time.time() - t)
        log(f"{len(state['screening'])} candidates screened in {state['screening_seconds']}s")
        t = time.time()
        state["target"] = args.target
        state["steps"] = greedy(ws, state["screening"], args.target, log)
        state["greedy_seconds"] = round(time.time() - t)
    out.write_text(json.dumps(state, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
