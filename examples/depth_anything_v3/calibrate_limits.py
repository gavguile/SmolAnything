"""Calibrate the tool's acceptance limits on DA3: global error vs. change in ground-truth AbsRel.

Usage (after `smol analyze` on the example study):
    uv run --group examples examples/depth_anything_v3/calibrate_limits.py [--out calibration.json]

Applies a sweep of single edits to the base model, one at a time. For each it records the global error
(relative L2 against the original model on the search split) and the NYUv2 test AbsRel change. The result
set the default per-finding (1%) and combined (3%) limits in src/smolanything/study.py.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import evaluate_session, make_session  # noqa: E402

from smolanything import metrics  # noqa: E402
from smolanything import transforms as T  # noqa: E402
from smolanything.study import Study  # noqa: E402
from smolanything.workspace import Workspace  # noqa: E402


def sweep(ws: Workspace) -> list[tuple[str, str]]:
    items = []
    for r in ws.regions:
        name = r.main_node
        if r.level == "pair":
            hidden = r.info["hidden"]
            for f in (0.75, 0.5):
                items.append((r.id, f"width={max(1, int(hidden * f))}"))
        elif (r.level == "linear" and r.info["op"]["kind"] == "matmul"
              and any(f"/backbone/blocks.{b}/" in name for b in (0, 2, 5, 8, 11))):
            k, n = r.info["op"]["in_features"], r.info["op"]["out_features"]
            items.append((r.id, f"rank={int(k * n // (k + n) * 0.5)}"))
        elif r.level == "branch" and "/head/" in name:
            items.append((r.id, "remove"))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, default=HERE / "study")
    ap.add_argument("--out", type=Path, default=HERE / "study" / "calibration.json")
    args = ap.parse_args()
    ws = Workspace(Study.load(args.study))
    base = ws.base
    done = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    base_abs, base_d1 = evaluate_session(make_session(base.model.SerializeToString()))
    done["_base"] = {"absrel": base_abs, "delta1": base_d1}
    items = sweep(ws)
    print(f"{len(items)} edits; base AbsRel {base_abs:.5f}", flush=True)
    for k, (rid, spec) in enumerate(items, 1):
        key = f"{rid} {spec}"
        if key in done:
            continue
        t = time.time()
        region = ws.region(rid)
        try:
            fitted = T.fit(base, region, T.Spec.parse(spec), ws.fit_context("search"))
        except T.TransformError as e:
            print(f"[{k}/{len(items)}] {key}: skipped ({e})", flush=True)
            continue
        g = base.copy()
        T.apply(g, region, fitted)
        err = ws.error(g, None, "search")
        absrel, d1 = evaluate_session(make_session(g.model.SerializeToString()))
        done[key] = {"region": rid, "node": region.main_node, "spec": spec, "global_error": err,
                     "absrel": absrel, "delta_absrel": absrel - base_abs, "delta1": d1,
                     "params_saved": metrics.count_params(base) - metrics.count_params(g),
                     "local_error": fitted.meta.get("local_error")}
        args.out.write_text(json.dumps(done, indent=1), encoding="utf-8", newline="\n")
        print(f"[{k}/{len(items)}] {key}: global {100 * err:.3f}% ΔAbsRel {absrel - base_abs:+.5f} "
              f"({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
