"""Rendering of the generated report sections (1, 2, 3, 5)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from . import __version__, metrics
from .graph import Graph
from .regions import coverage_fraction
from .report import big, fmt, pct, short, table

PLUGIN_ROOT = Path(__file__).resolve().parents[2]


def tool_version() -> str:
    commit = ""
    if (PLUGIN_ROOT / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(PLUGIN_ROOT), "rev-parse", "--short", "HEAD"],
                                    capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            commit = ""
    return f"smol {__version__}" + (f" (commit {commit})" if commit else "")


def _study_relative(path: Path, root: Path) -> str:
    """A path relative to the study, as in study.json: the report is versioned and shared, so it must not
    contain the user's absolute paths. Only a path on another Windows drive stays absolute."""
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:
        return str(path)


def overview(ws, notes: dict, cur: Graph, err_search: float, err_heldout: float | None = None) -> str:
    from .study import DEFAULT_COMBINED_LIMIT, DEFAULT_FINDING_LIMIT
    from .workspace import _device_label

    s = ws.study
    sp = ws.splits
    mh, ch = ws.hashes()
    base = ws.base
    p0, p1 = metrics.count_params(base), metrics.count_params(cur)
    m0, m1 = ws.macs(base), ws.macs(cur)

    def saved(a: int, b: int) -> str:
        return f"{big(a - b)} ({pct((a - b) / a) if a else '–'})"

    rows = [
        ["Parameters", big(p0), big(p1), saved(p0, p1)],
        ["MACs", big(m0), big(m1), saved(m0, m1)],
        ["Global error, search split", "0", pct(err_search), ""],
    ]
    if err_heldout is not None:
        rows.append(["Global error, held-out split", "0", pct(err_heldout), ""])
    lines = [
        f"- **Model:** `{_study_relative(s.model_path, s.root)}` (sha256 `{mh[:12]}`)",
        f"- **Calibration:** `{_study_relative(s.calibration_dir, s.root)}`, {ws.calib.n} samples → search {len(sp.search)} / "
        f"held-out {len(sp.heldout)} / quick {len(sp.quick)} (sha256 `{ch[:12]}`)",
        f"- **Evaluated outputs:** {', '.join(f'`{o}`' for o in ws.output_names())}",
        f"- **Base model:** {notes.get('simplification')}, {notes.get('folded_ops', 0)} scale/BatchNorm ops folded, "
        f"{notes.get('nodes_original')} → {notes.get('nodes_base')} nodes, max output difference "
        f"{fmt(notes.get('max_rel_diff'))}",
        f"- **Execution:** {_device_label()} · **Tool:** {tool_version()}",
        f"- **Limits:** error increase per finding ≤ {pct(s.finding_limit)} (search split); combined ≤ "
        f"{pct(s.combined_limit)} (held-out split)"
        + (" (defaults, calibrated on the DA3 example; set `limits` in study.json to override)." if
           (s.finding_limit, s.combined_limit) == (DEFAULT_FINDING_LIMIT, DEFAULT_COMBINED_LIMIT) else " (from study.json).") + " Global error = mean relative L2 error of the evaluated outputs "
        "against the original model, max over outputs.",
        f"- **Applied edits:** {len(ws.log.edits)}",
    ]
    unevaluated = [o for o in base.graph_outputs if o not in ws.output_names()]
    if unevaluated:
        p_eval = metrics.count_params(ws.pruned_to_evaluated(base))
        lines.append(f"- **Not evaluated:** outputs {', '.join(f'`{o}`' for o in unevaluated)}. {big(p0 - p_eval)} "
                     f"parameters ({pct((p0 - p_eval) / p0)}) only serve these outputs; regions there are marked "
                     "`not evaluated` and cannot be edited. `prune_unevaluated_outputs: true` in study.json makes "
                     "`smol finalize` export only the evaluated outputs" + (" (enabled)." if s.prune_unevaluated_outputs else "."))
    lines += [
        "",
        table(["", "Base", "Current", "Saved"], rows),
    ]
    return "\n".join(lines)


def status_map(ws) -> dict[str, str]:
    by_region = {e.region: e.id for e in ws.log.edits}
    touched = ws.touched_by(ws.log.edits)
    out = {}
    for r in ws.regions:
        if r.id in by_region:
            out[r.id] = f"edited ({by_region[r.id]})"
        elif not ws.is_evaluated(r):
            out[r.id] = "not evaluated"
        else:
            hit = next((touched[n] for n in r.nodes if n in touched), None)
            out[r.id] = f"unavailable ({hit})" if hit else "available"
    return out


def network_map(ws) -> str:
    st = status_map(ws)
    rows = [[r.id, r.level, f"`{short(r.main_node)}`", r.op_types, big(r.params), st[r.id]] for r in ws.regions]
    cov = coverage_fraction(ws.base, ws.regions)
    counts = {lvl: sum(1 for r in ws.regions if r.level == lvl) for lvl in ("linear", "pair", "branch")}
    head = (f"{len(ws.regions)} regions: {counts['linear']} linear, {counts['pair']} pairs, {counts['branch']} branches. "
            f"Linear regions hold {pct(cov)} of all parameters.\n\n"
            "Replacements: `remove` (branch), `width=<k>` or `width=@<file>` (pair), `rank=<r>` (linear).\n")
    return head + "\n" + table(["ID", "Level", "Main node", "Ops", "Params", "Status"], rows)


def analysis_tables(ws, stats: dict) -> str:
    regions = ws.regions
    lin = [r for r in regions if r.level == "linear"]
    pairs = [r for r in regions if r.level == "pair"]
    branches = [r for r in regions if r.level == "branch"]
    parts = ["Computed on the base model, quick subset. See the legend under each table.\n", "### Linear ops\n"]
    rows = []
    for r in lin:
        s = stats.get(r.id, {})
        rows.append([r.id, f"`{short(r.main_node, 50)}`", big(r.params),
                     f"{s.get('weight_rank')}/{s.get('max_rank')}",
                     f"{s.get('output_rank')}/{s.get('out_features')}", fmt(s.get("input_coverage"), 3)])
    parts.append(table(["ID", "Node", "Params", "Weight rank", "Output rank", "Input coverage"], rows))
    parts.append("\n*Weight rank / output rank: singular values needed for 99% of the energy of the weight matrix / of "
                 "the output activations (low output rank → good `rank=` candidate). Input coverage: same for the "
                 "input activations, divided by the input width (low → fits are less constrained there).*\n")
    parts.append("### Linear pairs\n")
    rows = []
    for r in pairs:
        s = stats.get(r.id, {})
        c = s.get("channels_for_50_90_99", [None] * 3)
        rows.append([r.id, f"`{short(r.main_node, 50)}`", big(r.params), s.get("hidden"), f"{c[0]} / {c[1]} / {c[2]}",
                     s.get("dead_channels"), fmt(s.get("importance_gini"), 3)])
    parts.append(table(["ID", "First op", "Params", "Hidden", "Channels for 50/90/99% importance", "Dead", "Gini"], rows))
    parts.append("\n*Importance of a hidden channel = norm of its outgoing weights × RMS of its activation. Few channels "
                 "holding most importance (high Gini) → good `width=` candidate.*\n")
    parts.append("### Residual branches\n")
    rows = []
    for r in branches:
        s = stats.get(r.id, {})
        rows.append([r.id, f"`{short(r.main_node, 50)}`", big(r.params), fmt(s.get("branch_to_skip"), 3),
                     pct(s.get("ablation_error"))])
    parts.append(table(["ID", "First linear op", "Params", "Branch / skip norm", "Ablation error"], rows))
    parts.append("\n*Ablation error: global error when the branch is removed (quick subset). Low → `remove` candidate.*")
    return "\n".join(parts)


def combined(ws, edits, err_search: float, err_heldout: float, base: Graph, cur: Graph, dropped: list[str],
             evals: list[tuple[str, str]], edited: Graph | None = None) -> str:
    p0, p1 = metrics.count_params(base), metrics.count_params(cur)
    m0, m1 = ws.macs(base), ws.macs(cur)
    split = ""
    if edited is not None and edited is not cur:
        pe = metrics.count_params(edited)
        split = (f" — {big(p0 - pe)} from the edits, {big(pe - p1)} from dropping the outputs that are not evaluated "
                 f"(`prune_unevaluated_outputs`)")
    rows = [[e.id, e.finding or "–", e.region, e.replacement, pct(e.error_increase), big(e.params_saved)] for e in edits]
    lines = [
        f"- **Applied edits:** {len(edits)}" + (f" (dropped to meet the combined limit: {', '.join(dropped)})" if dropped else ""),
        f"- **Parameters:** {big(p0)} → {big(p1)} (−{pct((p0 - p1) / p0)}){split}",
        f"- **MACs:** {big(m0)} → {big(m1)} (−{pct((m0 - m1) / m0)})",
        f"- **Global error:** search {pct(err_search)}, held-out {pct(err_heldout)}",
        "- **Optimized model:** `optimized.onnx` in the study directory (rebuilt from `edits.json`, not committed)",
        "",
        table(["Edit", "Finding", "Region", "Replacement", "Error increase", "Params saved"], rows) if rows else "_No edits._",
    ]
    for title, text in evals:
        lines += ["", f"**Evaluation command, {title}:**", "", "```", text.strip(), "```"]
    return "\n".join(lines)
