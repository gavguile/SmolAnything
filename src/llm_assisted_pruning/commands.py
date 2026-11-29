"""Implementation of the `lap` commands. Output is compact plain text meant to be read by an LLM."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time

from . import metrics, report, sections
from . import transforms as T
from .study import Study
from .workspace import COMBINED_LIMIT, FINDING_LIMIT, Edit, Workspace, chain_key

EVAL_TIMEOUT = 3600


def say(msg: str = "") -> None:
    print(msg, flush=True)


def progress(msg: str) -> None:
    print(f"  … {msg}", file=sys.stderr, flush=True)


def _ws(study_dir: str) -> Workspace:
    return Workspace(Study.load(study_dir))


def _title(ws: Workspace) -> str:
    return f"Pruning report: {ws.study.model_path.name}"


def _notes(ws: Workspace) -> dict:
    return json.loads((ws.cache / "base.json").read_text())["notes"]


def _refresh_overview_and_map(ws: Workspace, cur=None) -> None:
    cur = cur if cur is not None else ws.current()
    err = ws.error(cur, ws.log.edits, "search")
    report.update(ws.study.report_path, {1: sections.overview(ws, _notes(ws), cur, err), 2: sections.network_map(ws)},
                  _title(ws))


# --------------------------------------------------------------------- init
def cmd_init(study_dir: str, model: str, calibration: str) -> int:
    s = Study.init(study_dir, model, calibration)
    say(f"Created study in {s.root}: study.json, context.md, edits.json, .gitignore")
    say("Next: fill in context.md, optionally set 'outputs' and 'evaluate' in study.json, then run `lap analyze`.")
    return 0


# ------------------------------------------------------------------ analyze
def cmd_analyze(study_dir: str, force: bool = False) -> int:
    from . import analysis

    ws = _ws(study_dir)
    t = time.time()
    progress("preparing base model")
    notes = ws.prepare(force=force)
    ws.check_log_hashes()
    progress("analysis")
    stats = analysis.analyze(ws, progress)
    (ws.cache / "analysis.json").write_text(json.dumps(stats, indent=1))
    cur = ws.current()
    err = ws.error(cur, ws.log.edits, "search")
    report.update(ws.study.report_path, {
        1: sections.overview(ws, notes, cur, err),
        2: sections.network_map(ws),
        3: sections.analysis_tables(ws, stats),
    }, _title(ws))
    counts = {lvl: sum(1 for r in ws.regions if r.level == lvl) for lvl in ("linear", "pair", "branch")}
    say(f"Analyzed {ws.study.model_path.name} in {time.time() - t:.0f}s: {len(ws.regions)} regions "
        f"({counts['linear']} linear, {counts['pair']} pairs, {counts['branch']} branches).")
    say(f"Parameters {report.big(metrics.count_params(ws.base))}, MACs {report.big(metrics.count_macs(ws.base))}. "
        f"Current global error (search): {report.pct(err)} with {len(ws.log.edits)} edits.")
    say(f"Report sections 1-3 written to {ws.study.report_path}.")
    return 0


# --------------------------------------------------------------- fit/apply
def _try(ws: Workspace, region_id: str, replacement: str, full: bool):
    region = ws.region(region_id)
    spec = T.Spec.parse(replacement)
    T.check_level(region, spec)
    hit = ws.conflict(region)
    if hit:
        raise T.TransformError(f"{region.id} overlaps nodes already changed by {hit} (one edit per region)")
    edits = ws.log.edits
    cur = ws.current()
    split = "search" if full else "quick"
    err_cur = ws.error(cur, edits, split)
    candidate = Edit(ws.log.next_id(), region.id, str(spec) if spec.channels is None else "width",
                     channels=spec.channels)
    fitted = ws.load_fit(edits, candidate) if full else None
    if fitted is None:
        fitted = T.fit(cur, region, spec, ws.fit_context(split))
        if full:
            ws.save_fit(edits, candidate, fitted)
    if spec.kind == "width":
        candidate.channels = [int(c) for c in fitted.arrays["keep"]]
        candidate.replacement = f"width={len(candidate.channels)}"
    g2 = cur.copy()
    T.apply(g2, region, fitted)
    err_new = ws.error(g2, edits + [candidate] if full else None, split)
    p_cur, p_new = metrics.count_params(cur), metrics.count_params(g2)
    m_cur, m_new = metrics.count_macs(cur), metrics.count_macs(g2)
    candidate.error_increase = err_new - err_cur
    candidate.global_error_after = err_new
    candidate.params_saved = p_cur - p_new
    candidate.macs_saved = m_cur - m_new
    candidate.local_error = fitted.meta.get("local_error")
    return region, spec, fitted, candidate, cur, g2, err_cur, err_new


def _print_result(ws, region, fitted, cand, err_cur, err_new, full: bool) -> bool:
    p_base = metrics.count_params(ws.base)
    m_base = metrics.count_macs(ws.base)
    ok = cand.error_increase <= FINDING_LIMIT and (cand.params_saved > 0 or cand.macs_saved > 0)
    split = "search split" if full else "quick subset"
    say(f"{region.id} {cand.replacement} ({region.level} `{region.main_node}`)")
    if cand.local_error is not None:
        extra = ""
        if "kept_importance" in fitted.meta:
            extra = f" (kept {fitted.meta['kept']}/{fitted.meta['hidden']} channels holding {report.pct(fitted.meta['kept_importance'])} of importance)"
        say(f"local error: {report.fmt(cand.local_error)}{extra}")
    say(f"global error ({split}): {report.pct(err_cur)} → {report.pct(err_new)}, "
        f"error increase {report.pct(cand.error_increase)} (limit {report.pct(FINDING_LIMIT)}: {'OK' if ok else 'ABOVE LIMIT'})")
    say(f"saves: {cand.params_saved:,} parameters ({report.pct(cand.params_saved / p_base)} of base), "
        f"{report.big(cand.macs_saved)} MACs ({report.pct(cand.macs_saved / m_base)} of base)")
    return ok


def cmd_fit(study_dir: str, region_id: str, replacement: str, full: bool) -> int:
    ws = _ws(study_dir)
    region, spec, fitted, cand, cur, g2, err_cur, err_new = _try(ws, region_id, replacement, full)
    ok = _print_result(ws, region, fitted, cand, err_cur, err_new, full)
    if not full:
        say("(quick screening; run with --full for the verification numbers used by `lap apply`)")
    else:
        say("verified: within the limit, `lap apply` will accept it" if ok else "not verified: `lap apply` would reject it")
    return 0


def cmd_apply(study_dir: str, region_id: str, replacement: str, finding: str) -> int:
    ws = _ws(study_dir)
    region, spec, fitted, cand, cur, g2, err_cur, err_new = _try(ws, region_id, replacement, True)
    ok = _print_result(ws, region, fitted, cand, err_cur, err_new, True)
    if not ok:
        say("REJECTED: error increase above the limit or no savings. Nothing changed.")
        return 1
    cand.finding = finding
    ws.log.edits.append(cand)
    ws.log.save(ws.study.edits_path)
    g2.save(ws.cache / "current.onnx")
    (ws.cache / "current.json").write_text(json.dumps({"key": chain_key(ws.log.edits)}))
    _refresh_overview_and_map(ws, g2)
    say(f"APPLIED as {cand.id} (finding {finding}). Global error now {report.pct(err_new)} on the search split.")
    return 0


# ----------------------------------------------------------------- evaluate
def cmd_evaluate(study_dir: str, quick: bool) -> int:
    ws = _ws(study_dir)
    cur = ws.current()
    split = "quick" if quick else "search"
    err = ws.error(cur, ws.log.edits, split)
    say(f"{len(ws.log.edits)} edits · global error ({split}): {report.pct(err)} · parameters "
        f"{report.big(metrics.count_params(cur))} / {report.big(metrics.count_params(ws.base))} · MACs "
        f"{report.big(metrics.count_macs(cur))} / {report.big(metrics.count_macs(ws.base))}")
    return 0


# --------------------------------------------------------------------- undo
def cmd_undo(study_dir: str, edit_id: str) -> int:
    ws = _ws(study_dir)
    ids = [e.id for e in ws.log.edits]
    if edit_id not in ids:
        say(f"unknown edit {edit_id}; edits: {', '.join(ids) or 'none'}")
        return 1
    k = ids.index(edit_id)
    removed = ws.log.edits[k:]
    ws.log.edits = ws.log.edits[:k]
    ws.log.save(ws.study.edits_path)
    cur = ws.current()
    _refresh_overview_and_map(ws, cur)
    say(f"Removed {', '.join(e.id + ' (' + e.region + ' ' + e.replacement + ')' for e in removed)}. "
        f"{len(ws.log.edits)} edits remain; global error {report.pct(ws.error(cur, ws.log.edits, 'search'))}.")
    if len(removed) > 1:
        say("Later edits were removed because they were fitted on top of the undone one. Re-apply them if wanted.")
    return 0


# ----------------------------------------------------------------- finalize
def _potential(e: Edit) -> float:
    return e.params_saved / (max(e.error_increase, 0.0) + 1e-4)


def _run_eval(ws: Workspace, model_path) -> str:
    cmd = ws.study.evaluate_cmd.replace("{model}", shlex.quote(str(model_path)))
    try:
        r = subprocess.run(cmd, shell=True, cwd=ws.study.root, capture_output=True, text=True, timeout=EVAL_TIMEOUT)
    except subprocess.TimeoutExpired:
        return f"(evaluation command timed out after {EVAL_TIMEOUT}s)"
    text = r.stdout
    if r.returncode != 0:
        text += f"\n(exit code {r.returncode})\n{r.stderr[-2000:]}"
    return text


def cmd_finalize(study_dir: str) -> int:
    ws = _ws(study_dir)
    edits = list(ws.log.edits)
    dropped: list[str] = []
    while True:
        cur = ws.build(edits, progress)
        err_h = ws.error(cur, edits, "heldout")
        if err_h <= COMBINED_LIMIT or not edits:
            break
        worst = min(edits, key=_potential)
        say(f"held-out error {report.pct(err_h)} above {report.pct(COMBINED_LIMIT)}: dropping {worst.id} "
            f"(finding {worst.finding or '–'}, lowest potential)")
        dropped.append(worst.id)
        edits = [e for e in edits if e.id != worst.id]
    if dropped:
        ws.log.edits = edits
        ws.log.save(ws.study.edits_path)
    cur = ws.build(edits, progress)
    err_s = ws.error(cur, edits, "search")
    out_path = ws.study.root / "optimized.onnx"
    cur.save(out_path)
    evals = []
    if ws.study.evaluate_cmd:
        progress("evaluation command: original model")
        evals.append(("original model", _run_eval(ws, ws.study.model_path)))
        progress("evaluation command: optimized model")
        evals.append(("optimized model", _run_eval(ws, out_path)))
    report.update(ws.study.report_path, {
        1: sections.overview(ws, _notes(ws), cur, err_s, err_h),
        2: sections.network_map(ws),
        5: sections.combined(ws, edits, err_s, err_h, ws.base, cur, dropped, evals),
    }, _title(ws))
    p0, p1 = metrics.count_params(ws.base), metrics.count_params(cur)
    say(f"Finalized: {len(edits)} edits, parameters {report.big(p0)} → {report.big(p1)} (−{report.pct((p0 - p1) / p0)}), "
        f"global error search {report.pct(err_s)}, held-out {report.pct(err_h)} (limit {report.pct(COMBINED_LIMIT)}).")
    if dropped:
        say(f"Dropped edits: {', '.join(dropped)}. Set their findings back to `verified` in section 4.")
    say(f"Optimized model: {out_path}")
    for title, text in evals:
        say(f"--- evaluation, {title} ---")
        say(text.strip())
    return 0
