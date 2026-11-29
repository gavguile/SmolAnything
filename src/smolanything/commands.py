"""Implementation of the `smol` commands. Output is compact plain text meant to be read by an LLM."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time

from . import metrics, report, sections
from . import transforms as T
from .study import Study
from .workspace import Edit, Workspace, chain_key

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
    return json.loads((ws.cache / "base.json").read_text(encoding="utf-8"))["notes"]


def _refresh_overview_and_map(ws: Workspace, cur=None) -> None:
    cur = cur if cur is not None else ws.current()
    err = ws.error(cur, ws.log.edits, "search")
    report.update(ws.study.report_path, {1: sections.overview(ws, _notes(ws), cur, err), 2: sections.network_map(ws)},
                  _title(ws))


# --------------------------------------------------------------------- init
def cmd_init(study_dir: str, model: str, calibration: str) -> int:
    s = Study.init(study_dir, model, calibration)
    say(f"Created study in {s.root}: study.json, context.md, edits.json, .gitignore")
    say("Next: fill in context.md, optionally set 'outputs' and 'evaluate' in study.json, then run `smol analyze`.")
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
    (ws.cache / "analysis.json").write_text(json.dumps(stats, indent=1), encoding="utf-8", newline="\n")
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
    say(f"Parameters {report.big(metrics.count_params(ws.base))}, MACs {report.big(ws.macs(ws.base))}. "
        f"Current global error (search): {report.pct(err)} with {len(ws.log.edits)} edits.")
    say(f"Report sections 1-3 written to {ws.study.report_path}.")
    return 0


# --------------------------------------------------------------- fit/apply
class _Trial:
    """Shared state for evaluating replacements of one region on top of the current model."""

    def __init__(self, ws: Workspace, region_id: str, full: bool):
        self.ws = ws
        self.region = ws.region(region_id)
        if not ws.is_evaluated(self.region):
            raise T.TransformError(f"{self.region.id} only affects outputs that are not evaluated "
                                   f"({', '.join(ws.output_names())} are); changing it cannot be verified. "
                                   "See `prune_unevaluated_outputs` in study.json instead.")
        hit = ws.conflict(self.region)
        if hit:
            raise T.TransformError(f"{self.region.id} overlaps nodes already changed by {hit} (one edit per region)")
        self.full = full
        self.split = "search" if full else "quick"
        self.edits = ws.log.edits
        self.cur = ws.current()
        self.err_cur = ws.error(self.cur, self.edits, self.split)
        self.ctx = ws.fit_context(self.split)
        self.p_cur, self.m_cur = metrics.count_params(self.cur), ws.macs(self.cur)

    def run(self, spec: T.Spec):
        T.check_level(self.region, spec)
        ws = self.ws
        cand = Edit(ws.log.next_id(), self.region.id, str(spec) if spec.channels is None else "width",
                    channels=spec.channels)
        fitted = ws.load_fit(self.edits, cand) if self.full else None
        if fitted is None:
            fitted = T.fit(self.cur, self.region, spec, self.ctx)
            if self.full:
                ws.save_fit(self.edits, cand, fitted)
        if spec.kind == "width":
            cand.channels = [int(c) for c in fitted.arrays["keep"]]
            cand.replacement = f"width={len(cand.channels)}"
        g2 = self.cur.copy()
        T.apply(g2, self.region, fitted)
        err_new = ws.error(g2, self.edits + [cand] if self.full else None, self.split)
        cand.error_increase = err_new - self.err_cur
        cand.global_error_after = err_new
        cand.params_saved = self.p_cur - metrics.count_params(g2)
        cand.macs_saved = self.m_cur - ws.macs(g2)
        cand.local_error = fitted.meta.get("local_error")
        return fitted, cand, g2


def _ok(ws: Workspace, cand: Edit) -> bool:
    return cand.error_increase <= ws.study.finding_limit and (cand.params_saved > 0 or cand.macs_saved > 0)


def _print_header(tr: _Trial) -> None:
    split = "search split" if tr.full else "quick subset"
    say(f"{tr.region.id} ({tr.region.level} `{tr.region.main_node}`), {split}; current global error "
        f"{report.pct(tr.err_cur)}; per-finding limit {report.pct(tr.ws.study.finding_limit)}")


def _print_table(ws: Workspace, rows: list[tuple[T.Fitted, Edit]]) -> None:
    p_base, m_base = metrics.count_params(ws.base), ws.macs(ws.base)
    table = []
    for fitted, c in rows:
        per = c.params_saved / max(100 * c.error_increase, 1e-3) / 1000 if c.params_saved > 0 else 0
        table.append([c.replacement, report.fmt(c.local_error), report.pct(c.global_error_after),
                      report.pct(c.error_increase), f"{report.big(c.params_saved)} ({report.pct(c.params_saved / p_base)})",
                      f"{report.big(c.macs_saved)} ({report.pct(c.macs_saved / m_base)})",
                      f"{per:,.0f}k", "yes" if _ok(ws, c) else "NO"])
    say(report.table(["Replacement", "Local error", "Global error", "Increase", "Params saved", "MACs saved",
                      "Params per 1% error", "Within limit"], table))


def _specs(replacement: str) -> list[T.Spec]:
    """`width=32,64,128` → three specs (same kind, several sizes)."""
    kind, _, vals = replacement.partition("=")
    if vals and "," in vals and not vals.startswith("@"):
        return [T.Spec.parse(f"{kind}={v.strip()}") for v in vals.split(",") if v.strip()]
    return [T.Spec.parse(replacement)]


def cmd_fit(study_dir: str, region_id: str, replacement: str, full: bool) -> int:
    ws = _ws(study_dir)
    tr = _Trial(ws, region_id, full)
    _print_header(tr)
    rows = []
    for spec in _specs(replacement):
        try:
            fitted, cand, _ = tr.run(spec)
            rows.append((fitted, cand))
        except T.TransformError as e:
            say(f"{spec}: {e}")
    if rows:
        _print_table(ws, rows)
    if not full:
        say("Quick screening. `--full` gives the verification numbers that `smol apply` uses.")
    return 0


def cmd_apply(study_dir: str, region_id: str, replacement: str, finding: str) -> int:
    ws = _ws(study_dir)
    specs = _specs(replacement)
    if len(specs) != 1:
        say("apply takes exactly one replacement")
        return 1
    tr = _Trial(ws, region_id, True)
    _print_header(tr)
    fitted, cand, g2 = tr.run(specs[0])
    _print_table(ws, [(fitted, cand)])
    if not _ok(ws, cand):
        say("REJECTED: error increase above the limit or no savings. Nothing changed.")
        return 1
    cand.finding = finding
    ws.log.edits.append(cand)
    ws.log.save(ws.study.edits_path)
    g2.save(ws.cache / "current.onnx")
    (ws.cache / "current.json").write_text(json.dumps({"key": chain_key(ws.log.edits)}), encoding="utf-8", newline="\n")
    _refresh_overview_and_map(ws, g2)
    say(f"APPLIED as {cand.id} (finding {finding}). Global error now {report.pct(cand.global_error_after)} on the "
        f"search split; remaining budget to the combined limit {report.pct(ws.study.combined_limit - cand.global_error_after)}.")
    return 0


# ----------------------------------------------------------------- evaluate
def cmd_evaluate(study_dir: str, quick: bool) -> int:
    ws = _ws(study_dir)
    cur = ws.current()
    split = "quick" if quick else "search"
    err = ws.error(cur, ws.log.edits, split)
    p0, p1 = metrics.count_params(ws.base), metrics.count_params(cur)
    m0, m1 = ws.macs(ws.base), ws.macs(cur)
    say(f"{len(ws.log.edits)} edits · global error ({split}): {report.pct(err)} · remaining budget to the combined "
        f"limit: {report.pct(ws.study.combined_limit - err)}")
    say(f"parameters {report.big(p1)} of {report.big(p0)} (−{report.pct((p0 - p1) / p0)}) · MACs {report.big(m1)} of "
        f"{report.big(m0)} (−{report.pct((m0 - m1) / m0)})")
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


def quote_path(path) -> str:
    """Quote a path for the platform shell that runs the evaluate command (cmd.exe on Windows, sh elsewhere)."""
    return subprocess.list2cmdline([str(path)]) if os.name == "nt" else shlex.quote(str(path))


def _run_eval(ws: Workspace, model_path) -> str:
    cmd = ws.study.evaluate_cmd.replace("{model}", quote_path(model_path))
    try:
        r = subprocess.run(cmd, shell=True, cwd=ws.study.root, capture_output=True, timeout=EVAL_TIMEOUT,
                           encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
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
    topo = ws.topological(edits)
    if [e.id for e in topo] != [e.id for e in edits]:
        progress("refitting all edits in upstream-first order")
        err_applied = ws.error(ws.build(edits, progress), edits, "search")
        err_topo = ws.error(ws.build(topo, progress), topo, "search")
        if err_topo < err_applied:
            say(f"Reordered edits upstream-first and refitted them: global error (search) {report.pct(err_applied)} → "
                f"{report.pct(err_topo)}.")
            edits = topo
            ws.log.edits = topo
            ws.log.save(ws.study.edits_path)
        else:
            say(f"Upstream-first order would not help ({report.pct(err_topo)} vs {report.pct(err_applied)}); kept the order.")
    while True:
        cur = ws.build(edits, progress)
        err_h = ws.error(cur, edits, "heldout")
        if err_h <= ws.study.combined_limit or not edits:
            break
        worst = min(edits, key=_potential)
        say(f"held-out error {report.pct(err_h)} above {report.pct(ws.study.combined_limit)}: dropping {worst.id} "
            f"(finding {worst.finding or '–'}, lowest potential)")
        dropped.append(worst.id)
        edits = [e for e in edits if e.id != worst.id]
    if dropped:
        ws.log.edits = edits
        ws.log.save(ws.study.edits_path)
    cur = ws.build(edits, progress)
    err_s = ws.error(cur, edits, "search")
    out_path = ws.study.root / "optimized.onnx"
    export = ws.pruned_to_evaluated(cur) if ws.study.prune_unevaluated_outputs else cur
    export.save(out_path)
    evals = []
    if ws.study.evaluate_cmd:
        progress("evaluation command: original model")
        evals.append(("original model", _run_eval(ws, ws.study.model_path)))
        progress("evaluation command: optimized model")
        evals.append(("optimized model", _run_eval(ws, out_path)))
    report.update(ws.study.report_path, {
        1: sections.overview(ws, _notes(ws), cur, err_s, err_h),
        2: sections.network_map(ws),
        5: sections.combined(ws, edits, err_s, err_h, ws.base, export, dropped, evals, edited=cur),
    }, _title(ws))
    p0, p1 = metrics.count_params(ws.base), metrics.count_params(export)
    say(f"Finalized: {len(edits)} edits, parameters {report.big(p0)} → {report.big(p1)} (−{report.pct((p0 - p1) / p0)}), "
        f"global error search {report.pct(err_s)}, held-out {report.pct(err_h)} (limit {report.pct(ws.study.combined_limit)}).")
    if dropped:
        say(f"Dropped edits: {', '.join(dropped)}. Set their findings back to `verified` in section 4.")
    say(f"Optimized model: {out_path}")
    for title, text in evals:
        say(f"--- evaluation, {title} ---")
        say(text.strip())
    return 0
