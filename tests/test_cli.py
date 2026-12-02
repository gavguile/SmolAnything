import json

import models

from smolanything import report
from smolanything.__main__ import main


def test_report_update_preserves_llm_sections(tmp_path):
    p = tmp_path / "report.md"
    report.update(p, {1: "first"}, "T")
    text = p.read_text(encoding="utf-8").replace("<!-- Written by the LLM. One line per experiment", "MY NOTES\n<!-- x")
    text = text.replace("## 4. Findings\n", "## 4. Findings\n\n### F001: kept exactly as written  \n")
    p.write_text(text, encoding="utf-8", newline="\n")
    before = p.read_text(encoding="utf-8")
    report.update(p, {1: "second", 3: "analysis"}, "T")
    after = p.read_text(encoding="utf-8")
    assert "second" in after and "first" not in after and "analysis" in after
    for marker in ("MY NOTES", "### F001: kept exactly as written  \n"):
        assert marker in before and marker in after


def test_end_to_end(tmp_path, capsys):
    path, calib = models.save(models.residual_mlp(blocks=2, hidden=48), tmp_path / "m", 40)
    s = tmp_path / "study"
    assert main(["init", str(s), "--model", str(path), "--calibration", str(calib)]) == 0
    assert main(["analyze", str(s)]) == 0
    rep = (s / "report.md").read_text(encoding="utf-8")
    assert "## 3. Per-region analysis" in rep and "Ablation error" in rep
    # Paths are shown relative to the study (the report is shared), never absolute.
    assert "**Model:** `../m/model.onnx`" in rep and str(tmp_path) not in rep
    regions = json.loads((s / ".smol" / "regions.json").read_text(encoding="utf-8"))
    pair = next(r["id"] for r in regions if r["level"] == "pair")
    branch = next(r["id"] for r in regions if r["level"] == "branch" and pair in r["children"])

    assert main(["fit", str(s), pair, "width=47"]) == 0
    assert main(["fit", str(s), pair, "width=47", "--full"]) == 0
    code = main(["apply", str(s), pair, "width=47", "--finding", "F001"])
    edits = json.loads((s / "edits.json").read_text(encoding="utf-8"))["edits"]
    if code == 0:
        assert edits[0]["id"] == "E001" and len(edits[0]["channels"]) == 47
        # The branch containing the edited pair is no longer available.
        assert main(["fit", str(s), branch, "remove"]) == 1
        assert main(["evaluate", str(s), "--quick"]) == 0
        assert main(["undo", str(s), "E001"]) == 0
        assert json.loads((s / "edits.json").read_text(encoding="utf-8"))["edits"] == []
    assert main(["finalize", str(s)]) == 0
    assert (s / "optimized.onnx").exists()
    assert "## 5. Combined result" in (s / "report.md").read_text(encoding="utf-8")


def test_unevaluated_outputs_guarded_and_pruned(tmp_path):
    import onnx

    model = models.two_outputs()
    main_out, side_out = (o.name for o in model.graph.output)
    path, calib = models.save(model, tmp_path / "m", 30)
    s = tmp_path / "study"
    assert main(["init", str(s), "--model", str(path), "--calibration", str(calib)]) == 0
    cfg = json.loads((s / "study.json").read_text(encoding="utf-8"))
    cfg.update({"outputs": [main_out], "prune_unevaluated_outputs": True})
    (s / "study.json").write_text(json.dumps(cfg), encoding="utf-8", newline="\n")
    assert main(["analyze", str(s)]) == 0
    assert "not evaluated" in (s / "report.md").read_text(encoding="utf-8")
    regions = json.loads((s / ".smol" / "regions.json").read_text(encoding="utf-8"))
    side_pair = next(r["id"] for r in regions if r["level"] == "pair" and "side1" in r["main_node"])
    assert main(["fit", str(s), side_pair, "width=12"]) == 1  # refused: cannot be verified
    assert main(["finalize", str(s)]) == 0
    exported = onnx.load(str(s / "optimized.onnx"))
    assert [o.name for o in exported.graph.output] == [main_out]


def test_topological_order_of_edits(tmp_path):
    from smolanything.study import Study
    from smolanything.workspace import Edit, Workspace

    path, calib = models.save(models.residual_mlp(blocks=2, hidden=48), tmp_path / "m", 30)
    s = tmp_path / "study"
    main(["init", str(s), "--model", str(path), "--calibration", str(calib)])
    ws = Workspace(Study.load(s))
    ws.prepare()
    pairs = [r for r in ws.regions if r.level == "pair"]
    late, early = Edit("E001", pairs[1].id, "width=40"), Edit("E002", pairs[0].id, "width=40")
    assert [e.id for e in ws.topological([late, early])] == ["E002", "E001"]


def test_study_limits_configurable(tmp_path):
    import pytest

    from smolanything.study import Study, StudyError

    path, calib = models.save(models.mlp(), tmp_path / "m", 10)
    s = tmp_path / "study"
    main(["init", str(s), "--model", str(path), "--calibration", str(calib)])
    cfg = json.loads((s / "study.json").read_text(encoding="utf-8"))
    assert Study.load(s).finding_limit == 0.01
    cfg["limits"] = {"finding": 0.002, "combined": 0.01}
    (s / "study.json").write_text(json.dumps(cfg), encoding="utf-8", newline="\n")
    st = Study.load(s)
    assert (st.finding_limit, st.combined_limit) == (0.002, 0.01)
    cfg["limits"] = {"finding": 0.05, "combined": 0.01}
    (s / "study.json").write_text(json.dumps(cfg), encoding="utf-8", newline="\n")
    with pytest.raises(StudyError):
        Study.load(s)


def test_finalize_runs_evaluate_command(tmp_path):
    """The evaluate command gets a quoted model path (spaces, any platform shell) and its UTF-8 output is reported."""
    import sys

    from smolanything.commands import quote_path

    path, calib = models.save(models.mlp(), tmp_path / "m", 20)
    s = tmp_path / "my study"
    main(["init", str(s), "--model", str(path), "--calibration", str(calib)])
    cfg = json.loads((s / "study.json").read_text(encoding="utf-8"))
    script = "import os, sys; print('exists', os.path.isfile(sys.argv[1]), '→ ok')"
    cfg["evaluate"] = f"{quote_path(sys.executable)} -c \"{script}\" {{model}}"
    (s / "study.json").write_text(json.dumps(cfg), encoding="utf-8", newline="\n")
    assert main(["analyze", str(s)]) == 0
    assert main(["finalize", str(s)]) == 0
    rep = (s / "report.md").read_text(encoding="utf-8")
    assert "exists True → ok" in rep
