"""report.md: generated sections between markers; the LLM's sections are preserved byte for byte."""

from __future__ import annotations

import re
from pathlib import Path

TITLES = {
    1: "1. Overview",
    2: "2. Network map",
    3: "3. Per-region analysis",
    4: "4. Findings",
    5: "5. Combined result",
    6: "6. Experiment log",
}
GENERATED = (1, 2, 3, 5)

LLM_TEMPLATE = {
    4: """<!-- Written by the LLM. One subsection per finding, never deleted, ranked by potential.
Template:

### F001: <short title>
- Status: proposed | verified | applied | rejected | superseded by F00x
- Region: R0xx (<main node>), replacement: <remove | width=k | rank=r>
- Local error: … · Error increase: … · Saves: … parameters, … MACs
- Confidence: high | medium | low (input coverage …)
- Evidence: <signals from sections 2-3 and experiments>
- Reasoning: <why this chunk can be simplified, in the context of the whole network>
-->
""",
    6: """<!-- Written by the LLM. One line per experiment, newest last:
- <date> <session/LLM model> · <command> · <result> · <decision and one-line reason>
-->
""",
}


def begin(n: int) -> str:
    return f"<!-- smol:begin {n} -->"


def end(n: int) -> str:
    return f"<!-- smol:end {n} -->"


def template(title: str) -> str:
    parts = [f"# {title}\n"]
    for n, t in TITLES.items():
        parts.append(f"\n## {t}\n\n")
        if n in GENERATED:
            parts.append(f"{begin(n)}\n_Not generated yet._\n{end(n)}\n")
        else:
            parts.append(LLM_TEMPLATE[n])
    return "".join(parts)


def update(path: Path, sections: dict[int, str], title: str) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else template(title)
    for n, body in sections.items():
        pattern = re.compile(re.escape(begin(n)) + r".*?" + re.escape(end(n)), re.S)
        block = f"{begin(n)}\n{body.rstrip()}\n{end(n)}"
        if pattern.search(text):
            text = pattern.sub(lambda _m: block, text, count=1)
        else:
            text = text.rstrip() + f"\n\n## {TITLES[n]}\n\n{block}\n"
    path.write_text(text, encoding="utf-8", newline="\n")


# ----------------------------------------------------------------- format
def fmt(x, digits: int = 4) -> str:
    if x is None:
        return "–"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if x == 0:
            return "0"
        if abs(x) >= 1000:
            return f"{x:,.0f}"
        return f"{x:.{digits}g}"
    return str(x)


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.3g}%"


def big(n: int) -> str:
    for unit, div in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.3g}{unit}"
    return str(n)


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(out)


def short(name: str, n: int = 60) -> str:
    return name if len(name) <= n else "…" + name[-(n - 1):]
