"""Study state: cached base model, regions, reference outputs, edit log, current model, error cache."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx

from . import metrics, runtime
from . import transforms as T
from .data import Calibration, Splits
from .graph import Graph
from .loader import float_output_names, model_input_names, prepare_base_model
from .regions import Region, detect_regions, load_regions, save_regions
from .study import Study, StudyError, dir_hash, file_hash

LOADER_VERSION = 6



class WorkspaceError(Exception):
    pass


@dataclass
class Edit:
    id: str
    region: str
    replacement: str
    finding: str = ""
    channels: list[int] | None = None
    error_increase: float = 0.0
    global_error_after: float = 0.0
    params_saved: int = 0
    macs_saved: int = 0
    local_error: float | None = None

    def spec(self) -> T.Spec:
        if self.replacement.startswith("width") and self.channels is not None:
            return T.Spec("width", channels=list(self.channels))
        return T.Spec.parse(self.replacement)


@dataclass
class EditLog:
    base_model_sha256: str | None = None
    calibration_sha256: str | None = None
    edits: list[Edit] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> EditLog:
        if not path.exists():
            return cls()
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(d.get("base_model_sha256"), d.get("calibration_sha256"), [Edit(**e) for e in d.get("edits", [])])

    def save(self, path: Path) -> None:
        d = {"version": 1, "base_model_sha256": self.base_model_sha256, "calibration_sha256": self.calibration_sha256,
             "edits": [{k: v for k, v in e.__dict__.items() if v is not None} for e in self.edits]}
        text = json.dumps(d, indent=2)
        # Keep channel lists on one line so the file stays readable.
        text = re.sub(r"\[\s*(\d+(?:,\s*\d+)*)\s*\]", lambda m: "[" + ", ".join(m.group(1).split()).replace(",,", ",") + "]", text)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")

    def next_id(self) -> str:
        n = max([int(e.id[1:]) for e in self.edits] + [0]) + 1
        return f"E{n:03d}"


def chain_key(edits: list[Edit]) -> str:
    """Identifies a model state: the ordered list of (region, replacement, channels)."""
    payload = json.dumps([[e.region, e.replacement, e.channels] for e in edits])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class Workspace:
    def __init__(self, study: Study):
        self.study = study
        self.cache = study.cache_dir
        runtime.SCRATCH = self.cache
        self._base: Graph | None = None
        self._regions: list[Region] | None = None
        self._calib: Calibration | None = None
        self._refs: dict[str, dict[str, np.ndarray]] = {}
        header = onnx.load(str(study.model_path), load_external_data=False)
        self._input_names = model_input_names(header)
        self._input_ranks = {i.name: len(i.type.tensor_type.shape.dim) for i in header.graph.input
                             if i.name in self._input_names and i.type.tensor_type.HasField("shape")}
        self.log = EditLog.load(study.edits_path)

    # ------------------------------------------------------------- basics
    @property
    def calib(self) -> Calibration:
        if self._calib is None:
            self._calib = Calibration(self.study.calibration_dir, self._input_names, self._input_ranks)
        return self._calib

    @property
    def splits(self) -> Splits:
        return self.calib.splits()

    def hashes(self) -> tuple[str, str]:
        hc = self.cache / "hashes.json"
        return file_hash(self.study.model_path, hc), dir_hash(self.study.calibration_dir, self._input_names, hc)

    def output_names(self) -> list[str]:
        if self.study.outputs:
            return list(self.study.outputs)
        return float_output_names(self.base.model)

    def _base_meta_path(self) -> Path:
        return self.cache / "base.json"

    def base_is_current(self) -> bool:
        p = self._base_meta_path()
        if not p.exists() or not (self.cache / "base.onnx").exists():
            return False
        meta = json.loads(p.read_text(encoding="utf-8"))
        mh, ch = self.hashes()
        return meta.get("model") == mh and meta.get("calibration") == ch and meta.get("loader") == LOADER_VERSION

    def prepare(self, force: bool = False) -> dict:
        """Build base model, regions and reference outputs if missing or outdated. Returns loader notes."""
        meta_p = self._base_meta_path()
        if not force and self.base_is_current():
            return json.loads(meta_p.read_text(encoding="utf-8"))["notes"]
        for f in self.cache.glob("*"):
            if f.is_file() and f.name != "hashes.json":
                f.unlink()
        for d in ("fits",):
            for f in (self.cache / d).glob("*") if (self.cache / d).exists() else []:
                f.unlink()
        t = time.time()
        g, notes = prepare_base_model(self.study.model_path, self.calib, self.splits.quick)
        g.save(self.cache / "base.onnx")
        regions = detect_regions(g)
        save_regions(regions, self.cache / "regions.json")
        self._base, self._regions = g, regions
        outs = self.output_names()
        missing = [o for o in outs if o not in g.graph_outputs]
        if missing:
            raise StudyError(f"outputs {missing} are not model outputs; available: {g.graph_outputs}")
        for split in ("search", "heldout"):
            ref = metrics.compute_reference(g, self.calib, self.splits.get(split), outs)
            np.savez(self.cache / f"reference_{split}.npz", **{_key(k): v for k, v in ref.items()})
        notes["seconds"] = round(time.time() - t, 1)
        mh, ch = self.hashes()
        meta_p.write_text(json.dumps({"model": mh, "calibration": ch, "loader": LOADER_VERSION, "notes": notes}, indent=1), encoding="utf-8", newline="\n")
        if self.log.base_model_sha256 is None:
            self.log.base_model_sha256, self.log.calibration_sha256 = mh, ch
            self.log.save(self.study.edits_path)
        return notes

    def check_log_hashes(self) -> None:
        mh, ch = self.hashes()
        if self.log.edits and (self.log.base_model_sha256 != mh or self.log.calibration_sha256 != ch):
            raise WorkspaceError("the model or calibration data changed since the edits in edits.json were made; "
                                 "the edits are no longer valid (start a new study or remove the edits)")

    @property
    def base(self) -> Graph:
        if self._base is None:
            if not self.base_is_current():
                raise WorkspaceError("run `smol analyze` first (base model missing or outdated)")
            self._base = Graph(onnx.load(str(self.cache / "base.onnx")))
            self._base.infer()
        return self._base

    @property
    def regions(self) -> list[Region]:
        if self._regions is None:
            self._regions = load_regions(self.cache / "regions.json")
        return self._regions

    def region(self, rid: str) -> Region:
        for r in self.regions:
            if r.id == rid.upper():
                return r
        raise WorkspaceError(f"unknown region {rid}")

    def reference(self, split: str) -> dict[str, np.ndarray]:
        """Reference outputs for a split ("search", "heldout" or "quick", which is a subset of search)."""
        if split == "quick":
            search = self.reference("search")
            pos = {i: k for k, i in enumerate(self.splits.search)}
            sel = [pos[i] for i in self.splits.quick]
            return {n: v[sel] for n, v in search.items()}
        if split not in self._refs:
            with np.load(self.cache / f"reference_{split}.npz") as data:  # closed at once: Windows cannot delete open files
                self._refs[split] = {n: data[_key(n)] for n in self.output_names()}
        return self._refs[split]

    # ------------------------------------------------------- edits / state
    def touched_by(self, edits: list[Edit]) -> dict[str, str]:
        touched = {}
        for e in edits:
            for n in self.region(e.region).nodes:
                touched.setdefault(n, e.id)
        return touched

    def macs(self, graph: Graph) -> int:
        return metrics.count_macs(graph, self.calib.sample(self.splits.quick[0]))

    def evaluated_nodes(self) -> set[str]:
        """Nodes that can influence at least one evaluated output."""
        if getattr(self, "_live", None) is None:
            g = self.base
            live: set[str] = set()
            stack = list(self.output_names())
            seen: set[str] = set()
            while stack:
                t = stack.pop()
                if t in seen:
                    continue
                seen.add(t)
                n = g.producer.get(t)
                if n is not None and n.name not in live:
                    live.add(n.name)
                    stack.extend(i for i in n.input if i)
            self._live = live
        return self._live

    def is_evaluated(self, region: Region) -> bool:
        live = self.evaluated_nodes()
        return any(n in live for n in region.nodes)

    def pruned_to_evaluated(self, graph: Graph) -> Graph:
        g = graph.copy()
        keep = [o for o in g.model.graph.output if o.name in set(self.output_names())]
        del g.model.graph.output[:]
        g.model.graph.output.extend(keep)
        g.invalidate()
        g.eliminate_dead_nodes()
        g.infer()
        return g

    def conflict(self, region: Region, edits: list[Edit] | None = None) -> str | None:
        touched = self.touched_by(self.log.edits if edits is None else edits)
        for n in region.nodes:
            if n in touched:
                return touched[n]
        return None

    def topological(self, edits: list[Edit]) -> list[Edit]:
        """Edits ordered upstream-first (by the earliest base-graph position of their region), so that every
        fit sees, and compensates, all upstream changes."""
        pos = self.base.position
        return sorted(edits, key=lambda e: min(pos.get(n, 1 << 30) for n in self.region(e.region).nodes))

    def fit_context(self, split: str) -> T.FitContext:
        return T.FitContext(self.calib, self.splits.get(split), self.base)

    def _fit_cache(self, prior: list[Edit], edit: Edit) -> Path:
        d = self.cache / "fits"
        d.mkdir(exist_ok=True)
        return d / f"{chain_key(prior + [edit])}.npz"

    def save_fit(self, prior: list[Edit], edit: Edit, fitted: T.Fitted) -> None:
        np.savez(self._fit_cache(prior, edit), **fitted.arrays, __meta__=json.dumps(fitted.meta), __spec__=fitted.spec)

    def load_fit(self, prior: list[Edit], edit: Edit) -> T.Fitted | None:
        p = self._fit_cache(prior, edit)
        if not p.exists():
            return None
        with np.load(p) as d:
            arrays = {k: d[k] for k in d.files if not k.startswith("__")}
            return T.Fitted(str(d["__spec__"]), arrays, json.loads(str(d["__meta__"])))

    def build(self, edits: list[Edit], progress=None) -> Graph:
        """Base model with `edits` applied in order (fitted weights from cache, refit if missing)."""
        key = chain_key(edits)
        cur_p = self.cache / "current.onnx"
        cur_meta = self.cache / "current.json"
        if not edits:
            return self.base
        if cur_p.exists() and cur_meta.exists() and json.loads(cur_meta.read_text(encoding="utf-8")).get("key") == key:
            g = Graph(onnx.load(str(cur_p)))
            g.infer()
            return g
        g = self.base.copy()
        for k, e in enumerate(edits):
            region = self.region(e.region)
            fitted = self.load_fit(edits[:k], e)
            if fitted is None:
                if progress:
                    progress(f"refitting {e.id} ({e.region} {e.replacement})")
                fitted = T.fit(g, region, e.spec(), self.fit_context("search"))
                self.save_fit(edits[:k], e, fitted)
            T.apply(g, region, fitted)
        g.save(cur_p)
        cur_meta.write_text(json.dumps({"key": key}), encoding="utf-8", newline="\n")
        return g

    def current(self) -> Graph:
        self.check_log_hashes()
        return self.build(self.log.edits)

    def error(self, graph: Graph, edits: list[Edit] | None, split: str, session=None) -> float:
        """Global error of `graph`; cached per (edit chain, split) when `edits` identifies the graph."""
        cache_p = self.cache / "errors.json"
        cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
        key = chain_key(edits) + ":" + split if edits is not None else None
        if key and key in cache:
            return cache[key]
        errs = metrics.per_sample_errors(graph, self.calib, self.splits.get(split), self.output_names(),
                                         self.reference(split), session=session)
        e = metrics.global_error(errs)
        if key:
            cache[key] = e
            cache_p.write_text(json.dumps(cache, indent=1), encoding="utf-8", newline="\n")
        return e


def _device_label() -> str:
    provs = runtime.providers()
    first = provs[0] if isinstance(provs[0], str) else provs[0][0]
    return "GPU (CUDA)" if first == "CUDAExecutionProvider" else "CPU"


def _key(name: str) -> str:
    return "o_" + hashlib.sha1(name.encode()).hexdigest()[:12]
