# Copyright (c) 2026 Eric Cooper.
"""The tag model's heads, run live in the monitor (#206), so the visit log uses them.

SpeciesNet's species classifier already turns every animal box into 1,280 features on the way to its
last layer. `feature_hook` reads them there (the same hook the tag model trains from), so running the
heads costs no extra model pass: each is one small linear layer.

Per box, `LiveHeads.score` gives the real head's chance it's an animal and the group head's best group.
The detector (detect.py) then:
- names a box by the group head when it's at least `group_p` sure, the real head thinks it's an animal,
  and the group differs from what SpeciesNet's answer is keyed by. SpeciesNet's own answer is kept on
  the box (`Detection.original`). When they agree, SpeciesNet's more specific name stays.
- otherwise keeps SpeciesNet's answer.

At a visit's close, `judge` hides it ("tagmodel_false", like the gate's reasons) when the real head,
averaged over its boxes and weighted by the detector's confidence, is at least `false_p` sure there
was no animal. That covers every scored box; a visit with an unscored box (a person, or one past
max_boxes) is never hidden by it.

The model in use is the one the nightly retrain keeps (data/tagmodel/current). It's re-checked every
RELOAD_SECONDS, so a new one is picked up without a restart. If no model loads, the heads stay out of the
way: SpeciesNet's answers stand and one warning is logged per distinct problem.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("camera_mcp.liveheads")

RELOAD_SECONDS = 60.0  # how often to check whether the nightly retrain switched models
FALSE_REASON = "tagmodel_false"  # visits.suppressed when the real head hid a visit


@dataclass(frozen=True)
class Head:
    """The heads' answer for one box."""
    real: float  # the real head's probability that there's an animal in it
    group: str  # the group head's best group
    p: float  # its probability
    model: str  # the tag-model run that answered (data/tagmodel/<stamp>)


def feature_hook(clf, sink: list) -> None:
    """Hook SpeciesNet's classifier so every forward pass appends its last layer's input (the pooled
    1,280 features, one row per crop) to `sink`. The model is a graph converted from ONNX; its final
    layer is the dense MatMul. Raises StopIteration if there's no such layer (another SpeciesNet)."""
    dense = next(m for n, m in clf.model.named_children() if n.endswith("dense/MatMul"))
    dense.register_forward_pre_hook(lambda _m, args: sink.append(args[0].detach().cpu().numpy()))


def _softmax(z: np.ndarray) -> np.ndarray:
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def group_label(group: str, p: float):
    """The label a box gets when the group head names it: the group as its name and the group's
    taxonomy (so it's keyed and counted as that group). None for a group the taxonomy doesn't know."""
    from camera_mcp.taxa import GROUPS, PERSON, Label, group_of

    if group == "person":
        return Label("person", PERSON.taxonomy, p)
    prefixes = dict(GROUPS).get(group)
    if not prefixes:
        return None
    ranks = prefixes[0].split(";")
    taxonomy = ";".join(ranks + [""] * (5 - len(ranks)))
    return Label(group, taxonomy, p) if group_of(taxonomy) == group else None


def relabel(label, key: str, head: Head | None, group_p: float):
    """(label, key, original) for a box after the heads: the group head's group when it's at least
    `group_p` sure, the real head thinks there's an animal, and SpeciesNet's answer is keyed otherwise
    (original: SpeciesNet's label); else SpeciesNet's own (original None)."""
    from camera_mcp.taxa import UNIONS

    if head is None or head.p < group_p or head.real < 0.5 or head.group == key or key in UNIONS.get(head.group, ()):
        return label, key, None  # (SpeciesNet's finer answer stands: a finch the heads only call songbirds)
    named = group_label(head.group, head.p)
    if named is None:
        return label, key, None
    return named, head.group, label


class LiveHeads:
    """The model in use, loaded and kept current, and its answers for a batch of features."""

    def __init__(self, data_dir: Path, *, group_p: float = 0.9, false_p: float = 0.9, clock=time.monotonic):
        self.data_dir = Path(data_dir)
        self.group_p, self.false_p = group_p, false_p
        self.clock = clock
        self.name: str | None = None  # the run in use; None: none loaded
        self._m: dict | None = None
        self._checked = float("-inf")
        self._warned: set[str] = set()

    def _warn(self, problem: str) -> None:
        if problem not in self._warned:
            self._warned.add(problem)
            log.warning("tag model heads: %s; SpeciesNet's answers stand", problem)

    def current(self) -> dict | None:
        """The model in use, re-checked every RELOAD_SECONDS; None if there's none that loads."""
        now = self.clock()
        if now - self._checked < RELOAD_SECONDS:
            return self._m
        self._checked = now
        try:
            from camera_mcp.tagmodel import latest_model

            run = latest_model(self.data_dir)
            if run.name == self.name:
                return self._m
            import torch

            m = torch.load(run / "model.pt", weights_only=False)
            m = {"mean": np.asarray(m["mean"], np.float32), "std": np.asarray(m["std"], np.float32),
                 "real": tuple(np.asarray(a, np.float32) for a in m["real"]),
                 "group": tuple(np.asarray(a, np.float32) for a in m["group"]), "groups": list(m["groups"])}
        except Exception as e:  # noqa: BLE001 - any failure leaves SpeciesNet in charge
            self._warn(f"no model loaded ({e})")
            return self._m  # keep the one already loaded, if any
        log.info("tag model heads: using %s (%s)", run.name, ", ".join(m["groups"]))
        self.name, self._m = run.name, m
        return m

    def score(self, feats: np.ndarray) -> list[Head] | None:
        """Each feature row's answer, or None when there's no model or the features don't fit it."""
        m = self.current()
        if m is None:
            return None
        if feats.ndim != 2 or feats.shape[1] != m["mean"].shape[0]:
            self._warn(f"features of shape {feats.shape} don't fit the model ({m['mean'].shape[0]} wide)")
            return None
        x = (feats.astype(np.float32) - m["mean"]) / m["std"]
        real = _softmax(x @ m["real"][0].T + m["real"][1])[:, 1]
        gp = _softmax(x @ m["group"][0].T + m["group"][1])
        best = gp.argmax(axis=1)
        return [Head(round(float(r), 3), m["groups"][int(k)], round(float(gp[i, k]), 3), self.name)
                for i, (r, k) in enumerate(zip(real, best))]

    def judge(self, log_: list) -> str | None:
        """FALSE_REASON if the real head is at least false_p sure the visit had no animal (see the module
        docstring), else None. `log_`: the visit's [(t, [Detection])]."""
        dets = [d for _, ds in log_ for d in ds]
        if not dets or any(getattr(d, "heads", None) is None for d in dets):
            return None
        w = np.array([max(d.box.conf, 1e-3) for d in dets])
        real = float((np.array([d.heads.real for d in dets]) * w).sum() / w.sum())
        return FALSE_REASON if 1.0 - real >= self.false_p else None


def summary(log_: list) -> dict | None:
    """What the heads did on a visit, recorded with it (visits.tagmodel): the run, how many boxes they
    scored and renamed, their mean real probability, and SpeciesNet's own answer (the winning label of
    the votes SpeciesNet alone would have cast). None if the heads scored none of its boxes."""
    from collections import defaultdict

    from camera_mcp.taxa import Label, visit_key

    dets = [d for _, ds in log_ for d in ds]
    scored = [d for d in dets if getattr(d, "heads", None) is not None]
    if not scored:
        return None
    votes: dict = defaultdict(float)
    for d in dets:
        own = getattr(d, "original", None) or d.label
        votes[(own.name, own.taxonomy)] += max(own.score, 0.01) * d.box.conf
    named = {k: v for k, v in votes.items() if k[0] != "animal"} or votes
    (name, taxonomy), _ = max(named.items(), key=lambda kv: kv[1])
    w = np.array([max(d.box.conf, 1e-3) for d in scored])
    return {"model": scored[-1].heads.model, "boxes": len(scored),
            "renamed": sum(getattr(d, "original", None) is not None for d in dets),
            "real": round(float((np.array([d.heads.real for d in scored]) * w).sum() / w.sum()), 3),
            "speciesnet": {"label": name, "taxonomy": taxonomy, "grp": visit_key(Label(name, taxonomy))}}
