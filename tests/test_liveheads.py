# Copyright (c) 2026 Eric Cooper.
"""The tag model's heads, run live in the monitor (#206)."""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
import types
from collections import namedtuple

import numpy as np
import pytest

from camera_mcp.config import ConfigError, Site, load_site
from camera_mcp.liveheads import FALSE_REASON, Head, LiveHeads, group_label, relabel, summary
from camera_mcp.store import Store
from camera_mcp.taxa import Label
from camera_mcp.visits import Box, Detection, Visit

torch = pytest.importorskip("torch")

WIDTH = 4  # feature width of the stand-in model (SpeciesNet's is 1,280)
GROUPS = ["raccoon", "songbirds", "squirrel"]


def save_model(run_dir, groups=GROUPS, width=WIDTH):
    """A model.pt the way tagmodel.run writes one: feature k says group k, the last feature says real."""
    run_dir.mkdir(parents=True)
    gw = np.zeros((len(groups), width), np.float32)
    for k in range(len(groups)):
        gw[k, k] = 10.0
    rw = np.zeros((2, width), np.float32)
    rw[1, -1], rw[0, -1] = 10.0, -10.0
    torch.save({"mean": np.zeros(width, np.float32), "std": np.ones(width, np.float32),
                "real": (rw, np.zeros(2, np.float32)), "group": (gw, np.zeros(len(groups), np.float32)),
                "groups": list(groups)}, run_dir / "model.pt")


def feats(group: int, real: bool, width=WIDTH) -> np.ndarray:
    f = np.zeros(width, np.float32)
    f[group] = 1.0
    f[-1] = 1.0 if real else -1.0
    return f


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def heads_in(tmp_path, **kw):
    save_model(tmp_path / "tagmodel" / "20261216-0330")
    (tmp_path / "tagmodel" / "current").write_text("20261216-0330\n")
    return LiveHeads(tmp_path, clock=Clock(), **kw)


# config

def test_tagmodel_live_is_off_by_default_and_takes_true_or_thresholds(tmp_path):
    cfg = tmp_path / "cameras.yaml"
    cfg.write_text("cameras: {}\n")
    assert load_site(cfg).tagmodel_live is False
    cfg.write_text("site: {tagmodel_live: true}\n")
    site = load_site(cfg)
    assert (site.tagmodel_live, site.tagmodel_group_p, site.tagmodel_false_p) == (True, 0.9, 0.9)
    cfg.write_text("site: {tagmodel_live: {group_p: 0.8, false_p: 0.95}}\n")
    site = load_site(cfg)
    assert (site.tagmodel_live, site.tagmodel_group_p, site.tagmodel_false_p) == (True, 0.8, 0.95)
    for bad in ("{group_p: 0.3}", "{group_p: yes}", "{oops: 0.9}", "sometimes"):
        cfg.write_text(f"site: {{tagmodel_live: {bad}}}\n")
        with pytest.raises(ConfigError, match="tagmodel_live"):
            load_site(cfg)


# the heads

def test_heads_score_each_box_with_the_model_in_use(tmp_path):
    heads = heads_in(tmp_path)
    got = heads.score(np.stack([feats(1, True), feats(0, False)]))
    assert [(h.group, h.p > 0.99, h.real > 0.99, h.model) for h in got] == [
        ("songbirds", True, True, "20261216-0330"), ("raccoon", True, False, "20261216-0330")]


def test_heads_pick_up_a_new_model_without_a_restart(tmp_path):
    heads = heads_in(tmp_path)
    assert heads.score(feats(0, True)[None])[0].group == "raccoon"
    save_model(tmp_path / "tagmodel" / "20261217-0330", groups=["cat", "dog", "rat"])
    (tmp_path / "tagmodel" / "current").write_text("20261217-0330\n")
    assert heads.score(feats(0, True)[None])[0].group == "raccoon"  # not re-checked yet
    heads.clock.t += 61
    h = heads.score(feats(0, True)[None])[0]
    assert (h.group, h.model) == ("cat", "20261217-0330")


def test_heads_without_a_model_stay_out_of_the_way_and_warn_once(tmp_path, caplog):
    heads = LiveHeads(tmp_path, clock=Clock())
    with caplog.at_level(logging.WARNING, "camera_mcp.liveheads"):
        assert heads.score(feats(0, True)[None]) is None
        heads.clock.t += 61
        assert heads.score(feats(0, True)[None]) is None
    assert len([r for r in caplog.records if "no model loaded" in r.message]) == 1


def test_heads_keep_the_loaded_model_if_a_new_one_wont_load(tmp_path):
    heads = heads_in(tmp_path)
    assert heads.score(feats(2, True)[None])[0].group == "squirrel"
    (tmp_path / "tagmodel" / "broken").mkdir()
    (tmp_path / "tagmodel" / "broken" / "model.pt").write_text("not a model")
    (tmp_path / "tagmodel" / "current").write_text("broken\n")
    heads.clock.t += 61
    assert heads.score(feats(2, True)[None])[0].group == "squirrel"


def test_heads_refuse_features_of_the_wrong_width(tmp_path):
    assert heads_in(tmp_path).score(np.zeros((1, WIDTH + 1), np.float32)) is None


# naming a box

SQUIRREL = Label("eastern gray squirrel", "mammalia;rodentia;sciuridae;sciurus;carolinensis", 0.8)
BIRD = Label("bird", "aves;;;;", 0.6)


def test_a_sure_head_renames_the_box_and_keeps_speciesnets_answer():
    label, key, original = relabel(BIRD, "bird", Head(0.97, "songbirds", 0.95, "m"), 0.9)
    assert (label.name, key, original) == ("songbirds", "songbirds", BIRD)
    assert label.taxonomy == "aves;passeriformes;;;" and label.score == 0.95


@pytest.mark.parametrize("head", [
    Head(0.97, "squirrel", 0.99, "m"),  # agrees: SpeciesNet's more specific name stays
    Head(0.97, "songbirds", 0.85, "m"),  # not sure enough
    Head(0.30, "songbirds", 0.99, "m"),  # the real head thinks there's no animal: not its call to rename
    Head(0.97, "lizards", 0.99, "m"),  # a group the taxonomy doesn't know
    None,  # not scored
])
def test_otherwise_speciesnets_answer_stands(head):
    assert relabel(SQUIRREL, "squirrel", head, 0.9) == (SQUIRREL, "squirrel", None)


def test_group_labels_are_keyed_as_their_group():
    from camera_mcp.taxa import visit_key
    for group in ("crows", "jays", "songbirds", "doves/pigeons", "dog", "cat", "rat", "raccoon", "person"):
        assert visit_key(group_label(group, 0.9)) == group


# the detector

def fake_speciesnet(monkeypatch, feature_rows):
    """Stand-in SpeciesNet parts (CI doesn't install it). Its classifier's model has the dense layer
    the feature hook looks for, and each batch "computes" `feature_rows` through it."""
    utils = types.ModuleType("speciesnet.utils")
    utils.BBox = namedtuple("BBox", "xmin ymin width height")
    pil, image = types.ModuleType("PIL"), types.ModuleType("PIL.Image")
    image.fromarray = lambda a: types.SimpleNamespace(size=(a.shape[1], a.shape[0]))
    pil.Image = image
    for name, mod in (("PIL", pil), ("PIL.Image", image), ("speciesnet", types.ModuleType("speciesnet")),
                      ("speciesnet.utils", utils)):
        monkeypatch.setitem(sys.modules, name, mod)

    class Dense:
        def __init__(self):
            self.hooks = []

        def register_forward_pre_hook(self, fn):
            self.hooks.append(fn)

    dense = Dense()

    class Mega:
        def preprocess(self, image):
            return image

        def predict(self, key, image):
            return {"detections": [{"label": "animal", "conf": 0.8, "bbox": [0.1, 0.1, 0.1, 0.1]},
                                   {"label": "animal", "conf": 0.7, "bbox": [0.6, 0.6, 0.1, 0.1]}]}

    class Classifier:
        model = types.SimpleNamespace(named_children=lambda: [("conv", object()), ("x/dense/MatMul", dense)])

        def preprocess(self, image, bboxes):
            return bboxes[0]

        def batch_predict(self, keys, crops):
            for fn in dense.hooks:
                fn(dense, (torch.from_numpy(np.stack(feature_rows[:len(crops)])),))
            return [{"classifications": {"classes": [], "scores": []}} for _ in keys]

    class Ensemble:
        def combine(self, *a):
            return [{"prediction": "1;aves;;;;;bird", "prediction_score": 0.6}]

    return Mega(), Classifier(), Ensemble()


def test_the_detector_names_boxes_by_the_heads_and_keeps_speciesnets_answer(tmp_path, monkeypatch):
    from camera_mcp.detect import SpeciesNetDetector
    det = SpeciesNetDetector(Site(), heads=heads_in(tmp_path))
    det._parts = fake_speciesnet(monkeypatch, [feats(1, True), feats(0, False)])
    first, second = sorted(det.analyze(np.zeros((90, 160, 3), np.uint8)), key=lambda d: d.box.x)
    assert (first.key, first.label.name, first.original.name, first.heads.group) == ("songbirds", "songbirds", "bird", "songbirds")
    assert (second.key, second.original, second.heads.real < 0.5) == ("bird", None, True)  # no animal: not renamed


def test_the_detector_without_heads_is_unchanged(tmp_path, monkeypatch):
    from camera_mcp.detect import SpeciesNetDetector
    det = SpeciesNetDetector(Site())
    det._parts = fake_speciesnet(monkeypatch, [feats(1, True), feats(0, False)])
    assert {(d.key, d.heads, d.original) for d in det.analyze(np.zeros((90, 160, 3), np.uint8))} == {("bird", None, None)}


def test_the_detector_turns_heads_off_if_it_cant_read_the_features(tmp_path, monkeypatch, caplog):
    from camera_mcp.detect import SpeciesNetDetector
    det = SpeciesNetDetector(Site(), heads=heads_in(tmp_path))
    mega, clf, ens = fake_speciesnet(monkeypatch, [feats(1, True), feats(0, False)])
    type(clf).model = types.SimpleNamespace(named_children=lambda: [("conv", object())])  # no dense layer
    det._parts = (mega, clf, ens)
    with caplog.at_level(logging.WARNING, "camera_mcp.detect"):
        found = det.analyze(np.zeros((90, 160, 3), np.uint8))
    assert {d.key for d in found} == {"bird"} and det.heads is None
    assert any("heads off" in r.message for r in caplog.records)


# hiding a visit, and what's recorded

def det(conf, real, group="songbirds", p=0.95, label=BIRD, original=None):
    return Detection(Box(0.1, 0.1, 0.1, 0.1, conf), label, group, heads=Head(real, group, p, "20261216-0330"),
                     original=original)


def test_a_visit_the_real_head_is_sure_had_no_animal_is_hidden(tmp_path):
    heads = LiveHeads(tmp_path, false_p=0.9)
    assert heads.judge([(0.0, [det(0.5, 0.02)]), (1.0, [det(0.4, 0.05)])]) == FALSE_REASON
    assert heads.judge([(0.0, [det(0.5, 0.02)]), (1.0, [det(0.9, 0.9)])]) is None  # a sure animal in it
    unscored = Detection(Box(0.5, 0.5, 0.1, 0.1, 0.9), Label("person"), "person")
    assert heads.judge([(0.0, [det(0.5, 0.02), unscored])]) is None  # never on a box it didn't score
    assert heads.judge([]) is None


def test_the_visit_records_what_the_heads_did_and_speciesnets_own_answer(tmp_path):
    songbird = group_label("songbirds", 0.95)
    v = Visit("yard", "songbirds", start=0.0, last_seen=1.0)
    v.log = [(0.0, [det(0.8, 0.97, label=songbird, original=BIRD)]), (1.0, [det(0.6, 0.9, label=songbird)])]
    v.votes[("songbirds", songbird.taxonomy)] = 1.0
    got = summary(v.log)
    assert got == {"model": "20261216-0330", "boxes": 2, "renamed": 1, "real": 0.94,
                   "speciesnet": {"label": "songbirds", "taxonomy": songbird.taxonomy, "grp": "songbirds"}}

    store = Store(tmp_path / "monitor.db")
    vid = store.add_visit(v, model="speciesnet", thumbnail=None, clip=None)
    db = sqlite3.connect(tmp_path / "monitor.db")
    assert json.loads(db.execute("SELECT tagmodel FROM visits WHERE id = ?", (vid,)).fetchone()[0]) == got
    boxes = [json.loads(r[0]) for r in db.execute("SELECT boxes FROM visit_frames WHERE visit_id = ? ORDER BY ts", (vid,))]
    assert boxes[0][0]["tm"] == [0.97, "songbirds", 0.95] and boxes[0][0]["sn"] == ["bird", "aves;;;;"]
    assert "sn" not in boxes[1][0]


def test_speciesnets_answer_is_the_winner_of_its_own_votes():
    songbird = group_label("songbirds", 0.95)
    log_ = [(0.0, [det(0.9, 0.97, label=songbird, original=SQUIRREL)]), (1.0, [det(0.3, 0.97, label=songbird, original=BIRD)])]
    assert summary(log_)["speciesnet"] == {"label": SQUIRREL.name, "taxonomy": SQUIRREL.taxonomy, "grp": "squirrel"}


def test_visits_without_heads_record_nothing_and_old_databases_get_the_column(tmp_path):
    path = tmp_path / "monitor.db"
    sqlite3.connect(path).executescript("CREATE TABLE visits (id INTEGER PRIMARY KEY, camera TEXT NOT NULL,"
                                        " started_at TEXT NOT NULL, ended_at TEXT NOT NULL, label TEXT NOT NULL,"
                                        " taxonomy TEXT NOT NULL, grp TEXT NOT NULL, score REAL NOT NULL,"
                                        " frames INTEGER NOT NULL, max_count INTEGER NOT NULL, thumbnail TEXT,"
                                        " clip TEXT, model TEXT NOT NULL);")
    store = Store(path)
    v = Visit("yard", "squirrel", start=0.0, last_seen=1.0)
    v.log = [(0.0, [Detection(Box(0.1, 0.1, 0.1, 0.1, 0.8), SQUIRREL, "squirrel")])]
    vid = store.add_visit(v, model="speciesnet", thumbnail=None, clip=None)
    db = sqlite3.connect(path)
    assert db.execute("SELECT tagmodel FROM visits WHERE id = ?", (vid,)).fetchone()[0] is None
    assert json.loads(db.execute("SELECT boxes FROM visit_frames").fetchone()[0]) == [{"conf": 0.8, "bbox": [0.1, 0.1, 0.1, 0.1]}]
    assert summary(v.log) is None


def test_the_monitor_hides_a_visit_the_heads_say_had_no_animal(tmp_path):
    import threading
    from types import SimpleNamespace

    from camera_mcp.config import Camera
    from camera_mcp.monitor import CameraWorker

    w = CameraWorker(Camera("yard", "x"), tmp_path, SimpleNamespace(), threading.Event())
    w.analyzer = SimpleNamespace(detector=SimpleNamespace(heads=LiveHeads(tmp_path, false_p=0.9)))
    leaves = Visit("yard", "songbirds", start=0.0, last_seen=1.0)
    leaves.log = [(0.0, [det(0.6, 0.03)])]
    bird = Visit("yard", "songbirds", start=0.0, last_seen=1.0)
    bird.log = [(0.0, [det(0.6, 0.97)])]
    for v in (leaves, bird):
        v.votes[("songbirds", "aves;passeriformes;;;")] = 1.0
        w._visit_closed(v)
    assert (leaves.suppressed, bird.suppressed) == (FALSE_REASON, None)
    w.analyzer = SimpleNamespace(detector=SimpleNamespace())  # heads off: nothing hidden by them
    leaves.suppressed = None
    w._visit_closed(leaves)
    assert leaves.suppressed is None
