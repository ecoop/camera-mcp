# Copyright (c) 2026 Eric Cooper.
"""The tag model (camera_mcp.tagmodel): examples come from the tagged visits' stills with the tags
box_tags gives them, features are cached by box and crop position, the test set is the most recent days, and the
heads learn the owner's tags. SpeciesNet is a stand-in that reads a crop's mean colour."""

from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pytest

from camera_mcp.config import Camera, Site
from camera_mcp.history import History, HistoryError
from camera_mcp.store import Store
from camera_mcp.visits import Visit

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")
from camera_mcp import tagmodel  # noqa: E402

DAY = 86400
COLOURS = {"cat": (200, 40, 40), "songbirds": (40, 40, 200), "leaves": (40, 200, 40)}


def colour_featurizer(calls):
    """A stand-in for SpeciesNet: each crop's mean colour (plus a constant), counting the boxes it sees."""
    def featurize(image, boxes):
        a = np.asarray(image, dtype=np.float32) / 255
        out = []
        for x, y, w, h in boxes:
            crop = a[int(y * a.shape[0]):int((y + h) * a.shape[0]), int(x * a.shape[1]):int((x + w) * a.shape[1])]
            out.append([*crop.reshape(-1, 3).mean(axis=0), 1.0])
        calls.append(len(boxes))
        return np.array(out, dtype=np.float32)
    return lambda: featurize


def add_visit(store, db, data, kind, logged, name, t) -> int:
    """One visit with a still: a grey frame with a `kind`-coloured square, one box on it."""
    v = Visit("alley", logged, start=t, last_seen=t + 5, frames=1)
    v.votes[(name, "")] = 1.0
    n = db.execute("SELECT COUNT(*) FROM visits").fetchone()[0] + 1
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    img.paste(COLOURS[kind], (16, 16, 48, 48))
    img.save(data / "stills" / f"{n}.jpg", quality=95)
    vid = store.add_visit(v, model="m", thumbnail=None, clip=None, still=f"stills/{n}.jpg")
    db.execute("INSERT INTO visit_frames VALUES (?, ?, ?, '', 0.9, ?)",
               (vid, f"2026-01-01T00:00:{n % 60:02d}", name,
                json.dumps([{"conf": 0.4 + 0.01 * (n % 40), "bbox": [0.25, 0.25, 0.5, 0.5]}])))
    db.commit()
    return vid


@pytest.fixture
def log(tmp_path):
    """Two weeks of tagged visits on one camera: cats (one a day logged as "bird" and tagged wrong
    species: domestic cat), songbirds, and leaves the owner tagged false."""
    store = Store(tmp_path / "monitor.db")
    db = sqlite3.connect(tmp_path / "monitor.db")
    (tmp_path / "stills").mkdir()
    now = time.time() - 3600
    for day in range(14):
        for kind, logged, name, verdict, species in (
                ("cat", "cat", "domestic cat", "real", None), ("cat", "cat", "domestic cat", "real", None),
                ("cat", "bird", "bird", "wrong_species", "domestic cat"),
                ("songbirds", "songbirds", "house finch", "real", None),
                ("songbirds", "songbirds", "house finch", "real", None),
                ("leaves", "animal", "animal", "false", None), ("leaves", "animal", "animal", "false", None)):
            vid = add_visit(store, db, tmp_path, kind, logged, name, now - (13 - day) * DAY)
            store.set_visit_label(vid, verdict, species=species, via="queue" if verdict == "wrong_species" else None)
    db.close()
    store.close()
    return History(tmp_path / "monitor.db", {"alley": Camera("alley", "a.mp4")}, Site(timezone="UTC")), tmp_path


def test_examples_carry_the_owners_tags(log):
    history, data = log
    exs, stills, skipped = tagmodel.examples(history, data)
    assert len(exs) == 14 * 7 and len(stills) == 14 * 7 and not skipped
    by = {(e.logged, e.real, e.group) for e in exs}
    assert by == {("cat", True, "cat"), ("bird", True, "cat"), ("songbirds", True, "songbirds"), ("animal", False, None)}


def test_a_run_learns_the_tags_and_beats_the_log(log):
    history, data = log
    calls = []
    out = tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer(calls))
    assert sum(calls) == 14 * 7
    js = json.loads((out / "report.json").read_text())
    assert js["test_boxes"] == 4 * 7 and js["group"]["groups"] == ["cat", "songbirds"]
    assert js["real"]["false_caught"] == js["real"]["false_total"] == 8 and js["real"]["real_called_false"] == 0
    assert js["group"]["right"] == js["group"]["total"] == 20
    assert js["group"]["log_right"] == 16 and js["group"]["fixed"] == 4  # the cats logged as birds
    assert js["group"]["by_log"] == {"same": [16, 16], "vague": [4, 4], "other": [0, 0]}  # "bird" is vague
    assert js["group"]["by_via"] == {"queue": [4, 4], "not recorded": [16, 16]}  # how each was tagged
    md = (out / "report.md").read_text()
    assert "tested from" in md and "| cat |" in md
    saved = torch.load(out / "model.pt", weights_only=False)
    assert saved["groups"] == ["cat", "songbirds"] and saved["mean"].shape == (4,)


def test_features_are_cached_by_box(log):
    history, data = log
    calls = []
    tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer(calls))
    tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer(calls))
    assert sum(calls) == 14 * 7  # the second run featurized nothing


def test_a_box_placed_differently_is_featurized_again(log):
    """The cache is keyed by where a box was cropped too: when a visit's recorded analysis crop is
    corrected (backfill_roi), its box lands elsewhere on the still and is featurized again, rather than
    read back from the wrong crop. A cache from before (keyed by box alone) is not trusted."""
    history, data = log
    calls = []
    tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer(calls))
    db = sqlite3.connect(data / "monitor.db")
    db.execute("UPDATE visits SET roi = '[0.0, 0.0, 0.5, 0.5]' WHERE id = 1")
    db.commit(); db.close()
    calls.clear()
    tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer(calls))
    assert calls == [1]  # just that visit's box
    z = np.load(data / "tagmodel" / "features.npz")
    np.savez(data / "tagmodel" / "features.npz", keys=np.array([k.split("@")[0] for k in z["keys"]]), feats=z["feats"])
    calls.clear()
    tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer(calls))
    assert sum(calls) == 14 * 7  # a box-only cache is redone once


def test_too_few_days_to_hold_a_week_out(log):
    history, data = log
    with pytest.raises(HistoryError, match="more than 20 days"):
        tagmodel.run(history, data, test_days=20, make_featurizer=colour_featurizer([]))


def test_suggest_scores_untagged_visits_and_ranks_them(log):
    """After training, today's untagged visits get a suggestion: a cat the log called "bird" (vague:
    accepting names it, real), a cat the log called songbirds (contradicted: most useful, accepting
    tags it wrong species), a songbird the log got right (accepting tags it real), and leaves the log
    called an animal (the real head says no animal: suggested false)."""
    history, data = log
    tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer([]))
    store, db = Store(data / "monitor.db"), sqlite3.connect(data / "monitor.db")
    now = time.time()
    vague = add_visit(store, db, data, "cat", "bird", "bird", now - 300)
    wrong = add_visit(store, db, data, "cat", "songbirds", "house finch", now - 200)
    right = add_visit(store, db, data, "songbirds", "songbirds", "house finch", now - 100)
    leaves = add_visit(store, db, data, "leaves", "animal", "animal", now - 50)
    db.close()
    store.close()
    got = tagmodel.suggest(history, data, since="1h", make_featurizer=colour_featurizer([]))
    v = got["visits"]
    assert set(v) == {str(vague), str(wrong), str(right), str(leaves)}  # the tagged ones aren't scored
    assert v[str(leaves)]["group"] == "false" and tagmodel.accept_label(v[str(leaves)]) == ("false", "")
    assert (v[str(vague)]["group"], v[str(wrong)]["group"], v[str(right)]["group"]) == ("cat", "cat", "songbirds")
    assert v[str(wrong)]["useful"] > 1 > v[str(vague)]["useful"]  # contradicting the log ranks first
    assert tagmodel.accept_label(v[str(vague)]) == ("real", "cat")
    assert tagmodel.accept_label(v[str(wrong)]) == ("wrong_species", "cat")
    assert tagmodel.accept_label(v[str(right)]) == ("real", "")
    assert tagmodel.read_suggestions(data)["model"] == got["model"]


def test_suggest_needs_a_trained_model(log):
    history, data = log
    with pytest.raises(HistoryError, match="no trained model"):
        tagmodel.suggest(history, data, make_featurizer=colour_featurizer([]))


def test_correcting_a_logged_name_says_more_precise_or_wrong_species():
    """taxa.judge_name: under the log's name -> real, named; elsewhere -> wrong species; our groups
    win over the tree (songbirds -> jays is wrong), except catch-all ones (rodent -> rat)."""
    from camera_mcp.taxa import GROUPS, judge_name
    g = dict(GROUPS)
    J = lambda logged, tax, name, grp=None, ntax=None: judge_name(logged, tax, name, grp or name, g.get(name, ("",))[0] if ntax is None else ntax)  # noqa: E731
    assert J("animal", "", "cat") == ("real", "cat")
    assert J("mammal", "mammalia;;;;", "cat") == ("real", "cat")
    assert J("bird", "aves;;;;", "doves/pigeons") == ("real", "doves/pigeons")
    assert J("bird", "aves;;;;", "cat") == ("wrong_species", "cat")
    assert J("person", "mammalia;primates;hominidae;homo;sapiens", "cat") == ("wrong_species", "cat")
    assert J("songbirds", "aves;passeriformes;;;", "doves/pigeons") == ("wrong_species", "doves/pigeons")
    assert J("songbirds", "aves;passeriformes;;;", "jays") == ("wrong_species", "jays")
    assert J("songbirds", "", "house finch", "songbirds", "aves;passeriformes;fringillidae;haemorhous;mexicanus") \
        == ("real", "house finch")
    assert J("rodent", "mammalia;rodentia;;;", "rat") == ("real", "rat")
    assert J("songbirds", "", "Songbirds") == ("real", "")  # its own name: plain real
    assert J("animal", "", "something new", "something new", "") == ("real", "something new")
    assert J("person", "", "something new", "something new", "") == ("wrong_species", "something new")


def test_nightly_switches_to_a_candidate_only_if_it_is_no_worse(log, monkeypatch):
    """The first night has no model in use: the candidate is kept and named in `current`. A later
    night keeps the model in use when the candidate scores worse on the shared test week, and
    suggests with the model in use either way; each night is a line in nightly.jsonl."""
    history, data = log
    first = tagmodel.nightly(history, data, since="1h", test_days=4, make_featurizer=colour_featurizer([]))
    assert first["in_use"] is None and first["kept"] == first["candidate"]
    assert (data / "tagmodel" / "current").read_text().strip() == first["kept"]
    assert tagmodel.latest_model(data).name == first["kept"]

    real_score = tagmodel.score
    monkeypatch.setattr(tagmodel, "score", lambda d, *a: (
        {"real": 0.5, "group": 0.5, "group_boxes": 1} if d.name != first["kept"] else real_score(d, *a)))
    second = tagmodel.nightly(history, data, since="1h", test_days=4, make_featurizer=colour_featurizer([]))
    assert second["candidate"] != first["kept"]  # a new run folder, even within the same minute
    assert second["kept"] == first["kept"] and second["why"].startswith("worse at real")
    assert tagmodel.latest_model(data).name == first["kept"]  # newer, but not in use
    assert tagmodel.read_suggestions(data)["model"] == first["kept"]
    lines = (data / "tagmodel" / "nightly.jsonl").read_text().splitlines()
    assert [json.loads(x)["kept"] for x in lines] == [first["kept"], first["kept"]]


def test_nightly_trims_the_cache_to_tagged_and_recent_boxes(log):
    """Features of an untagged visit too old to be suggested are dropped; tagged boxes stay."""
    history, data = log
    tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer([]))
    store, db = Store(data / "monitor.db"), sqlite3.connect(data / "monitor.db")
    add_visit(store, db, data, "cat", "bird", "bird", time.time() - 2 * DAY)  # untagged, two days old
    db.close()
    store.close()
    tagmodel.suggest(history, data, since="3d", make_featurizer=colour_featurizer([]))
    before = len(np.load(data / "tagmodel" / "features.npz")["keys"])
    rec = tagmodel.nightly(history, data, since="1d", test_days=4, make_featurizer=colour_featurizer([]))
    assert rec["cache_boxes"] == before - 1 == len(np.load(data / "tagmodel" / "features.npz")["keys"])


def test_nightly_still_suggests_when_there_is_too_little_to_train(log):
    history, data = log
    tagmodel.run(history, data, test_days=4, make_featurizer=colour_featurizer([]))
    rec = tagmodel.nightly(history, data, since="1h", test_days=20, make_featurizer=colour_featurizer([]))
    assert rec["candidate"] is None and rec["kept"] == rec["in_use"] and "need tags" in rec["why"]
    assert tagmodel.read_suggestions(data)["model"] == rec["kept"]


def test_the_nightly_installer_renders_its_job():
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([str(root / "deploy" / "install-tagmodel.sh"), "--dry-run"], capture_output=True, text=True,
                         check=True, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "CAMERA_MCP_LABEL_PREFIX": "nu.example",
                                          "CAMERA_MCP_TAGMODEL_TIME": "04:05"}).stdout
    assert "<string>nu.example.tagmodel</string>" in out and "<string>nightly</string>" in out
    assert "<key>Hour</key><integer>4</integer><key>Minute</key><integer>5</integer>" in out
    assert "@@" not in out


def _nightly(tmp_path, recs, current="20261216-0330"):
    d = tmp_path / "tagmodel"
    d.mkdir(parents=True, exist_ok=True)
    (d / "nightly.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs) + "half a line\n")
    if current:
        (d / "current").write_text(current + "\n")
    return tmp_path


NIGHTS = [
    {"at": "2026-12-16T03:30:05-08:00", "in_use": "20261215-0330", "candidate": "20261216-0330", "test_boxes": 1545,
     "candidate_scores": {"real": 0.92, "group": 0.93}, "in_use_scores": {"real": 0.93, "group": 0.91},
     "kept": "20261216-0330", "why": "at least as good", "suggested": 1654},
    {"at": "2026-12-17T03:30:04-08:00", "in_use": "20261216-0330", "candidate": "20261217-0330", "test_boxes": 1753,
     "candidate_scores": {"real": 0.92, "group": 0.91}, "in_use_scores": {"real": 0.92, "group": 0.93},
     "kept": "20261216-0330", "why": "worse at group", "suggested": 2069},
]


def test_nightly_runs_say_what_was_kept_and_when_it_stopped():
    from datetime import datetime
    from camera_mcp.tagmodel import nightly_line, nightly_runs
    import tempfile
    from pathlib import Path
    d = _nightly(Path(tempfile.mkdtemp()), NIGHTS)
    morning = datetime.fromisoformat("2026-12-17T07:00:00-08:00")
    info = nightly_runs(d, now=morning)
    assert [r["kept"] for r in info["runs"]] == ["20261216-0330"] * 2 and info["in_use"] == "20261216-0330"
    assert info["hours_since"] == 3.5 and not info["stale"]  # the line that didn't parse is skipped
    assert nightly_line(info) == ("\U0001f9e0 Tag model: kept Dec 16 (last night's was worse at naming the animal;"
                                  " 1,753 test boxes)")
    assert nightly_runs(d, days=1, now=morning)["runs"] == [NIGHTS[1]]
    assert nightly_line({**info, "last": NIGHTS[0]}) == ("\U0001f9e0 Tag model: switched to Dec 16"
                                                         " (as good or better; 1,545 test boxes)")
    late = nightly_runs(d, now=datetime.fromisoformat("2026-12-18T09:00:00-08:00"))
    assert late["stale"] and nightly_line(late) == "⚠️ Tag model: no nightly retrain since Dec 17 03:30 (see data/tagmodel.log)"


def test_nightly_runs_before_any_retrain(tmp_path):
    from camera_mcp.tagmodel import nightly_line, nightly_runs
    info = nightly_runs(tmp_path)
    assert info == {"runs": [], "in_use": None, "last": None, "hours_since": None, "stale": False}
    assert nightly_line(info) is None  # no model at all: nothing to say
    (tmp_path / "tagmodel" / "20261212-1604").mkdir(parents=True)
    (tmp_path / "tagmodel" / "20261212-1604" / "model.pt").write_bytes(b"")
    assert "never run" in nightly_line(nightly_runs(tmp_path))  # trained by hand, but no nightly job
