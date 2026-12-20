# Copyright (c) 2026 Eric Cooper.
"""Songbird subgroups and woodpeckers (#210)."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from camera_mcp.history.base import _named_as
from camera_mcp.liveheads import Head, relabel
from camera_mcp.taxa import (BIRD_GROUPS, SONGBIRD_SUBGROUPS, UNIONS, Label, bird_group_from_scores, expand_taxon,
                             group_of, judge_name, parent_group, visit_key)

P = "aves;passeriformes;"


@pytest.mark.parametrize("taxonomy, group", [
    (P + "fringillidae;haemorhous;mexicanus", "finches"),  # house finch
    (P + "fringillidae;spinus;pinus", "finches"),  # pine siskin
    (P + "fringillidae;spinus;psaltria", "finches"),  # lesser goldfinch
    (P + "passerellidae;pipilo;maculatus", "towhees"),  # spotted towhee
    (P + "passerellidae;melozone;crissalis", "towhees"),  # California towhee
    (P + "passerellidae;junco;hyemalis", "juncos"),  # same family as the sparrows: matched first
    (P + "passerellidae;zonotrichia;atricapilla", "sparrows"),  # golden-crowned
    (P + "passerellidae;zonotrichia;leucophrys", "sparrows"),  # white-crowned
    (P + "paridae;poecile;rufescens", "chickadees"),
    (P + "paridae;baeolophus;inornatus", "titmice"),  # same family as the chickadees: split by genus
    (P + "parulidae;setophaga;coronata", "warblers"),
    (P + "troglodytidae;thryomanes;bewickii", "wrens"),
    (P + "sittidae;sitta;canadensis", "nuthatches"),
    (P + "turdidae;catharus;guttatus", "thrushes"),  # hermit thrush
    (P + "turdidae;turdus;migratorius", "thrushes"),  # robin
    (P + "tyrannidae;sayornis;nigricans", "songbirds"),  # black phoebe: any other songbird
    (P + "cardinalidae;pheucticus;melanocephalus", "songbirds"),  # black-headed grosbeak
    (P + "corvidae;aphelocoma;californica", "jays"),  # jays and crows keep their own groups
    (P + "corvidae;corvus;brachyrhynchos", "crows"),
    ("aves;piciformes;picidae;dryobates;nuttallii", "woodpeckers"),  # not a songbird
])
def test_each_bird_lands_in_its_group(taxonomy, group):
    assert group_of(taxonomy) == group
    assert visit_key(Label("x", taxonomy)) == group


def test_songbirds_means_every_songbird_and_woodpeckers_stand_apart():
    assert set(UNIONS["songbirds"]) == {*SONGBIRD_SUBGROUPS, "songbirds"}
    assert "woodpeckers" in BIRD_GROUPS and "woodpeckers" not in UNIONS["songbirds"]
    prefixes = expand_taxon("songbirds")
    assert "aves;passeriformes" in prefixes and "aves;passeriformes;fringillidae" in prefixes
    assert len(prefixes) == len(set(prefixes))
    assert [parent_group(g) for g in ("finches", "songbirds", "woodpeckers", "raccoon")] == ["songbirds", None, None, None]


def test_a_query_for_songbirds_counts_the_subgroups_and_old_visits(tmp_path):
    from camera_mcp.history.base import LogReader
    sql, params = LogReader._taxon("songbirds")
    assert sql.startswith("grp IN") and set(params) == set(UNIONS["songbirds"])
    assert LogReader._taxon("finches") == ("grp = ?", ["finches"])
    assert LogReader._taxon("woodpeckers") == ("grp = ?", ["woodpeckers"])


def test_a_plain_bird_is_sorted_into_a_subgroup_or_at_least_songbirds():
    assert bird_group_from_scores([(P + "fringillidae;haemorhous;mexicanus", 0.25),
                                   (P + "fringillidae;spinus;pinus", 0.2)]) == "finches"
    split = [(P + "fringillidae;haemorhous;mexicanus", 0.2), (P + "passerellidae;zonotrichia;leucophrys", 0.15)]
    assert bird_group_from_scores(split) == "songbirds"  # no one subgroup, but surely a songbird
    assert bird_group_from_scores([(P + "fringillidae;haemorhous;mexicanus", 0.1)]) is None


def _db(rows):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE visits (label TEXT, grp TEXT, taxonomy TEXT)")
    db.executemany("INSERT INTO visits VALUES (?, ?, ?)", rows)
    return db


def test_names_resolve_to_subgroups_including_ones_logged_before_they_existed():
    db = _db([("house finch", "songbirds", P + "fringillidae;haemorhous;mexicanus")])  # logged before #210
    assert _named_as(db, "house finch") == ("finches", P + "fringillidae;haemorhous;mexicanus")
    for name, group in (("finch", "finches"), ("finches", "finches"), ("titmouse", "titmice"), ("junco", "juncos"),
                        ("towhee", "towhees"), ("nuthatch", "nuthatches"), ("thrush", "thrushes"),
                        ("woodpecker", "woodpeckers"), ("warbler", "warblers"), ("songbird", "songbirds")):
        assert _named_as(db, name)[0] == group
    assert _named_as(db, "Townsend's warbler") == ("Townsend's warbler", "")  # SpeciesNet doesn't know it


def test_naming_a_songbird_more_finely_is_more_precise_not_wrong():
    assert judge_name("songbirds", P + ";;;", "house finch", "finches", P + "fringillidae;haemorhous;mexicanus") == \
        ("real", "house finch")
    assert judge_name("songbirds", P + ";;;", "finches", "finches", P + "fringillidae") == ("real", "finches")
    jay = P + "corvidae;aphelocoma;californica"
    assert judge_name("songbirds", P + ";;;", "california scrub-jay", "jays", jay)[0] == "wrong_species"  # still
    assert judge_name("finches", P + "fringillidae;;;", "white-crowned sparrow", "sparrows",
                      P + "passerellidae;zonotrichia;leucophrys")[0] == "wrong_species"


def test_live_heads_dont_coarsen_speciesnets_subgroup():
    finch = Label("house finch", P + "fringillidae;haemorhous;mexicanus", 0.8)
    assert relabel(finch, "finches", Head(0.98, "songbirds", 0.97, "m"), 0.9) == (finch, "finches", None)
    named, key, original = relabel(Label("bird", "aves;;;;"), "songbirds", Head(0.98, "finches", 0.95, "m"), 0.9)
    assert (named.name, key, original.name) == ("finches", "finches", "bird")  # finer: renamed


def test_too_few_subgroup_tags_roll_up_to_songbirds_for_training():
    from camera_mcp.tagmodel import MIN_CLASS, Example, coarse, roll_up

    def ex(group, day):
        return Example("k", 1, "yard", day, (0, 0, 1, 1), 0.9, True, group, "songbirds", "box")
    exs = ([ex("finches", "2026-12-01") for _ in range(MIN_CLASS)]
           + [ex("wrens", "2026-12-01") for _ in range(3)] + [ex("wrens", "2026-12-20")]
           + [ex("woodpeckers", "2026-12-01")] + [ex("cat", "2026-12-01")])
    test = np.array([e.day >= "2026-12-20" for e in exs])
    rolled = roll_up(exs, test)
    assert rolled == {("wrens", "songbirds"): 4}  # the test-day wren too
    assert [e.group for e in exs].count("finches") == MIN_CLASS  # enough: kept
    assert {e.group for e in exs} == {"finches", "songbirds", "woodpeckers", "cat"}  # no parent: left alone
    assert [coarse(g) for g in ("finches", "songbirds", "cat", None)] == ["songbirds", "songbirds", "cat", None]


def test_the_menu_offers_songbirds_once(tmp_path):
    from camera_mcp.config import Camera
    from camera_mcp.history import History
    from camera_mcp.store import Store
    from camera_mcp.visits import Box, Detection, Visit

    store = Store(tmp_path / "monitor.db")
    for key, tax in (("songbirds", P + ";;;"), ("finches", P + "fringillidae;;;"), ("finches", P + "fringillidae;;;")):
        v = Visit("yard", key, start=0.0, last_seen=1.0)
        v.log = [(0.0, [Detection(Box(0.1, 0.1, 0.1, 0.1, 0.8), Label(key, tax, 0.9), key)])]
        v.votes[(key, tax)] = 1.0
        store.add_visit(v, model="m", thumbnail=None, clip=None)
    menu = History(tmp_path / "monitor.db", {"yard": Camera("yard", "x")}).observed_taxa()
    assert menu.count("songbirds") == 1 and menu[0] == "songbirds" and "finches" in menu
