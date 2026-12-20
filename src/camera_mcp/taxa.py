# Copyright (c) 2026 Eric Cooper.
"""Labels, groups and the allowlist: turning a classifier's answer into what a visit is about.

A label's taxonomy is SpeciesNet's five fields, class;order;family;genus;species, with
empty fields where the label is coarser ("aves;;;;" is just "bird"). Groups are prefixes
of that string, checked in order so that crows and jays are kept apart from the other
songbirds they technically belong to.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

# (group, taxonomy prefixes), checked in order; the first match wins.
GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("crows", ("aves;passeriformes;corvidae;corvus",)),
    ("jays", ("aves;passeriformes;corvidae",)),
    # Songbird subgroups (#210), before the songbirds catch-all. Towhees and juncos share the New World
    # sparrows' family, so they're matched by genus first; chickadees and titmice share a family too.
    ("finches", ("aves;passeriformes;fringillidae",)),
    ("towhees", ("aves;passeriformes;passerellidae;pipilo", "aves;passeriformes;passerellidae;melozone")),
    ("juncos", ("aves;passeriformes;passerellidae;junco",)),
    ("sparrows", ("aves;passeriformes;passerellidae",)),
    ("chickadees", ("aves;passeriformes;paridae;poecile",)),
    ("titmice", ("aves;passeriformes;paridae;baeolophus",)),
    ("warblers", ("aves;passeriformes;parulidae",)),
    ("wrens", ("aves;passeriformes;troglodytidae",)),
    ("nuthatches", ("aves;passeriformes;sittidae",)),
    ("thrushes", ("aves;passeriformes;turdidae",)),
    ("songbirds", ("aves;passeriformes",)),  # any other songbird, and every songbird logged before #210
    ("doves/pigeons", ("aves;columbiformes",)),
    ("hawks", ("aves;accipitriformes", "aves;falconiformes")),
    ("owls", ("aves;strigiformes",)),
    ("woodpeckers", ("aves;piciformes;picidae",)),  # not songbirds: a bird group of their own
    ("dog", ("mammalia;carnivora;canidae;canis;familiaris",)),
    ("cat", ("mammalia;carnivora;felidae;felis;catus",)),
    ("rat", ("mammalia;rodentia;muridae;rattus",)),
    ("squirrel", ("mammalia;rodentia;sciuridae",)),
    ("rodent", ("mammalia;rodentia",)),
    ("skunk", ("mammalia;carnivora;mephitidae",)),
    ("raccoon", ("mammalia;carnivora;procyonidae",)),
    ("opossum", ("mammalia;didelphimorphia",)),
    ("fox", ("mammalia;carnivora;canidae;urocyon", "mammalia;carnivora;canidae;vulpes")),
    ("coyote", ("mammalia;carnivora;canidae;canis;latrans",)),
    ("person", ("mammalia;primates;hominidae;homo",)),
)
SONGBIRD_SUBGROUPS = ("finches", "towhees", "juncos", "sparrows", "chickadees", "titmice", "warblers", "wrens",
                      "nuthatches", "thrushes")
BIRD_GROUPS = ("crows", "jays", *SONGBIRD_SUBGROUPS, "songbirds", "doves/pigeons", "hawks", "owls", "woodpeckers")
# Groups of groups, for questions ("is the dog yard clear?"). "songbirds" is both: the union asked about
# (every songbird, subgroups included) and the group of the ones not sorted finer, so a question about
# songbirds still counts them all, and visits logged before the subgroups existed.
UNIONS = {"night-critters": ("raccoon", "skunk", "opossum"), "songbirds": (*SONGBIRD_SUBGROUPS, "songbirds")}
# Singular names whose plural isn't just + "s", so "finch" names the finches group.
SINGULAR = {"finch": "finches", "titmouse": "titmice", "nuthatch": "nuthatches", "thrush": "thrushes"}


def parent_group(group: str) -> str | None:
    """The union a group sorts more finely: "songbirds" for a songbird subgroup, else None."""
    return next((u for u, members in UNIONS.items() if group in members and group != u and u in dict(GROUPS)), None)
BIRD_GROUP_MIN = 0.3  # summed top-5 score a bird group needs before an unsorted "bird" is put in it

# Groups that only hold what wasn't sorted finer: a group inside one is more precise, not another animal
# (rodent -> rat). Other groups stand apart even when the tree nests them (songbirds vs jays).
CATCH_ALL = frozenset({"rodent"})

CLASS_NAMES = {"aves": "bird", "mammalia": "mammal", "reptilia": "reptile", "amphibia": "amphibian"}


@dataclass(frozen=True)
class Label:
    name: str  # common name: "domestic cat", "bird", "person"
    taxonomy: str = ""  # "class;order;family;genus;species", "" if unknown
    score: float = 0.0

    @property
    def taxon_class(self) -> str:
        return self.taxonomy.split(";", 1)[0]


ANIMAL = Label("animal")  # found by the detector, not identified
PERSON = Label("person", "mammalia;primates;hominidae;homo;sapiens")
VEHICLE = Label("vehicle")


def parse_prediction(prediction: str, score: float) -> Label:
    """A SpeciesNet label string, "uuid;class;order;family;genus;species;common name"."""
    parts = prediction.split(";")
    if len(parts) < 7:
        return Label(prediction, "", score)
    name, taxonomy = parts[6], ";".join(parts[1:6])
    if name in ("blank", "animal", "no cv result") or not parts[1]:
        return Label("animal", "", score)  # the detector found something the classifier can't name
    if name == "human":
        return Label("person", PERSON.taxonomy, score)
    return Label(name or _rank_name(parts[1:6]), taxonomy, score)


def _rank_name(ranks: list[str]) -> str:
    """A name for a taxon SpeciesNet gives none (some of its roll-ups, such as the crocodile family),
    in its own style: "crocodylidae family", "pekania species" (a genus), or the binomial."""
    cls, order, family, genus, species = (ranks + [""] * 5)[:5]
    if species:
        return f"{genus} {species}"
    if genus:
        return f"{genus} species"
    if family:
        return f"{family} family"
    if order:
        return f"{order} order"
    return CLASS_NAMES.get(cls, cls or "animal")


def group_of(taxonomy: str) -> str | None:
    for group, prefixes in GROUPS:
        if any(taxonomy.startswith(p) for p in prefixes):
            return group
    return None


def bird_group_from_scores(top5: list[tuple[str, float]]) -> str | None:
    """Sum the classifier's top-5 (taxonomy, score) by bird group; the best group if it reaches
    BIRD_GROUP_MIN. Used when the ensemble only commits to "bird"."""
    totals: dict[str, float] = defaultdict(float)
    for taxonomy, score in top5:
        group = group_of(taxonomy)
        if group in BIRD_GROUPS:
            totals[group] += score
    if not totals:
        return None
    group, total = max(totals.items(), key=lambda kv: kv[1])
    if total >= BIRD_GROUP_MIN:
        return group
    songbirds = sum(v for g, v in totals.items() if g in UNIONS["songbirds"])  # split between subgroups
    return "songbirds" if songbirds >= BIRD_GROUP_MIN else None


def allowed(label: Label, allowlist: tuple[str, ...]) -> Label:
    """`label` if the site's allowlist permits it, else rolled up to its class ("mammal",
    "bird"). An entry is a common name ("domestic cat") or a taxonomy prefix ("aves")."""
    if not allowlist or not label.taxonomy or label.name in allowlist:
        return label
    if any(";" in e or e in CLASS_NAMES for e in allowlist if label.taxonomy.startswith(e)):
        return label
    cls = label.taxon_class
    return Label(CLASS_NAMES.get(cls, "animal"), f"{cls};;;;" if cls else "", label.score)


def visit_key(label: Label, bird_group: str | None = None) -> str:
    """What a visit is keyed by on one camera: a group if known, else the class. One songbird
    and ten songbirds are one visit; a cat arriving among them opens a second."""
    if label.name in ("animal", "vehicle"):
        return label.name
    if label.name == "person":
        return "person"
    group = group_of(label.taxonomy)
    if group is None and label.taxon_class == "aves":
        group = bird_group
    return group or CLASS_NAMES.get(label.taxon_class, "animal")


def expand_taxon(query: str) -> list[str]:
    """The taxonomy prefixes a question's taxon means: a union, a group, or a prefix itself."""
    if query in UNIONS:
        return list(dict.fromkeys(p for g in UNIONS[query] for p in (dict(GROUPS)[g] if g == query else expand_taxon(g))))
    for group, prefixes in GROUPS:
        if query == group:
            return list(prefixes)
    reverse = {v: k for k, v in CLASS_NAMES.items()}
    return [reverse.get(query, query)]


def reference_markdown() -> str:
    """The taxon reference shipped with the Claude Code plugin's Skill (plugin/skills/camera-history/
    reference.md): every group, union and class a `taxon` filter accepts, generated from the tables
    above so the two can't drift. Regenerate with
    `python -c "from camera_mcp.taxa import reference_markdown as r; print(r(), end='')" > plugin/skills/camera-history/reference.md`."""
    lines = ["# Taxon reference", "",
             "What the `taxon` (and `overlapping`) filter of `find_visits` and `activity_summary` accepts.",
             "Generated from `camera_mcp/taxa.py`; don't edit by hand.", "",
             "## Groups", "",
             "Each visit is put in one group, checked in this order (the first match wins, so crows and",
             "jays are not counted as songbirds, and finches, sparrows and the other subgroups are sorted out",
             "before the `songbirds` catch-all). Asking for `songbirds` means the union: all of them.", "",
             "| group | covers (SpeciesNet taxonomy prefixes) |", "|---|---|"]
    lines += [f"| `{g}` | {', '.join(f'`{p}`' for p in prefixes)} |" for g, prefixes in GROUPS]
    lines += ["", "## Unions", "", "Groups of groups, for questions like \"was the yard clear?\".", "",
              "| union | groups |", "|---|---|"]
    lines += [f"| `{u}` | {', '.join(f'`{g}`' for g in groups)} |" for u, groups in UNIONS.items()]
    lines += ["", "## Classes", "", "Broad: everything in the class, whatever its group.", "",
              "| class | taxonomy |", "|---|---|"]
    lines += [f"| `{name}` | `{cls}` |" for cls, name in CLASS_NAMES.items()]
    lines += ["", "## Anything else", "",
              "A common name (`striped skunk`, `house finch`) matches that label exactly. Visits the detector",
              "found but couldn't name are labelled `animal`; plain `bird` visits couldn't be sorted into a",
              "group, so mention them as possibly songbirds when asked about songbirds.", ""]
    return "\n".join(lines)


def _branches(group: str, taxonomy: str) -> tuple[str, ...]:
    """The taxonomy prefixes a logged name covers: a group's own prefixes, a class ("bird") its
    class, "animal" everything (""), else the label's own taxonomy (trailing empty fields dropped)."""
    for g, prefixes in GROUPS:
        if g == group:
            return prefixes
    for cls, name in CLASS_NAMES.items():
        if name == group:
            return (cls,)
    if group == ANIMAL.name or not taxonomy.strip(";"):
        return ("",)
    return (taxonomy.rstrip(";"),)


def judge_name(logged: str, logged_taxonomy: str, name: str, name_group: str, name_taxonomy: str) -> tuple[str, str]:
    """The tag correcting a logged name with what it really was: (verdict, species).

    Judged against the log's *group*, the name the viewer shows: the same name -> real; something
    under it -> real, named (more precise: animal -> cat, rodent -> rat, songbirds -> house finch, a finch
    now that finches are a songbird subgroup);
    anything else -> wrong species, named (person -> cat). Our groups win over the tree: a jay is a
    passerine, but jays are their own group, so songbirds -> jays is wrong species (CATCH_ALL groups
    excepted: rodent -> rat is more precise). A name the log
    has never used has no taxonomy to place it by: real, named, under a vague log name (as
    tagmodel.accept_label), else wrong species."""
    name = name.strip()
    if name.lower() == logged.lower() or (name_group == logged and name_group in dict(GROUPS)):
        return "real", "" if name.lower() == logged.lower() else name
    branches = _branches(logged, logged_taxonomy)
    tax = name_taxonomy.rstrip(";")
    if not tax:
        return ("real" if branches == ("",) or logged in CLASS_NAMES.values() else "wrong_species"), name
    if any(tax.startswith(b) for b in branches):
        own = group_of(name_taxonomy)
        if own and own != logged and logged in dict(GROUPS) and logged not in CATCH_ALL and own not in UNIONS.get(logged, ()):
            return "wrong_species", name  # under the branch, but its own group (jays in songbirds)
        return "real", name
    return "wrong_species", name
