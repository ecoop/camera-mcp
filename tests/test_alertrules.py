# Copyright (c) 2026 Eric Cooper.
"""Species alerts the Alerts page edits: the YAML's until the page saves, then data/alerts.json; each
can be off or limited to some cameras, and the alerter goes by that."""

from __future__ import annotations

import json
from datetime import timezone

import pytest

from camera_mcp.alertrules import (
    SpeciesAlert, alert_names, load_species_alerts, parse_species_alerts, save_species_alerts,
)
from camera_mcp.alerts import Alerter
from camera_mcp.errors import ConfigError


def test_the_yaml_alerts_stand_until_the_page_saves(tmp_path):
    assert load_species_alerts(tmp_path, ("coyote", "cat")) == (SpeciesAlert("coyote"), SpeciesAlert("cat"))
    save_species_alerts(tmp_path, [SpeciesAlert("cat", cameras=("west_alley",)), SpeciesAlert("fox", off=True)])
    assert json.loads((tmp_path / "alerts.json").read_text()) == {
        "species": [{"name": "cat", "cameras": ["west_alley"]}, {"name": "fox", "off": True}]}
    assert load_species_alerts(tmp_path, ("coyote",)) == (SpeciesAlert("cat", cameras=("west_alley",)),
                                                         SpeciesAlert("fox", off=True))  # the YAML no longer counts


def test_a_bad_alerts_file_is_refused():
    assert "doves/pigeons" in alert_names() and "person" in alert_names()
    for bad in ([{"name": "unicorn"}], [{"name": "cat"}, {"name": "cat"}], [{"name": "cat", "off": "yes"}],
                [{"name": "cat", "cameras": "west_alley"}], {"name": "cat"}):
        with pytest.raises(ConfigError):
            parse_species_alerts(bad, "alerts.json")


def test_the_alerter_sends_only_where_an_alert_applies(monkeypatch):
    sent = []
    a = Alerter([SpeciesAlert("cat", cameras=("west_alley",)), SpeciesAlert("fox", off=True), "coyote"],
                {"SMTP_HOST": "x"}, "me@example.com", timezone.utc)
    monkeypatch.setattr(a, "_send", lambda key, body, *rest: sent.append(body) or True)
    assert not a.maybe_alert("east_fence", "cat", 0.0)   # not one of its cameras
    assert a.maybe_alert("west_alley", "cat", 0.0)
    assert not a.maybe_alert("west_alley", "fox", 0.0)   # switched off
    assert a.maybe_alert("east_fence", "coyote", 0.0)    # a plain name: every camera
    assert len(sent) == 2 and a.species == {"cat", "coyote"}
