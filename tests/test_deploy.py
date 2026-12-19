# Copyright (c) 2026 Eric Cooper.
"""The launchd service template renders to a valid, fully-substituted plist."""

from __future__ import annotations

import plistlib
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "deploy" / "install-service.sh"


def render(tmp_path, env_extra=None):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CAMERA_MCP_DATA": "/srv/cam/data", **(env_extra or {})}
    out = subprocess.run(["bash", str(SCRIPT), "--dry-run"], capture_output=True, text=True, env=env, check=True)
    return out.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_template_renders_with_no_placeholders_left(tmp_path):
    rendered = render(tmp_path)
    assert "@@" not in rendered
    plist = plistlib.loads(rendered.encode())
    assert plist["Label"] == "camera-mcp"
    args = plist["ProgramArguments"]
    assert args[0] == "/usr/bin/caffeinate" and args[2].endswith("/.venv/bin/camera-monitor")
    assert "/srv/cam/data" in args and plist["StandardOutPath"] == "/srv/cam/data/monitor.log"
    assert plist["RunAtLoad"] is True and plist["KeepAlive"] == {"SuccessfulExit": False}
    assert "bin" in plist["EnvironmentVariables"]["PATH"]  # Homebrew/ffmpeg reachable under launchd
    assert plist["ProcessType"] == "Standard"  # Background clamps CPU and I/O: analysis ran ~4x slower


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_label_and_data_are_overridable(tmp_path):
    plist = plistlib.loads(render(tmp_path, {"CAMERA_MCP_LABEL": "test.monitor"}).encode())
    assert plist["Label"] == "test.monitor"


@pytest.mark.skipif(shutil.which("plutil") is None, reason="plutil is macOS only")
def test_rendered_plist_passes_plutil(tmp_path):
    out = tmp_path / "r.plist"
    out.write_text(render(tmp_path))
    subprocess.run(["plutil", "-lint", str(out)], check=True, capture_output=True)


BRIEF_SCRIPT = REPO / "deploy" / "install-brief.sh"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_brief_plist_renders_with_time_and_recipient(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CAMERA_MCP_DATA": "/srv/cam/data",
           "CAMERA_MCP_BRIEF_TIME": "06:30"}
    out = subprocess.run(["bash", str(BRIEF_SCRIPT), "--dry-run", "+15551234567"],
                         capture_output=True, text=True, env=env, check=True).stdout
    assert "@@" not in out
    plist = plistlib.loads(out.encode())
    assert plist["StartCalendarInterval"] == {"Hour": 6, "Minute": 30}
    assert plist["ProgramArguments"][1] == "+15551234567"
    assert plist["ProgramArguments"][0].endswith("deploy/morning-brief.sh")
    assert plist["EnvironmentVariables"]["CAMERA_MCP_DATA"] == "/srv/cam/data"
    assert plist["EnvironmentVariables"]["CAMERA_MCP_BRIEF_SINCE"] == "14h"  # default window


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_brief_plist_renders_a_cadence(tmp_path):
    # CAMERA_MCP_BRIEF_TIMES (comma-separated) -> an array of StartCalendarInterval entries.
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CAMERA_MCP_DATA": "/srv/cam/data",
           "CAMERA_MCP_BRIEF_TIMES": "02:00,06:00,10:00,14:00,18:00,22:00", "CAMERA_MCP_BRIEF_SINCE": "4h"}
    out = subprocess.run(["bash", str(BRIEF_SCRIPT), "--dry-run", ""],
                         capture_output=True, text=True, env=env, check=True).stdout
    assert "@@" not in out
    plist = plistlib.loads(out.encode())
    cal = plist["StartCalendarInterval"]
    assert isinstance(cal, list) and len(cal) == 6
    assert cal[0] == {"Hour": 2, "Minute": 0} and cal[-1] == {"Hour": 22, "Minute": 0}
    assert plist["EnvironmentVariables"]["CAMERA_MCP_BRIEF_SINCE"] == "4h"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_webapp_plist_renders(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CAMERA_MCP_DATA": "/srv/cam/data",
           "CAMERA_MCP_WEB_PORT": "9000"}
    script = REPO / "deploy" / "install-webapp.sh"
    out = subprocess.run(["bash", str(script), "--dry-run"], capture_output=True, text=True, env=env, check=True).stdout
    assert "@@" not in out
    plist = plistlib.loads(out.encode())
    assert plist["ProgramArguments"][2] == "camera_mcp.web"
    assert "9000" in plist["ProgramArguments"]
    assert plist["KeepAlive"] is True
    assert plist["StandardOutPath"] == "/srv/cam/data/web.log"


def test_web_agent_is_told_the_monitors_label(tmp_path):
    """The zone editor's "apply & reload" restarts the monitor by its label; the web agent's plist
    carries it, from the same CAMERA_MCP_LABEL that install-service.sh uses."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CAMERA_MCP_DATA": "/srv/cam/data"}
    web = REPO / "deploy" / "install-webapp.sh"
    for extra, want in (({}, "camera-mcp"), ({"CAMERA_MCP_LABEL": "example.camera-mcp"}, "example.camera-mcp")):
        out = subprocess.run(["bash", str(web), "--dry-run"], capture_output=True, text=True, env={**env, **extra}, check=True)
        assert "@@" not in out.stdout
        plist = plistlib.loads(out.stdout.encode())
        assert plist["EnvironmentVariables"]["CAMERA_MCP_LABEL"] == want
