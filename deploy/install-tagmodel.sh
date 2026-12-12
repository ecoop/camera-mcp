#!/usr/bin/env bash
# Copyright (c) 2026 Eric Cooper.
# Install (or remove) the nightly tag-model job: camera-tagmodel nightly retrains on the owner's
# tags, switches models only if the new one is no worse on the held-out week, and refreshes the
# suggestions (see camera_mcp.tagmodel). Runs daily at CAMERA_MCP_TAGMODEL_TIME (default 03:30,
# local), on the CPU at a lower priority than the monitor. macOS only.
#
#   deploy/install-tagmodel.sh              install (label: CAMERA_MCP_LABEL_PREFIX.tagmodel, default camera-mcp)
#   deploy/install-tagmodel.sh --dry-run    print the generated plist
#   deploy/install-tagmodel.sh --uninstall
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${CAMERA_MCP_DATA:-$REPO/data}"
TEMPLATE="$REPO/deploy/tagmodel.plist.template"
LABEL="${CAMERA_MCP_LABEL_PREFIX:-camera-mcp}.tagmodel"
PLIST="${CAMERA_MCP_PLIST_DIR:-$HOME/Library/LaunchAgents}/$LABEL.plist"
BREW_BIN="$( { command -v brew >/dev/null && dirname "$(command -v brew)"; } || echo /opt/homebrew/bin )"
SVC_PATH="${CAMERA_MCP_PATH:-$BREW_BIN:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin}"
AT="${CAMERA_MCP_TAGMODEL_TIME:-03:30}"
h="${AT%%:*}"; m="${AT##*:}"

render() {
    sed -e "s|@@LABEL@@|$LABEL|g" -e "s|@@REPO@@|$REPO|g" -e "s|@@DATA@@|$DATA|g" -e "s|@@PATH@@|$SVC_PATH|g" \
        -e "s|@@HOUR@@|$((10#$h))|g" -e "s|@@MINUTE@@|$((10#$m))|g" "$TEMPLATE"
}

case "${1:-}" in
    --dry-run) render; exit 0 ;;
    --uninstall)
        launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
        rm -f "$PLIST"; echo "removed $LABEL"; exit 0 ;;
esac
[ "$(uname)" = "Darwin" ] || { echo "macOS only" >&2; exit 1; }
"$REPO/.venv/bin/python" -c "import camera_mcp.tagmodel, torch" 2>/dev/null \
    || { echo "camera_mcp.tagmodel or torch missing in .venv: pip install -e ." >&2; exit 1; }
mkdir -p "$DATA" "$(dirname "$PLIST")"
render > "$PLIST"
plutil -lint "$PLIST" >/dev/null
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed $LABEL: camera-tagmodel nightly at $AT (local)"
echo "  logs: $DATA/tagmodel.log ; decisions: $DATA/tagmodel/nightly.jsonl"
echo "  run now: launchctl kickstart gui/$(id -u)/$LABEL"
