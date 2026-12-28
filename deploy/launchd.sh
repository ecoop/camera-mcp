# Copyright (c) 2026 Eric Cooper.
# Shared by the install-*.sh scripts: (re)load a LaunchAgent without racing launchd.
#
#   . "$REPO/deploy/launchd.sh"; reload_agent LABEL PLIST
#
# `launchctl bootout` returns before launchd has finished tearing the old job down, so an immediate
# `bootstrap` can fail ("Bootstrap failed: 5: Input/output error") and leave the agent unloaded:
# for the monitor, that means nothing is watched until someone notices. So wait for the old job to
# go, then retry the bootstrap a few times, and fail loudly if it still won't load.
#
# The wait must outlast the longest stop launchd allows (60 seconds for an agent): the monitor uses it
# to save the visits in progress. Until the old job is gone, `launchctl print` still finds it, which
# must not be taken for the new one having loaded.

reload_agent() {
    local label="$1" plist="$2" domain="gui/$(id -u)" i gone=""
    launchctl bootout "$domain/$label" 2>/dev/null || true
    for i in $(seq 1 "${LAUNCHD_WAIT:-150}"); do  # half-second steps until the old job is gone
        launchctl print "$domain/$label" >/dev/null 2>&1 || { gone=1; break; }
        sleep 0.5
    done
    if [ -z "$gone" ]; then
        echo "could not reload $label: the old job is still stopping, so the new one was not started" >&2
        echo "  once it is gone, run: launchctl bootstrap $domain $plist" >&2
        return 1
    fi
    for i in $(seq 1 "${LAUNCHD_TRIES:-5}"); do
        if launchctl bootstrap "$domain" "$plist" 2>/dev/null; then
            return 0
        fi
        sleep "${LAUNCHD_RETRY_SECONDS:-2}"
    done
    if launchctl print "$domain/$label" >/dev/null 2>&1; then
        return 0  # loaded after all (a bootstrap reported an error but went through)
    fi
    echo "could not load $label: launchctl bootstrap $domain $plist failed ${LAUNCHD_TRIES:-5} times" >&2
    echo "  try it by hand: launchctl bootstrap $domain $plist" >&2
    return 1
}
