# camera-mcp

[![CI](https://github.com/ecoop/camera-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/ecoop/camera-mcp/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-blue)

_Last updated: 2026-12-31_

An MCP server and an always-on monitor for home IP cameras, built to watch for wildlife on one
machine without saturating it.

- **Motion first, models second.** A lightweight motion frontend watches every camera on small
  grayscale frames and opens a window only when something moves; only those windows reach the
  detector. Analysis regions, motion masks and exclusion zones cut the work further, so six cameras
  fit on one Apple-Silicon GPU.
- **Detect, then identify.** MegaDetector finds animals, people and vehicles; SpeciesNet names the
  animal, limited to species found in your area. Each arrival-to-departure is logged as one visit in
  SQLite, with a thumbnail, a full-resolution still and a clip.
- **Junk control.** A memory of fixed scenery, "ignore" zones that drop boxes before they are
  classified, and a reversible gate for unidentified visits keep leaves, fruit and feeder roofs out
  of the log.
- **Ask Claude.** The MCP tools below answer live and history questions (what came by overnight, is
  the yard clear) and say plainly when a camera wasn't being watched.
- **A web dashboard** for browsing visits and analytics, tagging detections down to single boxes,
  favourites with searchable notes, a labels map, drawing zones, and a plain-English ask box.
- **A morning brief** by email or iMessage.

The design is in [docs/phase2-design.md](docs/phase2-design.md), backed by the
[SpeciesNet eval](docs/speciesnet-eval-2026-10-08.md). SpeciesNet's full label list is in
[docs/speciesnet-labels-v4.0.3a.txt](docs/speciesnet-labels-v4.0.3a.txt).

## Tools

| Tool | What it returns |
|---|---|
| `list_cameras` | name, label, tags, aliases, and whether each camera answers right now (a TCP check, no decode) |
| `snapshot(camera, max_width=1024)` | one current frame as a JPEG image, downscaled to `max_width`; from the low-res stream if the camera's main stream is busy (Tapo cameras allow only a couple of main-stream clients) |
| `find_visits(since, until, cameras, tag, taxon, overlapping, min_score, limit)` | animal visits in a stretch of time, newest first; `still_there` marks one happening now |
| `activity_summary(since, until, group_by, cameras, tag, taxon)` | visit counts by `species`, `group`, `camera`, local `hour` or `day`, following your tags |
| `visit_media(visit_id)` | the thumbnail of a visit's best sighting |
| `monitor_status()` | per camera: watched now?, last frame and motion, looks moved?, visits in progress, errors |

Resources: `cameras://list` (JSON) and `cameras://{name}/latest.jpg`.

All tools are read-only. Cameras are addressed by name (loosely: "west alley" finds `west_alley`);
a source URL or credential is never returned. The history tools read the monitor's
`data/monitor.db` read-only.

`since` and `until` take ISO times or durations ago (`15m`, `4h`, `3d`, `2w`), `today`,
`yesterday`. `taxon` takes a group (`jays`, `crows`, `doves/pigeons`, `hawks`, `owls`, `woodpeckers`,
the songbird subgroups `finches`, `towhees`, `juncos`, `sparrows`, `chickadees`, `titmice`,
`warblers`, `wrens`, `nuthatches`, `thrushes`, and `cat`, `dog`, `rat`, `squirrel`, `skunk`, `raccoon`,
`opossum`, `fox`, `coyote`, `person`), a union (`songbirds`, `night-critters`), a class (`bird`,
`mammal`) or a common name.

**Songbird subgroups (#210).** A songbird is put in a subgroup by SpeciesNet's taxonomy: finches
(house finch, pine siskin, lesser goldfinch), towhees, juncos, sparrows (golden- and white-crowned),
chickadees, titmice, warblers, wrens, nuthatches and thrushes (hermit thrush, robin). Towhees and
juncos share the sparrows' family and are matched by genus first. Any other songbird (black phoebe,
black-headed grosbeak) stays `songbirds`, as does every songbird logged before the subgroups.
Asking for `songbirds` means all of them (a union), so counts, the brief and alerts keep their
meaning. Woodpeckers aren't songbirds: they're a bird group of their own. Tagging a songbird with a
species ("house finch") or a subgroup ("finch") files it in the subgroup, and that's "more precise",
not a wrong species. Old visits keep the group they were logged under, but a tag naming a species
counts in its subgroup.

**Your tags decide what a visit is.** Counts, the visit lists, the map, the species menu and the ask
box all go by the name you gave a visit, so one logged `animal` that you tagged `woodpeckers` is found
under woodpeckers and shown as that (`tagged`; `label` keeps what the log called it). A visit tagged
false matches no species, but stays in the unfiltered list; on the map it stays under its logged name.
`swoop` always lists every swoop, whatever it was tagged.

The tag model learns a subgroup once it has 8 tagged training boxes; until
then those boxes count as songbirds, and the nightly comparison scores subgroups as songbirds so a
model that has learned finches isn't judged against one that hasn't on finer names. SpeciesNet has
no Townsend's warbler: tag those `warblers`. `overlapping` finds visits that
overlapped another kind on the same camera: `taxon=cat, overlapping=bird` is cats among the birds.

Every history answer carries `coverage`: the share of the time each camera was actually being
watched (`null` if the log predates that record). "Nothing seen" only means nothing was there when
coverage is near 1. "Is the dog yard clear?" is `find_visits(since="15m", tag="dog_yard",
taxon="night-critters")`.

## Setup

Needs Python 3.12+ and the `ffmpeg` binary (Homebrew: `brew install ffmpeg`). Species identification
(SpeciesNet, the `detect` extra) needs Python below 3.14 until SpeciesNet supports it; everything
else also runs on 3.14.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]'
cp cameras.example.yaml cameras.yaml
```

`cameras.yaml` is git-ignored. A Tapo camera needs only a name and its IP:

```yaml
cameras:
  - name: east_fence
    label: Back fence, east
    host: 192.0.2.10
```

A router can give a camera a new address after a power cut. To have camera-mcp find it again by
itself, add the camera's hardware address, which never changes (`python -m camera_mcp.probe` prints
the line for each camera):

```yaml
    host: 192.0.2.10             # tried first
    mac: "00:00:5e:00:53:10"     # if this device isn't there, search the local network for it
```

It's checked each time the camera is opened, so a camera that takes over another's old address isn't
recorded under the wrong name. Cameras are found with ONVIF discovery, which Tapo cameras answer
without a login; it reaches only the local network. Reserving the addresses in the router works too.

The RTSP URL is built from the host (`rtsp://<user>:<pass>@<host>/stream1`). The login is the
Camera Account set in the Tapo app, and it never goes in a file. On macOS, store it once in the
Keychain; `security` asks for the password, so it isn't typed on the command line:

```bash
security add-generic-password -U -s camera-mcp -a <camera user> -w
```

`$CAMERA_USER` and `$CAMERA_PASS`, if set, take precedence (for other systems, and the tests). On a
headless or remote host the login Keychain is locked in an SSH session, so put
`CAMERA_USER=` and `CAMERA_PASS=` lines in `~/.config/camera-mcp/credentials` (`chmod 600`,
or `$CAMERA_MCP_CREDENTIALS` to point elsewhere) and that is used instead. The same file also
holds the optional email and alert settings (`SMTP_*`, `SMS_ALERT_TO`, `WEB_URL`, `NTFY_*`); see
[`credentials.example`](credentials.example) for every key the code reads, with placeholder
values and the exact `KEY=value` format it expects.
Anything else goes in `source` instead of `host`: a video file (which is how the tests run, and
how to try the server away from home) or a full URL for a non-Tapo camera, where `${VAR}` is
expanded from the environment.

## Use from Claude Code

**As a plugin** (the easy way): this repository is also a Claude Code plugin marketplace. The plugin
brings the MCP server and a Skill, `camera-history`, that teaches Claude how to answer from it:
common questions with the exact tool calls, and how to read coverage, paused cameras, hidden
visits and your tags honestly. It also adds two shortcuts, `/camera-mcp:overnight` and
`/camera-mcp:yard-check [camera tag]`.

```
/plugin marketplace add ecoop/camera-mcp
/plugin install camera-mcp@camera-mcp
```

On install it asks for two settings: the **monitor host** (`user@host`, reached over key-based SSH;
leave it empty if Claude Code runs on the monitor's machine) and the **camera-mcp folder** there
(default `~/projects/camera-mcp`). `CAMERA_MCP_HOST` / `CAMERA_MCP_DIR` in the environment override
them. The plugin's tools are named `mcp__plugin_camera-mcp_cameras__<tool>`; if you added the server
by hand before (below), remove that entry (`claude mcp remove cameras`) so Claude doesn't see every
tool twice, and update any permission rules that named the old tools. To try it without installing:
`claude --plugin-dir plugin`. The plugin lives in `plugin/`; `tests/test_plugin.py` keeps its Skill
true to the server's tools and the taxon list (`plugin/skills/camera-history/reference.md` is
generated from `taxa.py`).

**By hand:**

```bash
claude mcp add cameras -- ~/projects/camera-mcp/.venv/bin/camera-mcp --config ~/projects/camera-mcp/cameras.yaml --data-dir ~/projects/camera-mcp/data
```

No password goes into Claude's settings: the server reads the login from the Keychain, and only
`snapshot` needs it. Without a login the server still starts, the history tools work, and
`snapshot` says how to add one.

## Probe the cameras

```bash
.venv/bin/python -m camera_mcp.probe
```

For every camera in `cameras.yaml`, this checks that it answers and accepts the login, and reports
what its streams deliver (codec, resolution, frame rate). Tapo cameras are checked on both
`/stream1` and `/stream2`. It's read-only: each stream is opened, its header read, and closed.
It exits non-zero if any stream fails.

## The monitor

To run the monitor as an always-on service (its real home is the Mac Studio, where the GPU keeps
SpeciesNet fast enough), see [deploy/README.md](deploy/README.md). Health checks run beside it
(`camera-watchdog`): a text when a camera's video stops inside its watch hours, and a midday report
on whether the detector kept up.


```bash
uv pip install --python .venv/bin/python -e '.[detect]'   # SpeciesNet, for animal identification
.venv/bin/camera-monitor                                    # all enabled cameras, until Ctrl-C
.venv/bin/camera-monitor --camera "west alley" --duration 300
```

For each camera, the monitor:
- **records** the main stream into a ring buffer of 2-second files, copied rather than re-encoded;
- **watches** the low-resolution stream for motion, at 5 frames per second;
- **identifies** what's there: while there's motion, or an animal is still in view, it runs
  [SpeciesNet](https://github.com/google/cameratrapai) on one frame per second from the buffer.
  Every box is classified, and on `wide_view` cameras the detector also looks at tiles of the
  frame, so small animals far away aren't lost;
- **logs visits**: one per kind of animal per camera, from arrival until it's gone 30 seconds
  (a flock is one visit with a head count; a cat among the birds is a second visit). Each visit
  gets a label by vote across its frames, a group (`songbirds`, `jays`, `cat`, `raccoon`...),
  a thumbnail of the best sighting and a clip with the seconds before and after.

Everything goes to `data/` (git-ignored; `--data-dir` or `$CAMERA_MCP_DATA` to move it):
`monitor.db` (visits, their frames, motion windows, camera status), `media/` (thumbnails) and
`clips/`. Dropped streams are reopened with backoff. The first detection loads the model, which
downloads its weights (about 500 MB) on first use.

Without SpeciesNet installed, or with `--detector none`, the monitor watches for motion only and
keeps a clip of every motion window. With it, clips are kept for visits, so leaves, shadows and
insects in the infrared light don't fill the disk; set `training_capture: true` on a camera to
keep motion clips too. A visit's clip is at most `max_clip_seconds` (2 minutes) from its start; if
its best moment, the one its still shows, comes later than that, the clip is the 2 minutes around
that moment instead, so a cat that turns up five minutes into a long songbird visit is in the clip.
The visit records when its clip starts (`clip_start`), so its boxes line up with the video. On a slow machine analysis thins to one frame per segment when it falls
behind (counted as thinned in `analysis_health`, on the dashboard's health line and as a faint band
on the Analytics lag charts); SpeciesNet takes about 4 s per frame on an Intel MacBook Pro's CPU.
If a camera falls more than 30 minutes behind (`max_defer_seconds`), as in a long storm, its oldest
footage is dropped, back to 15 minutes ago, and counted as unanalyzed, so cameras that share a
`priority` all keep being analysed. Visits end at that gap rather than spanning it.

Where the cameras are goes under `site:` in `cameras.yaml`. SpeciesNet drops species not found
there, and an `allowlist` turns any other species into its class ("mammal", "bird"). `timezone`
sets the hours of the day that `activity_summary` reports (default: this machine's):

```yaml
site:
  country: USA
  admin1_region: CA
  timezone: America/Los_Angeles
  allowlist: [domestic cat, domestic dog, northern raccoon, striped skunk, virginia opossum, aves]
```

The web dashboard's species filter is built from what's actually been seen (most frequent first,
with `night-critters` once one has shown up). To pin it to a fixed menu instead, set
`menu_species: [night-critters, cat, raccoon, …]` under `site:` — then only those show, in that
order.

The visit viewer's one-click names are the ones you tag most on that camera. To offer a name before
you've used it much (an owl you're waiting for), add it under `site:` with `quick_species: [owl]`:
it follows the learned ones on every camera, and never takes one of their six places. A singular name counts as its group, so the tag model
learns a visit tagged "owl" as owls.

The time filter takes "last 2h" … "30 days", or **from–to…** for a range between two local times
(an empty "to" means now); every view uses it. The feeds grid lists the window's newest 60 visits,
with "N of M visits · load more" underneath for the next 60.

Settings, site-wide under `monitor:` or per camera: `pre_seconds`, `post_seconds`,
`quiet_seconds`, `motion_fps`, `pixel_threshold`, `min_changed`, `detect_every_seconds`,
`visit_close_seconds`, `min_box_conf`, `max_boxes`, `save_people_images` (default true),
`detect_vehicles` (default false; for a driveway camera) and `training_capture`.

**Swoops.** A hawk swooping at a feeder is past in under a second, usually through open air outside
the motion ROIs, and the detector (about a frame a second, on a crop) rarely gets a usable look. So
with `swoop: true` on a camera, the motion stage, which sees every low-res frame, also watches the
**whole frame** (motion masks still apply, motion ROIs don't) for a large patch that travels far,
nearly straight, in a second or two. Each one is kept as a short clip, with a still and a thumbnail
of the frame that shows it best. It's logged as a hidden visit labelled `swoop`, left out of counts
and the usual views. Pick **swoop** in the species menu to see them, and tag each with what it
was. The morning brief says how many there are. Swaying branches go nowhere, lighting changes (a
porch light, dusk exposure) are skipped, and long thin patches (a clothesline lit by the infrared)
are left out, so what remains is worth a look, not proof of a hawk. On two days of saved clips the
default settings picked out only people walking through the backyard, but about 20 squirrels a
day sprinting along a fence top, so turn it on where hawks hunt. Settings, per camera:
`swoop_min_size` (0.003 of the frame), `swoop_max_size` (0.25), `swoop_min_travel` (0.25 frame
widths), `swoop_max_seconds` (1.5), `swoop_min_frames` (3), `swoop_cooldown_seconds` (30) and
`swoop_daily_cap` (40). Try settings on footage before turning it on:

    python -m camera_mcp.swoop scan data/clips/backyard/2026-12-16/*.mp4 --camera backyard

**Learned scenery.** Fixed objects that the detector keeps mistaking for an animal or a person
(an empty feeder, a cloth on a rail, clothespins on a line) are learned after 5 sightings over 10
minutes at the same place and size, and ignored from then on (`data/scenery/`). Named animals are
never ignored, however still they sit.

**Unnamed-visit gate.** Swaying leaves and fruit don't sit still enough to be learned as scenery,
so they become visits of a bare "animal". Per camera, `unnamed_min_conf` hides such a visit when
its best detector box is below that confidence, and `unnamed_min_travel` hides it when its boxes
moved less than that many box sizes (a leaf sways in place; an animal crosses the frame) unless
its best box reached `unnamed_travel_conf` (default 0.5). Both are off (0) by default. Hidden visits
are kept, with the reason, and counted as `hidden` in history answers;
`find_visits(include_suppressed=true)` lists them. Visits with a name are never hidden. Try values
against the camera's own history first (read-only):

```bash
.venv/bin/camera-backtest --since 7d --camera east_fence --min-conf 0.3 --min-travel 0.5
```

People get one rule of their own. The detector also boxes fruit (oranges on a tree, say) as a
"person", and the classifier never sees those boxes, so `person_min_conf` hides a "person" visit
whose best box stays below that confidence. Real people usually box far higher. It is off (0) by
default and can be set inside a `when:` block. Try it the same way:
`camera-backtest --camera backyard --person-min-conf 0.5`.

To check the gate by eye, pick species "animal" and tick **+ hidden** on the dashboard: hidden
visits show a badge with the reason. Open one and mark it real or false; the viewer moves on to
the next visit in the queue picked beside **next ›** (unlabelled in the grid, most useful, or boxes to
tag; the choice is remembered), or press **next ›**. Wrong sp. moves on once you've said
what it was. When the queue has nothing left, the viewer closes and a note at the
bottom of the page says so (in the grid's queue, with a pointer to **load more** when older visits
aren't listed yet). The backtest's `lbl_real` column then
counts real animals the rules would hide. A label is per visit, but a visit you mark real
can still have a junk box or two (a bird on the feeder plus a box on the clothesline), so single
boxes can be tagged too, and any tag can say what the animal actually was (a species: the right
name for a wrong-species visit, or a name for an unnamed one; never on a false one). A box with no
tag of its own takes its visit's where that must hold: every box of a false or wrong-species visit,
and of a real visit whose boxes all stayed in one place. A real visit whose boxes moved around
leaves them untagged.

In the viewer, one set of tag buttons tags the target picked in the **tag** row: the whole visit, or
one box (pick its chip, or click it on the still: a click, not a drag). An untagged visit with
several boxes starts on its most confident box, and each tag moves to the next box. Once every box
on the still has its own tag, they tag the visit (noted "from boxes"): false if all are false, the
shared verdict and species if the animal boxes agree, else real with no species (a rat and a bird:
each box keeps its own); then the viewer moves on. Boxes are outlined by their tag (green real, grey
false, amber wrong species, red none yet; dashed when the tag comes from the visit's), with a
✓ / ✗ / ≠ mark. The buttons are **✗ false**, **✓ real** (the log's name is right) and
**✎ correct…** (it was something else, or something more exact), with the log's name beside them,
which is what a tag is judged against. Correct… asks **what was it?**, suggesting names you've used
and groups seen here; picking one saves it and moves on (so does Enter, or leaving the field, for a
typed name), Esc cancels. Beside them, up to six one-click names are the ones you've tagged most
on that camera (at least twice; the site's most used until a camera has its own): a click, or
shift+1, shift+2, ..., is the same as typing that name into correct…, for the box picked or the
visit, so a still with several boxes is a click per box. The app works out which kind of
correction that is from the name: under the log's name it's real and named, "more precise"
(animal → cat, bird → doves/pigeons, songbirds → house finch, rodent → rat); anywhere else it's wrong
species, named (person → cat, songbirds → doves/pigeons). Our groups win over the tree: jays and
crows are passerines, but songbirds → jays is wrong species. Keys while a visit is open: **f** false,
**r** real, **c** correct…, **a** accept the suggestion, **m** a note, **n** or **→** next, **b** or **←** back
(**‹ back** reopens the visit you just left, to fix a slip; the queue next walks is unchanged), **1–9** pick a box (in
the tag row's order), **0** the whole visit; Tab reaches the buttons and Enter or Space presses one.
The **boxes to tag** queue
walks the real visits whose still still has an untagged box (narrowed to the camera filter): the
ones to revisit before the stills are used as training data.

One box sometimes holds **several animals** (a few songbirds close together). With a box picked,
**holds ×2 ×3 ×4 ×5+** in the tag row says how many it really holds. On a box already tagged it saves
at once; on one not yet tagged it goes with the box's next tag, and a second click undoes it. The
saved line says it ("saved ✓ box 1: real ×3"). A visit's **most at once** then counts the frame's
boxes plus the extra animals (stored as `visits.counted`; readers take the larger of that and the
detector's count). The tag model ignores the count: the species is all a classifier needs.
`/api/labels/several` lists every box tagged this way (visit, frame, box and its position), for
splitting such boxes later and for counting how often the detector does this.

Counts follow the tags, in Analytics' timeline and in `activity_summary` (so in Claude's answers
too): a visit tagged false is left out, and one you named counts under that name and its group
(a group or class name as itself, otherwise the group the log files that name under).

**Recording times.** Each Live tile says when its camera records ("records all day", "not recording
until 7 PM"); click that to pick all day or a start and end time. It applies within seconds, with no
restart, and is kept in `data/hours.json`, which then wins over the camera's `active:` in
`cameras.yaml`. Live video plays at any hour; outside its times a camera just isn't recorded.

On a phone the feeds page keeps its top short: paused cameras share one chip, and the filters fold
behind one button that says what they're set to (tap it to change them).

Boxes are outlined just outside their edge, on the still, the full-res image and alert pictures, so
even the selected box's thicker line doesn't cover the animal; zooming in doesn't thicken it.

The viewer's own tools sit small and together above the tags: **▶ clip**, **☆**, **note**, **hide**, **boxes**
and **full-res ↗**.

**Favourites.** Separate from tags, **☆** in the viewer stars a visit as a keeper. Starred
while its clip plays, it keeps that moment and reopens there (paused); starred on the image, it
opens on the still. Starred visits show ★ after their name, and **★ favourites** in the filter bar
lists them all, from any time (the window is ignored) and hidden or not. Nothing cleans up visit
media today; any future cleanup must leave favourites alone.

**Notes.** **note** (or **m**) writes what happened on a visit, for finding it again: "owl grabs a
rat #predation". A note stars the visit, and Enter saves it (Esc undoes; an empty note clears it,
the star stays). The log often splits one event into several visits; **+ visit before** and
**+ visit after** add the camera's neighbouring visits to the note, which is then kept on each of
them (a neighbour with a different note of its own isn't merged). **★ search notes** in the filter
bar lists starred visits whose note has all the words typed, from any date, and starred tiles show
their note. The ask box and Claude find them too: `find_visits(note="owl rat")`. Unstarring a noted
visit asks first, since its note goes with it.

A visit opens on its full-resolution still, even when the grid loaded before the visit ended; only a
visit with no frame kept shows its thumbnail (scaled up, without boxes). In the viewer, scroll or
pinch to zoom, and drag to pan once zoomed; on a touch screen a double tap zooms in at that spot,
or back out. **⤢** fills the window with the viewer, tags and all; a phone always shows it that
way. **full-res ↗** opens the still in its own tab, filling the window, with the same zoom and
pan (a double click or tap zooms in, or fits again; **boxes** turns the detector's boxes off;
**jpeg ↗** is the file itself; **tag ›** opens the visit here).

**Exclusion zones.** In the zones editor (`/zones`), the **exclude** tool marks spots that only
ever produce junk: a feeder roof's underside, a patch of hedge. Each zone has a mode (click it to
switch):

- **Ignore**: anything boxed here (box centre in the zone) is dropped as soon as MegaDetector finds
  it, before SpeciesNet classifies it, so it never opens or extends a visit and can't keep the camera
  analysing. For spots no animal can be. (A phantom "bird" on a feeder roof's underside once held a
  visit open all night: 72% of that camera's analysed frames in a day.) Dropped boxes leave no visit
  to show again, but the monitor log keeps a periodic tally ("exclusion zones dropped N on …"); to
  undo, switch the zone to **hide unrecognized** or delete it.
- **Hide unrecognized**: a visit SpeciesNet couldn't identify (a bare "animal"), with all its boxes
  in the zone, is hidden when it ends (reason `zone`): kept, and shown again with one click. An
  identified animal is never hidden. It can only act at the end: whether a visit is identified is
  only settled then. It doesn't reduce load.

An exclusion zone can also have a **box size** range (optional, per zone; `min_size` / `max_size`
in `zones.json`): only boxes whose larger side, as a fraction of the frame, is at least the "from"
and below the "below" count as in the zone. Size separates a fixed object from an animal at the
same spot, which position alone can't:

- **from** (big fixed object, small animals): on backyard, 99.9% of the ~70k boxes centred on a
  feeder roof were 0.052 or larger (median 0.075), while birds crossing there boxed at 0.015–0.03.
  From 0.04 lets a polygon be generous without dropping those birds.
- **below** (small fixed object, bigger animals): on west_alley, a bolt-loop swinging on a squirrel
  shield boxed at 0.024–0.032, while a rat sitting on it boxed at 0.05. A small zone over the
  bolt's swing with below 0.04 drops the bolt and keeps the rat.

To size a zone for something that moves (a swinging part), draw it over the whole spread of its
boxes, not one frame's: the labels map shows where past boxes landed. Zones without a size range
behave as before.

Any visit can be shown or hidden by hand from the viewer (**show** / **hide**), to undo a wrong call
by the gate or a zone. Zones apply to new visits. In `zones.json` the modes are `ignore` and
`hide_unrecognized` (the earlier `all` / `unnamed` are still read).

**Alert areas.** `alert_species: [coyote, owls, …]` under `site:` (or the Alerts page, below) texts `SMS_ALERT_TO` the first
time one of those is seen on any camera, then stays quiet for 5 minutes per species. That only
works when the label is right, and labels on small or partly hidden animals often aren't: a cat on
a fence can be logged as a bird, a rodent, an animal or even a person. An **alert area** goes by
place and size instead. Draw one with the **alert area** tool in the zones editor, and anything
boxed with its centre inside, at least **min size** of the frame across and not labelled one of its
**skip** labels or groups, sends a text, whatever its label: `cat on fence: bird at west_alley,
9:02am`. The text starts with the area's **name** and carries the label, so you can judge it.
Each area then stays quiet for 5 minutes. New areas start at min size 0.06 (most songbirds box
smaller; a cat on a fence boxed 0.04–0.21) and skip `squirrel, rodent`, which sit in the same places
at the same sizes as a cat but are usually labelled right. Areas are opt-in, per camera, and need
the same mail settings and `SMS_ALERT_TO`. In `zones.json` they're under `alert`:
`{"rect" | "poly", "name", "min_size", "skip": [...], "off": true}`.

`min_size` is a fraction of the frame, not a real-world size: a box counts if its width is at least
that share of the frame's width, or its height that share of its height (0.12 is about 307×173 px
on a 2560×1440 camera). On the zones page, **show size** draws an area's min size on the picture
(drag it next to the spot to compare), and under each area a strip shows the size of every box that
set it off in the last 30 days, coloured by what you tagged the visit, with the min size as a line:
so you can see whether it falls between the cats and the doves (`GET /api/alerts/sizes/{camera}`).

**The Alerts page** (`/alerts`) lists every alert, species and area, with how many it sent in the
last 14 days and what you tagged those visits as (`64 sent · cat 6, doves/pigeons 5, false 3`), so
you can see which alert is mostly wrong. An alert area can be switched off there: it stays as drawn
(`"off": true`) and sends nothing until it's switched back on, which restarts the monitor as a zones
save does. **Species alerts** are edited there too: add one for any group (cat, owls, fox, …),
switch it off, or choose the cameras it watches, so a "cat" alert can skip a camera where squirrels
keep getting called cats. They're a grid, an alert per row and a camera per column: a lit square is a
camera it watches, one tap lights or clears it, and nothing changes until **Save** (one monitor
restart for the lot). They're saved in `data/alerts.json`; until the
page first saves, `alert_species` in the YAML are the alerts, on every camera. The monitor records each alert it sends
(table `alerts_sent`), so the counts start from when it first ran with this.

Every alert links the visit its box was filed in, and that visit stays shown: the unnamed-visit
gate and the tag model never hide a visit that set off an alert (an exclusion zone still does). A
box SpeciesNet only calls "animal" (or plain "bird") joins a named visit only when it's near where
that animal was last seen; far from any (a cat on a tree while a songbird is at the feeder), it
gets a visit of its own, so the alert and the feed agree.

A visit's thumbnail and full frame are saved as soon as it starts (and again for each better frame),
and its boxes frame by frame, not only when it ends, so a visit still going on opens with its boxes
drawn (its clip comes when it ends). A save on the Alerts or zones page restarts the monitor gently: it's asked
to stop, closes its open visits with their pictures and clips, and is started again (killed only if
it hasn't stopped in about two minutes). So an alert's visit is in the grid with a picture even if
the monitor restarted mid-visit. A visit with no picture at all is listed as "no picture saved"
instead of left out; one an alert went out for shows the frame the alert kept.

`SMS_ALERT_TO` can be a plain email address, and that's the reliable choice: several carriers have
shut their email-to-text gateways (AT&T's `txt.att.net` no longer delivers). An alert email has the
alert as its subject, shows a close-up of the box that set it off at full resolution, and attaches
the whole frame with the box drawn on it. Set `WEB_URL` (the dashboard's address as your phone
reaches it, e.g. `http://studio.local:8080`) in the credentials file and it also links to the visit
(`/?visit=<number>&at=<frame time>`), which opens it in the dashboard ready to tag, on the frame the
email showed (kept under `data/alerts/`) rather than the visit's best frame, which in a long visit can be
minutes away and somewhere else.

**Push alerts.** Email can sit for minutes before a phone notices it. For alerts in seconds, add
`NTFY_TOPIC` to the credentials file and subscribe to that topic in the [ntfy](https://ntfy.sh) app
(iOS, Android, or a browser). Every alert is then also pushed, with the close-up as its picture,
and tapping it opens the visit (with `WEB_URL` set). There's no account or carrier sign-up. On the
public ntfy.sh server anyone who knows a topic can read it, so make the name long and unguessable,
or point `NTFY_SERVER` at your own server (with `NTFY_TOKEN` if it needs one). `NTFY_PRIORITY`
(default `high`) sets how loudly it arrives; `max` can break through Do Not Disturb if you allow ntfy
to. Push works alongside the email or without it: alerts need mail settings and `SMS_ALERT_TO`, or
`NTFY_TOPIC`, or both.

**Drawing zones.** The editor zooms (wheel, trackpad pinch, or **+ / − / fit**) and pans
(**Space**-drag, middle-drag or **✋**), on a full-resolution snapshot. Motion ROI, motion mask,
exclusion zones and alert areas can be **polygons** as well as rectangles: pick **polygon**, click points, close
with **Enter**, a double-click or a click on the first point; drag a point to move it, **Alt**-click
to delete one. The analysis ROI is always a rectangle (the detector needs one). Polygons cost no
throughput: motion zones are rasterised into a pixel mask once at startup (per frame it's one
multiply, whatever the shape), and exclusion zones are checked once per visit. In `zones.json` a
polygon is `{"poly": [[x, y], ...]}` beside the `[x, y, w, h]` rectangles.

**Several motion ROIs.** A camera can have more than one motion ROI, one per spot worth watching
(say two feeders at opposite ends of the frame); motion inside any of them counts, and motion masks
still cut holes in them. Draw another with the **motion ROI** tool and it's added, not swapped in.
In `cameras.yaml` or `zones.json`, `motion_roi` takes one shape, as before, or a list of them. A
camera with one keeps it in the single-shape form, so an older version still reads the file.
The editor lists the zones in the order they apply (motion ROI and mask, then the analysis ROI,
then exclude and alert), and warns when a motion ROI reaches outside the analysis ROI: motion
there would wake the detector for a part of the frame it never looks at.

To make zones stand out against a camera's picture, the **colours** row under the tools sets each
zone kind's colour, the line width (thin, thick, thicker) and the fill (none, light, strong). These
are kept in your browser and change only how the editor draws zones, not the zones themselves.
**reset** goes back to the defaults. When you switch cameras, the last camera's picture is hidden
until the new snapshot is in.

**Changing the analysis ROI.** A visit's boxes are stored as fractions of the analysis ROI in
effect when it was analysed, and each visit records that ROI (`visits.roi`). So after the ROI
changes, older visits still show their boxes where they were (viewer, labels map, tag model).
Visits from before the ROI was recorded fall back to the camera's ROI now. Once it's known which
ROI was in effect when (draw a few stored boxes on their stills under each), record it on them:

    python -m camera_mcp.store backfill-roi --camera west_alley --roi 0.08,0.13,0.48,0.43 --until 2026-11-04T20:38:26Z

`--since` / `--until` are UTC; no `--roi` means the whole frame. It only fills visits that have no
ROI recorded, never overwrites one.

**Moved-camera check.** Every 5 minutes, when nothing is moving, the monitor compares each
camera's view with a stored reference (one for day, one for infrared night, in `data/views/`).
If three checks in a row don't match, it logs a warning and sets `view_moved_since` in the
camera's status: a raccoon may have tilted it. After re-aiming a camera on purpose, forget its
old reference:

```bash
.venv/bin/camera-monitor --reset-view east_fence
```

## Live tiles

The dashboard's **Live** row shows each camera now. The picker beside it plays the tiles at 1 or 5
pictures a second, from each camera's low-resolution stream (640x360 on a Tapo), or falls back to a
still every 2 minutes. Only tiles on screen play, and only while the feeds view is showing in a
visible tab: one ffmpeg per watched camera, shared by every viewer, at low CPU priority, stopped a
few seconds after the last viewer goes. A tile fetches one picture at a time rather than holding a
stream open: browsers allow six connections to one site, and six streams left none for the rest of
the page. Click a tile to see that camera larger at 5 a second (that view is a stream).
Detection comes first: while the analysis queue is behind (more than 8 segments waiting), the tiles
drop to one picture every 10 seconds and say so.

## Labels map

The dashboard's **map** view plots past visits for one camera over its picture: one dot per visit,
at its most confident box (the one its viewer shows), coloured by your label (false, real, wrong
species, and optionally unlabelled). Hover for the label, time and frame count; click a dot to open
the visit in the usual viewer and re-check or re-label it (the dot recolours). Scroll to zoom, drag
to pan. It uses the dashboard's camera, species and time filters. Clusters of "false" dots are where
an exclusion zone may belong; a "real" dot inside one is where a zone would cost you. After a camera
is re-aimed, older visits plot against the new view, so narrow the time window to after the change.

A visit opened from the map moves on through the map's own dots: **next ›** (and a tag) goes to the
next dot the map shows, so its camera, time window, ticked labels and day/night all hold. Tick only
**unlabelled** to work through just those. The queue beside **next ›** offers **this map, newest**
(newest first) or **this map, nearest** (the dot nearest the visit you're on, for clearing a
cluster); the order you pick is remembered. The open visit's dot is ringed; a dot opened once
isn't offered again until the map reloads, and a tag that no longer matches the ticks takes its dot
off the map. Opening a visit from the visits grid goes back to the grid's queue.

**day** / **night (IR)** show visits seen in colour or under the camera's infrared light apart
(junk behaves differently in each). With only one ticked, the picture is the newest still of that
kind in the window, so night dots sit on a night view. Each visit's light is read from its
thumbnail when it's saved: an infrared picture has no colour at all. Visits logged before this are
filled in when the monitor next starts.

## Ask the dashboard

The dashboard can answer plain-English questions about the visit log ("all skunks in the last 24
hours?", "when do raccoons come?", "was every camera watched last night?"). Claude (`claude-opus-5-5`,
low effort) answers with the MCP server's own read-only history tools (`find_visits`,
`activity_summary`, `monitor_status`, `analysis_health`), listed and called in process, so each tool
is defined once, in `server.py`, for the ask box, Claude Code and any agent alike. Visits it mentions
show as thumbnails you can open, label or hide. **Only metadata leaves the machine** (labels, times,
counts, camera names), never images or clips. It can't change settings or control cameras.
The same box finds visits by number, with no model call and whether or not asking is on: `#15779`
opens that visit ready to tag, and `#13818 #7151` shows several.

An answer's visits (or several looked up by number) are a **result set**: open one and the viewer's
**next** and **back** (and moving on after a tag) step through those visits only, in the order shown,
so you can tag your way through an answer without wandering into the feed. **clear**, under the
answer, ends it (as does a new question, which replaces it), and next goes back to the queue it had
before. The set is also offered as "these results" in the queue menu beside next.

It's off until the host has an API key. To turn it on:

```bash
.venv/bin/pip install '.[ask]'
```

then add a line to the credentials file (`~/.config/camera-mcp/credentials`, chmod 600; the
environment overrides it), and restart the web agent:

```
ANTHROPIC_API_KEY=sk-ant-...
ASK_DAILY_USD=1.00
```

Spend is capped per day (`ASK_DAILY_USD`, default $1.00), tracked in `data/ask_usage.json` and
checked before every model call; the box shows each answer's cost and the day's total. A typical
question costs a few cents (the box shows the real figure). If Claude declines a question, it's retried server-side on
another model (`fallbacks: "default"`).

**Agent SDK backend.** With `ASK_BACKEND=agent` in the credentials file (and `pip install '.[agent]'`),
the box answers through the Claude Agent SDK instead of its own tool loop: a locked-down Claude Code
process per question whose only tools are those four, from `camera-mcp --metadata-only` over MCP.
Same answers, cap and ledger; a few seconds' startup. Delete the line to go back.

## Scheduled agents

`camera-agent <job>` runs one job with the same lock-down and writes `data/agent/<job>/<date>.md`
(`--email` also mails it). A job's prompt is the plugin skill of the same name, so
`/camera-mcp:weekly-digest` in Claude Code runs the same text. Jobs use `claude-sonnet-5-5`, at most
$0.25 a run and `AGENT_DAILY_USD` (default $0.50) a day, tracked in `data/agent_usage.json`.

| job | what it writes |
|---|---|
| `weekly-digest` | the last 7 days against the 7 before: what changed, firsts, coverage gaps |

`deploy/install-agent.sh weekly-digest` schedules it weekly (Sunday 08:00 by default, by email).

## Tag model (experimental)

`camera-tagmodel` learns the owner's tags on top of SpeciesNet (#153). For each tagged visit's
still it crops the tagged boxes, reads SpeciesNet's features (the 1,280 numbers its last layer
reads, through a forward hook; SpeciesNet itself is unchanged), and trains two small linear heads:
real or false, and which group. The last 7 days with tags are held out as the test set, and the
report compares the model with the detector's confidence and with what the log said.

    camera-tagmodel [--device cpu] [--threads 4] [--test-days 7]

It reads the visit log read-only and writes only under `data/tagmodel/`: a feature cache
(`features.npz`, keyed by box and where it was cropped, so a re-run featurizes only new boxes or ones now placed differently) and a versioned folder with `model.pt`,
`report.md` and `report.json`. The default runs on the CPU at 4 threads, leaving the GPU to the
monitor.

    camera-tagmodel suggest [--since 3d] [--model data/tagmodel/<stamp>]

scores the untagged visits since then with the newest model and writes
`data/tagmodel/suggestions.json`. The visit viewer then shows "suggests **cat** 92% (logged as bird)"
with an **accept** button, which records the tag that suggestion implies for the whole visit: real
if the log said the same, real and named if the log only said animal or bird, wrong species and
named otherwise. It moves on like any tag. Every tag says what it saved beside the buttons ("saved ✓
whole visit: real (opossum)", or "box 2: …" for a box), and a visit you open again says "your
tag: …"; once accepted, the button reads **accepted ✓**. The **most useful** queue for **next ›** (or the link above the visits grid) walks the
untagged visits the model would learn most from: first those where it contradicts the log's name,
then those it's least sure of.

Each tag records how it was made (`via`): `queue` (most useful), `accept`, `grid`, `map`, `link`
(`/?visit=`), `ask` (a looked-up visit), `boxes` (boxes to tag) or `api`; tags from before that
have none. A visit tag also keeps the suggestion that was on show when it was made (model, group,
how sure), so how often you agree with the model can be measured. The training report splits its
test boxes by `via`.

    camera-tagmodel nightly [--since 7d] [--test-days 7]

does both each night (#153 step 4; `deploy/install-tagmodel.sh` schedules it). It trains a
candidate and scores it beside the model in use on the candidate's test week, which neither has
trained on. The candidate replaces the model in use only if it is no worse, within a point, at
both real-or-false and which group. `data/tagmodel/current` names the model in use, so once
nightly has run, a hand-run `camera-tagmodel` adds a run without switching to it. The night then
suggests with the model in use, appends its scores and decision to
`data/tagmodel/nightly.jsonl`, and trims the feature cache to tagged boxes and the visits just
scored, so it doesn't grow without end.

The **Analytics** page's "Tag model · nightly retrain" panel shows the last 30 nights. It gives the
model in use, then one row a night: switched or kept, both models' scores on the test week (the
better in bold), how many tagged boxes they were tested on and how many untagged visits were
scored. The morning brief has one line on last night ("🧠 Tag model: kept Dec 16 (last night's
was worse at naming the animal; 1,753 test boxes)"). Both warn when no run has been logged for 26
hours. `/api/tagmodel/nightly?days=30` returns the same records.

**Live in the monitor (#206), off by default.** With `site: tagmodel_live: true` the monitor runs the
model in use on every box SpeciesNet classifies, so the visit log gets its answers. The features come
from the same hook on SpeciesNet's last layer, so there's no extra model pass: the heads take well
under a millisecond a frame. A box is named by the group head when it is at least `group_p` sure (0.9),
the real head thinks there's an animal, and the group differs from SpeciesNet's; when they agree,
SpeciesNet's more specific name stays. A visit is hidden (`suppressed` = `tagmodel_false`, recoverable
like the gate's) when the real head, averaged over its boxes by detector confidence, is at least
`false_p` sure (0.9) there was no animal; never when any box went unscored. Thresholds:
`tagmodel_live: {group_p: 0.9, false_p: 0.9}`. Each visit records what the heads did and SpeciesNet's
own answer (`visits.tagmodel`), and each box keeps theirs (`"tm"`) and, if renamed, SpeciesNet's label
(`"sn"`) in `visit_frames.boxes`, so either reading can be recovered. A new model from the nightly
retrain is picked up within a minute, without a restart. With no model, or one that won't load, the
heads stay out of the way and SpeciesNet's answers stand (one warning in the log). The tag model's
report compares with "what the log said", so once it's on, that column is the heads' own answer.

## Benchmark

```bash
.venv/bin/python -m camera_mcp.bench --clip some.mp4 --clip other.mp4    # or --camera backyard
```

Times SpeciesNet the way the monitor runs it (every box classified), on the whole frame and
tiled, and says how many busy cameras this machine can keep up with at one analysed frame per
second each. On a 2020 Intel MacBook Pro (CPU only: PyTorch can't use Iris Plus graphics) it
measured 7.2 s per frame whole, 20.4 s tiled, so about 0.14 busy cameras; Apple Silicon runs it
on the GPU (MPS).

## Tests

```bash
.venv/bin/python -m pytest -q
```

The tests generate a clip with ffmpeg and use it as a camera. No network or hardware is needed.

CI (`.github/workflows/ci.yml`) runs on every PR, on Python 3.12 and 3.13, the
versions the whole product (species identification included) runs on: it builds the wheel,
installs it, imports every module from the installed package, starts the entry point, and runs the
tests (without SpeciesNet, which the tests stand in for). A PR merges only once CI passes.

## Design notes

- **Capture goes through the `ffmpeg` binary, not OpenCV's video backends.** OpenCV's macOS wheels
  don't reliably bundle FFmpeg (4.14 and 5.0 on Intel Macs have none, so no RTSP). The binary can
  also use hardware decode on Apple Silicon.
- **The server holds no per-camera state.** Each snapshot opens the stream, takes one frame and
  closes it. Continuous watching (detection, buffering, recording) belongs to a separate monitor
  process, which will write events the server reads (phase 2).
