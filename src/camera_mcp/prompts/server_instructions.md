<!-- Copyright (c) 2026 Eric Cooper. -->

Home cameras watched by an always-on monitor that logs animal visits.

Live: list_cameras, then snapshot for a current frame (downscaled to max_width).

History: a visit is one kind of animal on one camera, from arrival until it's gone; a flock
is one visit with max_at_once. find_visits lists them, activity_summary counts them (by
species, group, camera, local hour or day), visit_media shows a visit's thumbnail, and
monitor_status says which cameras are being watched now. analysis_health says how the detector
kept up (throughput, backlog/lag, and anything dropped on overload).

Notes: the owner stars memorable visits and writes notes on them ("owl grabs a rat #predation").
find_visits(note="owl rat") finds them by their words, from any date: use it first when asked
about a remembered event. One note can cover several visits of the same event (`favorite.with`).

Filters: `since`/`until` take ISO times (local if no zone) or durations ago (15m, 4h, 3d, 2w),
today, yesterday. `taxon` takes a group (jays, crows, doves/pigeons, hawks, owls, woodpeckers;
the songbird subgroups finches, towhees, juncos, sparrows, chickadees, titmice, warblers, wrens,
nuthatches, thrushes; cat, dog, rat, squirrel, rodent, skunk, raccoon, opossum, fox, coyote, person),
a union (songbirds: every subgroup plus the songbirds not sorted finer; night-critters: raccoon,
skunk, opossum), a class (bird, mammal), or a common name. `tag`
picks cameras by role (list_cameras shows tags). Camera names match loosely.

Be honest about absence: every history answer has `coverage`, the share of the time each
camera was actually watched, and `unanalyzed_motion_seconds`, motion the detector skipped
because it was too far behind. "Nothing seen" only means nothing was there if coverage is near
1, nothing went unanalyzed and the camera doesn't look moved; otherwise say which camera wasn't
fully watched. Unnamed "animal" visits a camera's gate judged to be leaves or similar are hidden
and counted in `hidden`; find_visits(include_suppressed=true) lists them with the reason. Swoops
(something big crossing a camera's frame fast, kept as a clip on cameras that turn them on) are hidden
visits labelled "swoop", not identified: find_visits(taxon="swoop") lists them; when asked about hawks,
mention any as possible hawk swoops to look at. A visit with
still_there=true is happening now. Plain "bird" visits couldn't be sorted into a group: when
asked about songbirds, mention them as possibly songbirds too.
