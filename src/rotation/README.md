src/rotation — RotationClassifier (FR-9)

Assigns each of the analysed team's six players on court to a rotation slot 1-6, from the serve-receive formation. Section 13's stages C and D. It does not name the setter: in 5-1 the rotation is the setter's slot, so that is FR-10's.

Written 2026-11-24 with a fixed opening window and a rank split of the rows; extended 2026-12-11 with stage C's window and stage D's overlap-rule assignment. This README was written with the extension.

Stage C: the serve-receive window

The overlap rule applies at serve contact, and the formation is held until then. So the stage takes the earliest window of rotation.reference_window_frames frames in which exactly six analysed tracks — the libero included — are present and every one is slower than rotation.max_stationary_speed_metres_per_second. A track's speed is the distance between the median positions of its first and second half of observations in the window, over the time between their median timestamps, so one bad frame cannot make a still player move. Each track's position is its per-axis median over the window.

Why not a fixed opening window: a clip that starts while players walk into formation, or where one player's track breaks and restarts, has no six still tracks at its start. On rally_0001 the six near tracks move at most 0.38 m/s over 30-frame windows from frame 0 to 60; the pass begins at frame 65-70 at 0.63 m/s.

Stage D: slots from the overlap rule

The rule is pairwise: each front-row player is nearer the net than the back-row player behind him (4 than 5, 3 than 6, 2 than 1), and each row stands in slot order from the team's left. At serve receive a front-row outside hitter stands deep to pass, so splitting the rows by rank — what this stage did before — puts players in the wrong row with nothing failing; measured on the serve-receive fixture, it misplaces two of six.

All 720 assignments are scored. An assignment's score is its smallest margin over the seven constraints, each divided by its threshold: rotation.min_row_margin for depth, rotation.min_slot_margin for lateral order. Negative breaks the rule. The best wins.

Why the runner-up is reported

The overlap rule does not always pin a formation down. On rally_0001 two labellings are legal: #1 and #8 stand within centimetres of each other in depth and can swap between slots 3 and 5. The result carries the runner-up assignment and disputed_slots(), and confidence is the smaller of the best score and its lead over the runner-up, each clipped to [0, 1].

Input

A dataset file with an analysed team and players carrying a team. tools/track_players.py --dataset writes one from FR-5's tracks and FR-8's verdicts, schema 0.2.0 unchanged: the libero's tracks carry role LIBERO.

Output

A RotationResult: slots (track id to slot), the window's first and last frame, score, runner_up and runner_up_score, confidence, notes. Six players or nothing: fewer than six analysed tracks, or no window holding exactly six still ones, reports unresolved with a note. A dataset with no analysed team raises RotationError: that is wiring.

Measured on rally_0001, 2026-12-11

From the dataset the tool wrote from all 452 frames: window frames 0-29, fastest track 0.21 m/s. Slot 1 the libero (#22), 2 #11 at the net on the right, 3 #1, 4 #24, 5 #8, 6 #17. Score 0.91; runner-up 0.51, swapping slots 3 and 5; confidence 0.40. Drawn on frame 15: the six boxes are the six USA players on court, and the setter (#11) sits at the net in slot 2.

What it deliberately does not do

- Name the setter or roles (FR-10, stages E and F).
- Find serve contact from the ball (FR-3 is deferred). The earliest still window stands in for it.
- Resolve a disputed pair. It reports it, and --write leaves those slots empty.
- Rejoin fragments: a player whose track breaks inside every window leaves no window of six.

Files

__init__.py     exports the stage and its vocabulary
__main__.py     python -m src.rotation
classifier.py   RotationClassifier, RotationResult, ServeReceiveWindow, ConfigLike, RotationError
cli.py          main, describe; the composition root

Config

rotation.reference_window_frames                 30    window length in frames
rotation.min_track_observations                  1     observations in a window for a track to be present
rotation.min_row_margin                          1.0   depth margin for full confidence, metres
rotation.min_slot_margin                         0.75  lateral margin for full confidence, metres
rotation.max_stationary_speed_metres_per_second  0.5   starting value, one clip

CLI

python -m src.rotation dataset.json [--config path] [--output summary.json] [--write slotted.json]

--write writes the dataset back with players[].slot filled in for FR-10 (apply_slots). When the runner-up comes within one full margin of the best (its lead under 1, where the stage notes it), a track in a slot it fills differently gets no slot and role UNKNOWN, so a coin-flip slot is never written as a fact. A runner-up further behind disputes nothing; legality is not the test, since a labelling at exactly zero margin is legal and every fixture runner-up is one. The libero keeps its role; every other analysed track's role is cleared, because roles are FR-10's and new slots make them stale.

Prints a JSON summary. Exit 0 when the slots were assigned, 2 when the file was read and they could not be, 1 when the file or config would not load or the dataset has no analysed team.
