src/serve — ServeDetector (FR-29)

Finds the frame of serve contact from the server's jump, or, when no jump is found, from the ball's flight (2026-12-15). Added 2026-12-12. Writes Dataset.serve_contact (schema 0.3.0) so FR-10 can time the setter's run from the serve: a back-row setter starts for the setting position at the serve, and FR-10's window used to start at the formation's first frame, which on rally_0001 is 4.3 s before the serve.

Why the server's body and not the ball

FR-3 is deferred: YOLO finds zero to one ball per frame. The receivers' reaction cannot time it either: on rally_0001 their frame-to-frame speeds spike to 3-12 m/s before the serve, as tracks fragment. The server's jump is large, brief and his alone.

The jump, in box heights

A player off the floor is off the plane the homography maps, so his projected court position jumps metres backwards and cannot show the jump. His box can: the foot edge rises in the image. An observation's rise is how far its foot edge sits above the lowest foot edge the track showed in the preceding serve.standing_window_seconds, over that standing box's height — the depth-invariant unit FR-5 uses for one player compared with himself. A jump is two or more consecutive observations rising more than serve.min_jump_box_heights, taken off from a standing observation behind the serving side's baseline (CourtModel.is_behind_baseline), so a spiker's jump at the net is never a serve.

Contact is the observation in the jump whose box top — the raised hand — is highest.

The serving side is the one not analysed: only the far team serves in these clips. FR-2 keeps the server through his jump because of detector.far_margin_metres; with the old 2 m margin his airborne feet projected outside it and he was dropped.

Which jump is the serve (2026-12-14)

A server's routine has jumps of its own: he hops and bounces the ball well behind the baseline, then steps up and serves from just behind it. On five clips the serve took off 0.2-1.3 m behind the baseline and every routine jump 2.7-5.3 m behind (CourtModel.distance_behind_baseline). So a jump is a serve candidate only when it takes off within serve.max_take_off_metres of the baseline. Candidates closer in time than serve.max_jump_gap_seconds, end to start, form a group, and the serve is the last jump of the first group: a run-up hop came 0.17 s before the serve on rotation_5, while the far team plays again only 1.8 s or more after it.

On the six rotation clips, by eye: rotation_1 127 (eye 129), rotation_2 131 (130-131), rotation_4 166 (165-166), rotation_5 125 (126, the run-up hop at 117-119 set aside), rotation_6 138 (139). rotation_3 is unresolved: its only jump is a hop 4.9 m back, and the real serve at about 139 is not seen as a jump.

When the analysed team serves (2026-12-15)

Section 1 says only the far team serves; about half the corpus breaks it. Before looking for a jump the stage asks whether an analysed-side track stood cut off by the frame's bottom edge (box ending within serve.frame_edge_tolerance_pixels of the bottom row) — the near team's server waiting behind his baseline, out of the picture — for serve.min_near_server_seconds in one run of its observations, starting within serve.near_server_window_seconds of the first frame. If so: unresolved, serving side NEAR, a note naming the track and frames. On 48 clips labelled by eye it flagged 28 of 29 near serves (the miss is a server YOLO found in one frame) and none of 19 far ones.

When no jump is found: the ball (2026-12-15)

A server FR-2 dropped (under detector.min_box_height_pixels, or under detector.confidence) or FR-5 lost shows no jump: 30 of 64 USA - Brazil clips. The stage then reads FR-3's frames[].ballPosition, so FR-3 runs first. Positions no more than serve.max_ball_gap_seconds apart are one flight. Along it the ball's highest point so far is the apex; once the ball falls serve.min_ball_drop_pixels below it, the apex is a candidate. It is the serve when an observation behind the serving baseline, within serve.ball_server_window_seconds up to the apex, has its box top at least serve.min_ball_above_head_box_heights of its height below the ball: the ball above the head of the player waiting behind the back line. A rejected candidate restarts the apex; the first accepted is the contact.

Measured on 13 USA - Brazil serves labelled by eye: all 13 within 10 frames (the apex 1-6 frames before the hand, usually). On the 34 clips where the jump is found the two agree within 10 frames on 30; on 22, 25 and 29 the ball is right by eye and the jump wrong. Of 28 new serves on USA - Brazil, 25 are right by eye; 3 are a later rally ball taken when the serve's flight was missed (rally_0033, 0059, 0122). Japan - Oman: nothing found; its ball is rarely detected near the serve.

What it reports

A candidate: resolved, confidence how far the chosen jump's highest rise cleared the threshold as a fraction of it, capped at 1, with notes naming the jumps set aside as routine, run-up or rally. None: unresolved — a standing float serve (not handled, by decision) or a server that was not detected or tracked, which look the same.

What it deliberately does not do

- Find the ball. It reads FR-3's positions, and only when no jump is found; where both exist the jump wins, so serves found before 2026-12-15 do not move.
- Handle a standing float serve. Reports unresolved.
- Classify the serve or its target.
- Analyse a clip where the near team serves. It is recognised and reported unresolved; such clips are outside section 1.
- Re-anchor FR-10's convergence window at the contact. That is FR-10's change.

Files

__init__.py     exports the stage and its vocabulary
__main__.py     python -m src.serve
detector.py     ServeDetector, ServeResult, Jump, ConfigLike, ServeError, apply_serve
cli.py          main, describe; the composition root

Config

serve.min_jump_box_heights     0.15  rise that counts as off the floor; starting value, one clip
serve.standing_window_seconds  1.0   look-back for where he last stood; starting value, one clip
serve.max_take_off_metres      2.0   furthest take-off behind the baseline for a serve candidate
serve.max_jump_gap_seconds     1.0   largest gap within one group of candidate jumps
serve.frame_edge_tolerance_pixels 3.0  a box ending this close to the bottom row is cut off
serve.min_near_server_seconds  0.33  shortest run cut off at the bottom that is the analysed team's server
serve.near_server_window_seconds 6.0 that run starts within this of the first frame
serve.max_ball_gap_seconds     0.17  ball positions further apart start a new flight
serve.min_ball_drop_pixels     60.0  fall below the apex that makes it a candidate
serve.ball_server_window_seconds 1.0 look-back for a player behind the baseline under the apex
serve.min_ball_above_head_box_heights 0.25 ball above that player's box top, in his box heights
detector.far_margin_metres     8.0   FR-2's; keeps the server through his jump

CLI

python -m src.serve dataset.json [--config path] [--output summary.json] [--write served.json]

Prints a JSON summary. Exit 0 when serve contact was found, 2 when the file was read and it could not be, 1 when the file or config would not load or the dataset has no analysed team. With --write, an unresolved run clears serveContact.
