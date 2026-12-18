src/attack — AttackDetector (FR-31)

Finds where the set went: the frame the ball reaches an attacker's hands, which track he is, and his attack zone, LEFT, MIDDLE or RIGHT from the attacking team's view. Added 2026-12-15 to label the corpus: tools/run_corpus.py proposes the zone in clips.csv's proposed_direction column, and the developer approves it by copying it into set_direction. Writes attackContact, attackTrack and attackZone (schema 0.5.0).

How it finds the attacker

The ball leaves the setter rising, turns, and falls into the attacker's hands. Before the apex it passes over players near the setter, a middle running a quick among them, so only frames from the apex on count. Along FR-3's path after FR-30's set contact, positions within attack.max_ball_gap_seconds are one flight; the apex is the highest point the ball later falls attack.min_apex_drop_pixels below (on a quick set the spike itself confirms it), restarting at a gap. From the apex on, the first frame where the ball lies within reach of an analysed-side player's box — attack.max_reach_box_widths across, attack.max_above_box_top above the top to attack.max_below_box_top below it — names the attacker; the setter and the libero are never candidates. A player whose projected feet lie more than attack.max_short_of_net_metres short of the net is set aside: he stands in the back court under a ball at the net, which the image cannot tell apart, while an airborne attacker's feet project past the net. The search ends attack.window_seconds after the set, or once the ball falls attack.max_fall_pixels below the apex.

The zone is the attacker's court x through CourtModel.zone_of, not the ball's: the ball is about 3 m up, off the plane the homography maps.

Measured 2026-12-15

On the 18 USA - Brazil clips where FR-30 found a set, each checked by eye: 15 attacks found, 14 in the right zone and one (rally_0101) on the LEFT/MIDDLE line. Nothing on 3: rally_0001 (the attacker's track has no team from FR-8), 0085 (a back-court player set aside, the only one) and 0127 (the only player in reach is one across the net FR-8 gave our team, past the fall limit). The apex rule matters: without it the first player in reach is often one next to the setter (0028, 0029, 0034, 0101 and others). The ball alone does not show the hit: detection jitter changes its velocity by 20-40 px per frame squared mid-flight.

What it deliberately does not do

- Find the set (FR-30), the ball (FR-3) or the setter (FR-10). With no setter contact there is nothing to follow.
- Correct the airborne attacker's position. His feet project away from the camera and sideways from its line by about an eighth, so a hitter 0.4 m inside a zone boundary can read across it. The camera recovery that would correct it is not in the repo.
- Judge the attack, or classify a setter's own attack on the second ball.
- Compute a confidence: the decision is a containment, the margins are in the notes.

Files

__init__.py     exports the stage and its vocabulary
__main__.py     python -m src.attack
detector.py     AttackDetector, AttackResult, ConfigLike, AttackError, apply_attack
cli.py          main, describe; the composition root

Config

attack.window_seconds            1.5   search ends this long after the set; attacks came 0.43-1.20 s after
attack.max_ball_gap_seconds      0.17  ball positions further apart start a new flight
attack.min_apex_drop_pixels      30.0  fall below the highest point that makes it the apex
attack.max_fall_pixels           150.0 no attack once the ball fell this far below the apex
attack.max_reach_box_widths      0.75  ball within this of the box's centre line
attack.max_above_box_top         0.5   ...no more than this many box heights above its top
attack.max_below_box_top         0.35  ...or below it
attack.max_short_of_net_metres   1.0   feet no further than this short of the net

CLI

python -m src.attack dataset.json [--config path] [--output summary.json] [--write attacked.json]

Prints a JSON summary. Exit 0 when an attack was found, 2 when the file was read and none was, 1 when the file or config would not load or the dataset has no analysed team. With --write, an unresolved run clears all three fields.
