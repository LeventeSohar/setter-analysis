src/setcontact — SetContactDetector (FR-30)

Says when the analysed team's setter touched the second ball, or that he did not. Added 2026-12-14. Every attack-zone feature is measured at the frame it returns (RQ2).

How

The ball falls onto the setter and leaves rising, so on FR-3's image path (frames[].ballPosition, image pixels) the set is a lowest point between a fall and a rise. A pass, a dig or a ball off the block is one too, so a reversal is the set only where the ball is at the setter's hands: close to his box's centre line and near the top of his box. The setter is the analysed-side player FR-10 marked SETTER.

A reversal is a ball position after serve contact (serveContact, FR-29) with no lower point within set.reversal_window_seconds either side, and a fall and a rise of at least set.min_reversal_pixels. It is at the setter's hands within set.max_reach_box_widths of his box's centre line and between set.max_above_box_top box heights above the top of his box and set.max_below_box_top below it, his box taken from the observation nearest the reversal within set.max_frame_offset_seconds. The first reversal at his hands is the set.

What it reports

- A contact: setContact that frame, setterTouched true.
- No reversal at his hands, with the setter seen at every reversal: setterTouched false. A set taken by another player is not a setter contact.
- Unresolved, saying why: no serve contact, not exactly one SETTER, no ball path, a reversal at another analysed player's hands (not the libero's) no more than set.max_short_of_net_metres short of the net with none at the setter's (otherFrame and otherTrack name it: another player set, or the setter is misnamed, which the ball cannot tell apart; added 2026-12-16 after USA - Bulgaria's 0124, 0116, 0136, 0041, 0020 and 0085), or a reversal where the setter was not seen and none at his hands.

Written to the dataset as setContact and setterTouched (schema 0.4.0); an unresolved run clears both.

Measured, 2026-12-14, on the six rotation clips (ground truth from the developer)

rotation_1: no setter contact; FR-30: setter did not touch it (the one reversal, the pass, 4.54 box widths away).
rotation_2: 6 s; FR-30: frame 194 (6.47 s), -0.23 box widths across, -0.04 box heights below his box's top.
rotation_3: 7 s; FR-30: frame 232 (7.73 s), with serve contact set by eye (FR-29 misses this serve).
rotation_4: no setter contact; FR-30: setter did not touch it (2.36 box widths away).
rotation_5: 6 s; FR-30: frame 194 (6.47 s).
rotation_6: 7 s; FR-30: unresolved, because #11's track ends at frame 205 and the reversal is at 213.

At the three sets the ball sits -0.23 to +0.01 box widths across and -0.04 to +0.10 box heights below the top of the setter's box; every other reversal lies 1.33 box widths or more away, or 0.53 box heights or more below the top.

What it deliberately does not do

- Find the ball (FR-3), the serve (FR-29) or the setter (FR-10).
- Say where the set goes or how it was played.
- Join the setter's track across a break; rotation_6 stays unresolved until FR-5 keeps him.

Files

__init__.py     exports the stage and its vocabulary
__main__.py     python -m src.setcontact
detector.py     SetContactDetector, SetContactResult, Reversal, ConfigLike, SetContactError, apply_set_contact
cli.py          main, describe; the composition root

Config

set.min_reversal_pixels        40    fall and rise each side of a reversal; at the sets 81-195 px
set.reversal_window_seconds    0.27  how far either side a reversal is judged
set.max_reach_box_widths       0.75  from the setter box's centre line; sets -0.23 to +0.01, others 1.33+
set.max_above_box_top          0.5   above his box's top
set.max_below_box_top          0.35  below his box's top; sets up to +0.10, others 0.53+
set.max_frame_offset_seconds   0.1   nearest setter observation
set.max_short_of_net_metres    4.2   another player at the ball this near the net makes it unresolved; sets 4.13 m or less, passes 3.44 m or more

All starting values from six clips.

CLI

python -m src.setter served.json --write roles.json
python -m src.detect frames... --dataset roles.json --ball --first-index N --write ball.json
python -m src.setcontact ball.json [--config path] [--output summary.json] [--write set.json]

Prints a JSON summary. Exit 0 when it decided (a contact, or none by the setter), 2 when the file was read and it could not decide, 1 when the file or config would not load or the dataset has no analysed team.
