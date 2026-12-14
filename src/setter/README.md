src/setter — SetterIdentifier (FR-10)

Names the analysed team's setter from where he goes after the serve. Added 2026-12-12 as section 13's stages E and F; rebuilt 2026-12-14 on movement alone.

Why movement alone

Until 2025 the receiving team had to stand in rotation order at the serve, so FR-9 slotted the receivers by the overlap rule and the libero's slot narrowed the setter to two candidates. The FIVB rule changed: the receiving team can no longer commit a positional fault. On rally_0011 (VNL 2026) the back-row setter, #11, stands at the net at the serve, nearer it than every front-row player. Slots read from receivers no longer mean anything, so this stage reads none (decided by the developer 2026-12-14).

How

After serve contact (serveContact, FR-29) the setter goes to the setting zone (CourtModel.setting_zone_centre) and stays near it until he sets. Every analysed-side track except the libero's that is seen in at least setter.min_seen_fraction of the frames in the setter.convergence_window_seconds after contact is a candidate. Candidates are ranked by their median distance to the setting zone over that window, which a jump or a bad frame cannot move. The first is the setter when it leads its nearest rival by setter.ambiguity_margin.

A rival must be seen in at least one frame of the window together with the first (added 2026-12-14). FR-5 splits one player into tracks one after another: on rotation_3 #11 is track 13 until frame 165 and track 18 from 166, both near the zone, and ranked as rivals they made the lead 0.19 m. Two tracks that never share a frame may be one player; two that do are two. Candidates skipped this way are named in the note and given UNKNOWN; with no rival at all the result is unresolved.

Unresolved, naming every candidate, without a serve contact, when the contact frame is not in the clip, with fewer than two candidates, with no candidate sharing a frame with the first, or when the lead is under the margin.

Confidence is how far the lead cleared the margin, as a fraction of it, capped at 1.

Roles: the setter SETTER, every other analysed-side track but the libero UNKNOWN. No rotation and no other role is derived: without slots there is nothing to derive them from.

Measured, 2026-12-14

The clips are now named by rotation (CONTEXT.md section 1): rally_0001 is rotation_2, rally_0011 rotation_6. rotation_1 (contact 129 by eye): #11 (track 19) 1.67 m, lead 1.84 m. rotation_3 (contact 139 by eye): #11 (track 18) 1.76 m, track 13 (#11 earlier) skipped, lead 4.02 m over track 10. rotation_5 (contact 126 by eye): #11 (track 23) 1.70 m, lead 1.58 m.

rally_0001, contact frame 131, window 132-176: #11 (track 5) median 1.73 m, seen in 44 of 45 frames; next track 4 at 6.72 m. Lead 4.99 m, confidence 1.0.

rally_0011, contact frame 138, window 139-183: #11 (track 6) median 2.07 m, seen in 43 of 45; next track 13 (#17, at the net on the right) at 3.13 m. Lead 1.06 m, confidence 1.0.

What it deliberately does not do

- Find the rotation or the roles other than the setter's. Open since the rule change.
- Use FR-9's slots. FR-9 and the serve-receive fixture are kept for footage from before 2025.
- Detect the set itself. That needs the set contact moment, which nothing finds yet.

Files

__init__.py     exports the stage and its vocabulary
__main__.py     python -m src.setter
identifier.py   SetterIdentifier, SetterResult, Candidate, ConfigLike, SetterError, apply_roles
cli.py          main, describe; the composition root

Config

setter.convergence_window_seconds  1.5   seconds after serve contact the medians are taken over
setter.ambiguity_margin            0.5   metres the nearest candidate must lead the next by
setter.min_seen_fraction           0.33  share of the window's frames a track must be seen in to be a candidate

All starting values from two clips.

CLI

python -m src.serve dataset.json --write served.json
python -m src.setter served.json [--config path] [--output summary.json] [--write roles.json]

Prints a JSON summary. Exit 0 when the setter was named, 2 when the file was read and it could not be, 1 when the file or config would not load or the dataset has no analysed team. With --write the analysed side's roles are written: SETTER and UNKNOWN, or all UNKNOWN when unresolved.
