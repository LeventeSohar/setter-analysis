src/track — PlayerTracker (FR-5)

Joins FR-2's per-frame detections into tracks: one identity per player, held from frame to frame, each observation keeping the court position FR-2 computed. Section 13's stage A.

Rebuilt 2026-12-10. An earlier version was recorded in CONTEXT.md as done but was never in the working copy or in git history; this one follows the decisions that record kept.

Why association is in box heights, not metres

Every comparison between players is made in court metres, and the observations carry metres for that. Matching a player to himself one frame later is a different operation. A player who leaves the floor is off the plane the homography maps, so a jump throws his projected feet metres up the court in a fraction of a second. Box heights survive it: box height and pixel displacement both scale as one over distance from the camera, so a displacement divided by box height means the same thing at both ends of the court, and a jump measured in it is about the size of a few frames of running.

Why matching is against a prediction

Box heights fix a jump's size but not its direction, and this camera compresses depth several times against lateral, so a jumper's box rises toward a teammate standing metres up the court. Each track is matched against where its own recent motion puts it — constant velocity of the box centre, clamped to the gate — so a player rising and a player standing are told apart by what they are doing.

Why the assignment is optimal

Greedy takes the cheapest pair first. Two players crossing produce frames where the cheapest single pair is the wrong one, and the swap is silent. assignment.py is a pure-Python Hungarian solver; at a dozen players a frame its cost is nothing. It takes finite costs only: a forbidden pair costs more than every legal pair together and is discarded from the answer, because a sentinel infinity makes every matching tie when none is legal.

Why colour refuses a match, and never prices one

Motion alone swaps identities where near and far players overlap at the net: their boxes coincide in the image while their feet are metres apart. On rally_0001, with no colour check, 7 of 31 tracks held three or more clearly-red and three or more clearly-yellow torso readings. So every detection carries its torso colour, and each track keeps a reference colour: the per-axis median of every colour it was matched with, over the whole track, so a run of contaminated readings cannot walk it toward the other team. A pair further than track.max_colour_distance from the reference is forbidden, exactly like one out of motion reach. The cost stays motion alone, because a weight trading box heights against colour units would be a threshold with nothing measured behind it.

A gate fails the right way. A colour read through an overlapping body refuses a genuine match, which leaves a gap and possibly a new track: a visible fragment where a swap is silent.

appearance.py is the cv2 seam: TorsoColour reads the median CIELAB (a*, b*) over a torso crop, a band of rows across the middle of the box and narrower than it. Lightness is left out, because shadow changes it and the jersey does not. cv2 and numpy are imported inside measure, so the crop's config validation is tested without OpenCV. The tracker itself never opens a frame; the composition root measures the colour and hands it in.

Input

FR-2's detections through the DetectionLike Protocol — frame_index, box, court_position, appearance. FR-2's Detection supplies the first three with no conversion and no import (NFR-R6); appearance is measured by the composition root from the frame FR-2 detected in. And a mapping from every frame index to its timestamp. The frames come from the timestamps, not the detections: a frame where nobody was found is evidence about the tracks expected in it. Timestamps rather than a frame rate keep the stage right on variable-frame-rate footage.

Output

A TrackingResult: the confirmed Tracks, counts of discarded tentative tracks and their observations, empty frames and stale closures, the worst and median match margin, a confidence, and notes.

A match's margin is how clearly it beat its nearest competitor — another detection the track could have taken, or another track that could have taken the detection — as a fraction of the gate, capped at 1. A player with nothing in reach scores a full 1, not zero: there was genuinely nothing to confuse him with. Confidence is the worst margin, the smallest of its parts. Both worst and median are reported, because one close pass in a long clip and ambiguity throughout look identical in a single number.

Track.reference_position(start, end) is the per-axis median court position over a frame window, which is what FR-9 and section 13's stage C use.

Per frame

1. Close every track unseen for longer than track.max_missing_seconds. Before matching, not after: the gate grows with time unseen, so a track left open across a long gap is allowed a step several box heights wide and adopts a stranger.
2. Predict each live track's box centre.
3. A pair is legal when the detection is within track.max_speed_box_heights_per_second times the elapsed time of where the track was last seen, and its colour within track.max_colour_distance of the track's reference. Its cost is the distance from the prediction, in box heights. Pairs within reach but refused on colour are counted.
4. Solve the assignment and drop forbidden pairs.
5. Every unmatched detection opens a tentative track, confirmed at track.min_confirm_observations observations. A tentative track that never gets there is discarded as noise and counted.

6. Continuations (FR-2's boxes cut off by a board behind the far baseline) are offered next, only to tracks this frame's detections left unmatched and whose last detection stood behind the far baseline, through the same gates and assignment. One left over is dropped: a continuation never starts a track and never confirms one, its colour stays out of the reference, and a track closes track.max_missing_seconds after its last detection, so continuations cannot keep it alive. Without those two rules, on rally_0011 38 tracks took 5263 continuations, the libero's 302 of them from a seated spectator, and FR-8's far colour moved from (-5, 31) to (-1, -5). With them, 24 are taken and 131 of 133 tracks are unchanged.

What it deliberately does not do

- Assign teams or sides, or find the libero. That is FR-8, which can cluster the same colours FR-5 only compares.
- Re-identify across a death. A reappearance after max_missing_seconds is a new identity. Colour could relink the two only within a team, and five players share a jersey.
- Fill a gap. An interpolated observation cannot be told from a real one.
- Correct a jumping player's court position. The observation keeps what FR-2 projected, so the jump stays visible in the data. That correction is CONTEXT.md section 7's airborne item.
- Act on its own confidence. Exit 0 means a track survived, not that the tracks are trustworthy. That decision belongs to the runner (FR-21).

Measured on rally_0001, all 452 consecutive frames

FR-2 kept 7 to 14 people per frame, 4515 in all. Across 4333 unambiguous frame-to-frame steps a box centre moved a median 0.23 box heights per second, 2.77 at p99 and 7.01 at most; the gate is 8.0. The nearest other person is under 0.198 box heights away in 5% of cases, smaller than the 0.267 per-frame gate, so the gate cannot separate close players alone and the assignment has to.

Two findings from that run:

- The clip contains a cut. Frame 421 is the next rally — the score goes from 0-0 to 1-0 and the players are back in formation — from the same static camera, which is why phase correlation called the camera static. Every track breaks there, correctly: the implied speeds are 10 to 40 box heights per second.
- Identities swapped in the cluster at the net before the colour gate. Near and far players overlap in the image during an attack, and a track (verified by eye, frame 201) moved from a far-side Brazil player to a near-side USA blocker. Box height does not separate them, because YOLO clips a jumper's box by up to 30% in a single frame. Jersey colour does: the team medians are 50 apart in (a*, b*), near (38, 11) and far (-5, 37), and a player's own serve-receive colour lies 14 from his reference at p95.

The colour gate, swept from 15 to 40: at 20, no track holds three or more clearly-red and three or more clearly-yellow readings (no gate 7, at 25 still 2), and the frame-201 swap is gone by eye. The cost is fragmentation, 66 tracks against 31, all of it after frame 120: the serve-receive formation keeps the same near tracks with or without the gate. A USA attacker at the net goes through three ids in ten frames. Swaps within a team are untouched; colour cannot see them.

CLI

    python -m src.track detections.json [--config path]

Reads a detections file, prints a summary as JSON. Exit 0 when a track was confirmed, 2 when none was, 1 when the file or the config would not load. The dataset schema cannot yet hold untracked observations (trackId is required), so the input is a plain detections file:

    {"frames": [{"index": 0, "timestamp": 0.0}, ...],
     "detections": [{"frameIndex": 0, "box": {...}, "courtPosition": {...}}, ...]}

tools/track_players.py writes one from consecutive frames, calibrating with FR-4 and FR-6/7 and detecting with FR-2, and with --overlay draws every track onto a grid of frames.

Config

track.max_speed_box_heights_per_second, track.min_confirm_observations, track.max_missing_seconds, track.max_colour_distance; and for TorsoColour, track.torso_top_fraction, track.torso_bottom_fraction, track.torso_width_fraction. All read and validated when the stage or the seam is built. Starting values from one clip; see config/default.yaml for the measurements behind each.

Files

tracker.py      PlayerTracker, Track, TrackedObservation, TrackingResult, DetectionLike, ConfigLike, TrackError
assignment.py   solve_assignment — Hungarian, pure Python
appearance.py   TorsoColour — the cv2 seam that reads a torso's colour
cli.py          main, describe, read_detections; the composition root
