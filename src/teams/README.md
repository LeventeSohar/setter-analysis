src/teams — TeamSeparator (FR-8)

Says, for each of FR-5's tracks, which team's jersey it wears, and which of the analysed team's tracks are the libero. Section 13's stage B. Added 2026-12-11.

Colour arrives through the data

FR-5 already measures every detection's torso colour (src/track/appearance.py) to refuse cross-team matches, and every observation it writes carries that colour. So this stage reads no pixels, needs no OpenCV and has no seam. A track's colour is the per-axis median of its observations' colours, so readings through an overlapping body do not move it.

Why the team colours are anchored by court position

The near colour is the per-axis median of every observation in the tracks whose median position lies in the near half, and the far colour likewise. Pooling observations weights each track by how long it was seen, so the players on court all rally outvote a ball retriever seen for a second. The near team is the analysed team, because only the far team serves (CONTEXT.md section 6); nothing about it is configured.

Why one radius does three jobs

A track wears a team's colour when its colour lies within teams.max_colour_distance of it. It also wears that team's colour, more saturated, when its colour lies past one team's colour on the side away from the other and within the same radius of the line through the two (reason PAST_TEAM_COLOUR, added 2026-12-14): on rally_0011 the near team's tracks spread along a* from 12 to 62, and #24 reads (62, 13), 26 from the near colour, 69 from the far and 11.8 off the line; no other track on either clip lies past a team. A track that is neither is one of three things, told apart by where its colour lies:

- a blend, within the same radius of the line between the two team colours. A torso crop through an opposing body at the net mixes the jerseys and lands on that line;
- the libero, off that line, on the near side, and within reach of the libero colour — the pooled median of every such near-side track;
- anything else: officials, the far team's libero, a floor wiper.

A blend is never a libero candidate, so a clip with no libero on court reports none instead of naming a contaminated fragment. The search is confined to the near side because the far team's libero reads 21 from ours on rally_0001, inside the radius.

Why a team colour on the other side is refused

A track wearing one team's colour whose median position lies in the other half gets no team. A player cannot spend half a track across the net, and a jump displaces the projected feet for a few frames, which the median ignores. This was a note in the first version; on rally_0001 every one of the three tracks it named was wrong when looked at — USA #1 lunging and the floor wiper crouching, their box-relative torso band reading the beige floor as Brazil's yellow — so it became a refusal.

Confidence

The smallest of: separation (the team colours' gap over twice the radius, capped at 1, below which the two reaches overlap); coverage (the share of near-side observations, in tracks long enough to judge, given a team); and, when a libero is found, libero clarity (its colour's distance from the line between the teams over twice the radius, capped at 1).

Input

Tracks through the TrackLike Protocol: track_id, and observations each with frame_index, court_position and appearance. FR-5's Track satisfies it structurally, with no import (NFR-R6). The CLI reads a tracks file, written by tools/track_players.py --tracks, because the dataset schema has nowhere to put a colour.

Output

A TeamResult: one TrackTeam per track — its colour, the side its median position lies on, its team (NEAR, FAR or None), whether it is the libero, and a Reason — plus the near, far and libero colours, the three confidence parts, the confidence and notes. A libero track has team NEAR and is_libero true, as the dataset records a player with role LIBERO.

Measured on rally_0001, 2026-12-11

Run on FR-5's 66 tracks from all 452 frames. Team colours (37, 11) and (-5, 37), 49.4 apart. Radius swept from 20 to 35:

- at 20, three long USA tracks (1, 9, 21; 374 observations) read 22 to 24 from the near colour and go unassigned;
- at 25, every long USA track is assigned and the net blends (15, 28) are not;
- at 27.5, the blends are given a team.

At 25: 22 near tracks, 23 far, the libero on tracks 2, 25, 46 and 62 at colour (7, -22), 4 blends, 6 with no team colour, 3 refused as side conflicts, 4 too short. Separation 0.988, coverage 0.910, libero clarity 0.877, confidence 0.877.

Checked by eye on crops from the real frames, every verdict: the four libero tracks are all #22 in blue; all 23 far tracks are Brazil players by majority; 21 of 22 near tracks are USA players. The exception is track 56, the orange-shirted floor wiper, whose blurred shirt over the floor reads (27, 20), 13 from the near colour — no radius separates it. Brazil's libero (#15, black) is correctly given no team. The blends 15 and 28 are genuinely mixed FR-5 tracks, holding players of both teams.

What it deliberately does not do

- Join fragments into players. FR-5 fragments tracks mid-rally and this stage works per track; rejoining needs jersey numbers (stage G) or pose.
- Find serve contact or assign slots (FR-9, stages C and D). The "nobody behind the near baseline at serve contact" check waits for stage C.
- Identify the far team's libero. Only the near team is analysed.
- Tell a non-player in a red-like shirt from a player. Colour cannot; track 56, the floor wiper, is the case. Irrelevant by decision: wipers come on only after the rally is over.
- Guard the libero against a stranger seen longer than it. The libero colour is the majority off-line colour on the near side, accepted by decision.
- Name the setter (FR-10) or read numbers (stage G).

Files

__init__.py     exports the stage and its vocabulary
__main__.py     python -m src.teams
separator.py    TeamSeparator, TeamResult, TrackTeam, Reason, TrackLike, ObservationLike, ConfigLike, TeamError
cli.py          main, describe, read_tracks; the composition root

Config

teams.max_colour_distance     25.0  reach of a team, the blend line and the libero colour, CIELAB (a*, b*)
teams.min_track_observations  10    tracks shorter than this are not judged; starting value, one clip

CLI

python -m src.teams tracks.json [--config path]

Prints a JSON summary. Exit 0 when both team colours were established, 2 when the file was read and they were not, 1 when the file or the config would not load.
