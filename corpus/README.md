corpus — the clip corpus and its labels

The footage is not in git: video cannot be diffed and would stay in the history for good. It lives under data/ (gitignored). This folder holds everything about it that is small and reviewable: which clips exist, the checksum that proves a file on disk is the one labelled, and the labels. First target: 100 clips. Created 2026-12-14.

Layout

data/matches/<match_id>/clips/rally_<NNNN>.mp4    one rally per file, cut by the developer
data/derived/<match_id>/rally_<NNNN>/             anything the pipeline makes from a clip; deletable
corpus/matches.csv                                one row per match
corpus/clips.csv                                  one row per clip, with its labels

A clip's identity is <match_id>/rally_<NNNN> and never changes. Everything else about it, the rotation included, is a label in clips.csv, so a corrected label never means renaming a file.

matches.csv

match_id            short, lowercase, hyphenated: <team>-<team>-<competition><year>, e.g. usa-bra-vnl2026
competition         e.g. VNL 2026
team_a, team_b      the two teams; which is near changes between sets, so it is per clip (near_team)
jersey_a, jersey_b  each team's jersey colour, in words
libero_a, libero_b  each team's libero shirt colour
camera              where the broadcast camera stands
fps, resolution     of the clips
source              the full game the clips were cut from
notes               anything match-wide (a different board, venue, camera height)

clips.csv

clip_id             <match_id>/rally_<NNNN>
match_id            the match it was cut from
rally               rally number within the match
file                path under data/
sha256              checksum of the file; a clip whose file no longer matches is not the clip that was labelled
first_frame         first frame of the rally inside the clip (a cut clip often starts with a few frames of the previous rally)
last_frame          last frame of the rally inside the clip
usable              yes, or no with the reason in notes; empty until checked
near_team           the team on the near side in this clip: the analysed, receiving team. Teams swap ends between sets
rotation            1-6: the near team's setter's slot at the serve
setter_number       jersey number of the near team's setter
set_time_s          when the setter touches the second ball, in whole seconds from the clip's start; "none" when he does not touch it
set_direction       LEFT, MIDDLE or RIGHT from the attacking team's view: where the set goes; empty until labelled
labelled_by         who gave the labels
labelled_on         date
notes               free text
proposed            written by tools/run_corpus.py, never by hand: "no: <reason>" when a stage found the clip outside the fixed constraints (so far FR-29: the near team serves), empty otherwise; it follows the latest run. A proposal only: set usable to no to approve it, since the runner skips a clip on usable alone
proposed_direction  written by tools/run_corpus.py, never by hand: FR-31's attack zone, LEFT, MIDDLE or RIGHT, where it found the attack after the set, empty otherwise; it follows the latest run. A proposal only: copy it into set_direction to approve it (decided 2026-12-15)

Which clips are eligible

These come from the fixed constraints in CONTEXT.md section 1 and from what the pipeline has been measured to handle:

- One rally per clip, from the same end-camera broadcast view: fixed camera behind one baseline, both halves in frame, no replays.
- The far team serves and the near team receives. The near team is the analysed team.
- Colour, for team separation (FR-5, FR-8). Neither stage knows any team's jersey: each clip's team colours are learnt from where the players stand. What matters:
  - The two teams' jerseys must differ in hue, not only in brightness. The colour measure ignores lightness on purpose, so white against black, or white against grey, look alike to it.
  - The two team colours should be well apart: USA (red) and Brazil (yellow) measure 44-50 apart, enough for the 25 reach FR-8 uses. Close hues, such as red and orange, or two blues, will make tracks swap and teams blur.
  - The near team's libero must wear a third hue, different from both jerseys (#22's blue here): FR-8 finds the libero by colour, and FR-10 excludes him from the setter candidates.
  - Japan - Oman breaks this one: Japan plays in white with a black libero, and both are neutral to the colour measure. When Japan is near, FR-8 gives the libero Japan's team and FR-10 counts him as a setter candidate. Those clips are kept and noted.
- Balance: about equal clips per rotation, and per set direction where possible.

Known failures, kept as clips rather than dropped: a server who serves from about 4 m back behind the board (FR-29, rally_0020); a setter whose track ends before the set (FR-30, rally_0011). They are noted in clips.csv.

Adding clips

1. Copy the cut clips, filenames unchanged (..._rally_<NNNN>.mp4), into data/inbox/<folder>/; add the match to matches.csv if it is new.
2. python -m tools.import_clips data/inbox/<folder> --match <match_id>
   It moves each clip to data/matches/<match_id>/clips/rally_<NNNN>.mp4, records its checksum and the rally's frames inside it (from the cuts at its start and end), skips a clip already in the corpus with the same checksum, and stops on a rally number already used by a different file. The labels are left empty.
3. Fill the labels in clips.csv: near_team, rotation, setter_number, set_time_s, set_direction, labelled_by, labelled_on.
4. A checker that validates both files (every file present, every checksum matching, every label a legal value) is the next task; until then, check by eye.
