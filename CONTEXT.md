# CONTEXT.md

Committed at the repository root. Claude Code imports it from `CLAUDE.md`, so it
is in context from the first turn of every session; in a chat, paste it at the
top. It is the only thing the assistant knows about the repo. If it is out of
date, the code you get back will be wrong — update it at the end of every module
chat (see section 9).

**Schema version:** 0.3.0 · **Last updated:** 2026-12-14

> **Verified 2026-12-11 against commit `cc032a2` on `origin/main`**, by running
> the suite with and without OpenCV and collecting every test file. Every count
> below is copied from pytest's output and every measurement from a run on the
> reference footage. The 2026-12-10 revision recorded FR-5 as done when it did
> not exist on disk; it was rebuilt that day, which is the fourth audit in
> section 10.
>
> **Since then, committed and pushed as `42a7eab` by the developer on
> 2026-12-14, without the `Co-Authored-By` trailer (section 7):** FR-9's
> serve-receive extension — `src/rotation/` rewritten, `tests/test_rotation.py`
> rewritten, one new config key, `tools/track_players.py --dataset` — and FR-10:
> `src/setter/`, `tests/test_setter.py`, the lineup and setting-zone rules moved
> onto `CourtModel`, `--write` on FR-9's CLI, two new config keys and one set.
> Then FR-29, serve contact from the server's jump: `src/serve/`,
> `tests/test_serve.py`, schema 0.3.0, `detector.far_margin_metres` on FR-2,
> two `serve.*` keys, and FR-10's back-row runner veto. This used to say all of it
> was uncommitted. Then `1c3ae61`, 2026-12-14, also without the trailer: the
> veto's own key, FR-4's labelling fixes for rally_0011, the split-sample
> refusal and FR-4's key validation. **Uncommitted since:** FR-6/7 taking FR-4's
> confidence as a gate, not a cap. The counts in section 2 include it and were
> copied from pytest run on the working copy.

> **Supervisor meeting 2026-11-30.** Player identification was re-specified:
> positions and movement are to be compared between players as x,y coordinates
> on the court, tracked frame by frame, and team membership anchored to the
> jersey. Agents were approved subject to documentation. Section 13 holds the
> resulting plan; `AGENTS.md` holds the agent conditions.

---

## 1. Project

Vision-based prediction of volleyball setter attack zones. A rally clip goes in,
a predicted attack zone (LEFT / MIDDLE / RIGHT) with a confidence comes out.
Bachelor thesis, SDU, single developer.

Fixed constraints:

- Fixed camera behind the court, both halves visible. No broadcast cuts.
- 5-1 rotation only. 6-2 is out of scope.
- Batch processing of recorded footage. No latency requirement.
- Each clip analysed independently. No state carries between clips.
- Rally clips are cut from full matches by a separate tool, out of scope here
  (`rally_clip_extraction_spec.md`).

Added 2026-11-30, from the supervisors and from the way the system will be used:

- **Clips contain only the far team serving.** The analysed team therefore
  always receives. There is no serving branch to write.
- **The analysed team is the near, receiving side.** Only this team is analysed;
  in use, a coach uploads clips of one team.
- **There is no roster and no prior.** A clip is the only input. Jersey numbers,
  roles, rotation and team membership all have to come out of the footage.
- **The rotation is unknown at the start of every clip.** Clips do not follow
  each other, so nothing carries over and the rotation is effectively random per
  clip.

**Where the work stands.** Video in, court metres out, players found on that
floor, joined into tracks, and each track given a team and the libero found.
FR-1, FR-4, FR-6/7, FR-2 and FR-5 are built, run, committed and pushed
(`6e06ca5`), and FR-8 likewise (`cc032a2`). FR-9 now takes its serve-receive
window and slots from real footage through the first real dataset file, and
FR-10 names the setter and all six roles from FR-9's slots; neither is committed.
Tracks mostly hold one team; a few still mix (section 7). On rally_0001 the
chain names #11 the setter, rotation 2, confirmed by eye: he takes the second
ball at frames 166-178. FR-29 finds serve contact from the server's jump: frame
131 on rally_0001, the last frame his hand is on the ball by eye, and FR-10's
convergence window is now split at it. **Next, decided 2026-12-12: a second
clip with a back-row setter** (slot 1, 5 or 6), supplied by the developer;
nothing in FR-10's back-row path has run on footage. **rally_0011 arrived
2026-12-14** (1006 frames decoded of 1111 in the header; cuts at frames 15 and
975, so the rally is 16-974; #11 appears to set from slot 1 by eye). FR-4 labels its
court correctly and FR-6/7 resolves it at 0.78-0.79 across four samplings
(held-out lines 0.03-0.11 m off), since FR-6/7 stopped taking FR-4's
confidence as a cap on 2026-12-14. **The chain then stops on four things
(section 7):** FR-29 cannot see the server, FR-8 leaves #24 without a team,
FR-9's earliest still window is not the formation at serve contact, and FR-5
swaps #11 and #17. By eye: serve contact about frames 142-146, #11 sets at 207-210; the developer states rotation 6, setter #11 in slot 6.

The goal behind the goal is still a training set. Four things stand between here
and analysing a set direction, and only the first is the stage chain:

1. **Who the setter is** — FR-8, FR-9 stages C and D, FR-10 stages E and F.
   Built; FR-10's convergence window is not anchored at serve contact (section 7).
2. **When the set happens.** Nothing exists for this and it is half of RQ1.
   Serve contact now does (FR-29, 2026-12-12), from the server's body rather
   than the ball, which is the same approach the set will need. FR-3
   is deferred because YOLO finds zero to one ball per frame on the reference
   stills, so the contact moment has to come from the setter's own motion and
   pose instead. This is the largest unstarted piece, and every RQ2 feature is
   measured at the frame it returns.
3. **Reading the body at that moment.** MediaPipe Pose is in the stack and
   nothing imports it. No component, no seam, no config keys, and the schema has
   nowhere to put keypoints.
4. **Features, labels, corpus.** None of the three exists. There is one rally.

### Reference footage

`data/clips/Volleyball USA - Brazil Amazing FULL Match 2026_720p_rally_0001.mp4`
Men's VNL broadcast, cut to a single rally. Present in the working copy,
gitignored. Note the spaces in the filename: quote it on the command line.

Measured by `python -m src.clip --count-frames` on 2026-11-25: **1280x720,
30 fps, 15.067 s, 452 frames in the header and 452 decoded.**

Measured by `CourtDetector` on 2026-12-07 over 20 stills sampled every 22
frames: **all seven lines, 100% frame support on every one, camera model
residual 1.078 px.** FR-4's confidence on this clip is **0.569**; see section 7.

Measured by `CourtCalibration` on the same stills: **resolved, held-out cross
lines land 0.055 m (centre), 0.074 m (far attack) and 0.090 m (near attack) from
their true distances.** Confirmed by eye — see section 11.

Measured by `PlayerDetector` on the same stills, 2026-12-10: **453 people found,
195 kept, 235 dropped off-court, 23 on-court but too short.** Nine consecutive
sampled frames covering the serve and serve receive give exactly six near-side
players; mid-rally it degrades to four to seven.

**The camera, recovered 2026-12-10.** The stored homography is a plane-to-image
map, so with square pixels and the principal point at the frame centre it
decomposes. Focal length comes out at **5651 px from orthogonality and 5514 px
from equal norms** — two independent constraints agreeing to 2.5% — giving a
camera **39.5 m behind the near baseline, 8.13 m above the floor**, 1.4 m right
of the court's centre line.

That has an external check: it predicts a 1.90 m player's bounding box at
**261 px at the near baseline falling to 185 px at the far**, and YOLO measured
185 to 297 px across the same stills, with background people at 55 to 166 px
against a prediction of below 185. The geometry and the detector agree while
sharing no inputs. The recovery is about forty lines of pure Python and is **not
in the repo**: see section 7.

Verified by eye on 2026-11-21 against frames at 0.5, 3, 6, 9, 12 and 14.5 s:

- Elevated end camera behind one baseline, both halves in frame. Volleyball's
  main broadcast camera is an end camera, so a TV feed satisfies the section 1
  constraint — the worry that broadcast footage would be a sideline angle with
  cuts does not apply to within-rally clips.
- Camera is static: phase correlation gives zero pixel shift between all frame
  pairs. No pan, no zoom. **But the clip has a cut** (found 2026-12-10, this
  line used to say "no cut"): frame 421 is the start of the *next* rally — the
  score goes from 0-0 to 1-0 and both teams are back in formation — from the
  same camera position, which is why phase correlation missed it. Frames
  421-451 are not this rally. Mean absolute frame difference is 3.0 at 419->420
  and 20.4 at 420->421.
- All four court corners are in frame and unoccluded.
- Near half is USA in red, facing away from the camera. Far half is Brazil in
  yellow, facing the camera. USA is the analysed team.
- Scoreboard overlay sits above the court and does not occlude play.
- Large red arrow floor graphics sit inside the near court. They are rejected on
  length, not by any special case.

---

## 2. Repo layout

Every file below was confirmed present and non-empty, and every count copied
from pytest's output on 2026-12-10.

```
CLAUDE.md            working agreement; imports CONTEXT.md with @CONTEXT.md
AGENTS.md            the agents, why each is used, and the approval conditions
CONTEXT.md           this file
.claude/
  agents/
    test-author.md   writes and runs a stage's tests; proposes mutations
src/
  __init__.py
  config/            DONE — one file holds every tunable value
    __init__.py      exports Config, load_config, flatten, error classes
    __main__.py      `python -m src.config`
    loader.py        Config + load_config + flatten + describe + error classes
    README.md        NOT YET WRITTEN — NFR-R7 outstanding
  dataset/           DONE — schema definition, reader, writer (0.2.0)
    __init__.py      exports the schema types and the reader/writer
    schema.py        records + SCHEMA_VERSION + SUPPORTED_SCHEMA_VERSIONS
                     (0.3.0; 0.2.0 still read)                           543
    io.py            read_dataset, write_dataset, describe, CLI entry    130
    README.md        EMPTY FILE — NFR-R7 outstanding
  courtmodel/        DONE — court dimensions, lines, attack zones, rotation rules
    __init__.py
    model.py         CourtModel + CourtLine + AttackZone + slot constants
                     + LINEUP_ROLES; setting zone, lineup order, libero
                     rule and candidate rotations since 2026-12-12;
                     is_behind_baseline for FR-29                        382
    notation.py      render/parse a rotation as text; layout from slot_grid
    README.md        NOT YET WRITTEN — NFR-R7 outstanding
  clip/              DONE — RallyClip (FR-1)
    __init__.py      exports RallyClip and its vocabulary, never the decoder
    __main__.py      `python -m src.clip`
    clip.py          RallyClip + VideoProperties + VideoFrame + ClipValidation
    source.py        OpenCvFrameSource — a cv2 seam
    cli.py           main + describe; the composition root
    README.md        NOT YET WRITTEN — NFR-R7 outstanding
  court/             DONE — CourtDetector (FR-4)
    __init__.py      exports CourtDetector and its vocabulary, never the detector
    __main__.py      `python -m src.court`
    detector.py      CourtDetector + CourtDetection + LineSegment + LineCandidate
                     + LineDetector Protocol + ConfigLike + CourtError
    perspective.py   PerspectiveModel + fit — pure Python, no numpy
    hough.py         HoughLineDetector — a cv2 seam
    images.py        load_frames + FrameError — a cv2 seam
    cli.py           main + describe; the composition root
    README.md
  calibration/       DONE — CourtCalibration (FR-6, FR-7)
    __init__.py      exports the stage and its vocabulary, never the solver
    __main__.py      `python -m src.calibration`
    calibration.py   CourtCalibration + CalibrationResult + CourtBoundary
                     + CrossLineCheck + ConfigLike + CalibrationError
    homography.py    fit_transform, project, residuals, intersect,
                     is_convex_quadrilateral — pure Python, no numpy
    cli.py           main + describe; the composition root
    README.md
  detect/            DONE — PlayerDetector (FR-2), added 2026-12-10
    __init__.py      exports the stage and its vocabulary, never the model
    __main__.py      `python -m src.detect`
    detector.py      PlayerDetector + Detection + DetectionResult
                     + Detector Protocol + ConfigLike + DetectError;
                     continuations cut off at an occluding edge          461
    yolo.py          YoloDetector — a YOLO seam                          113
    images.py        load_frames + FrameError — a cv2 seam                50
    cli.py           main + describe; the composition root               134
    README.md                                                             76
  track/             DONE — PlayerTracker (FR-5), rebuilt 2026-12-10
    __init__.py      exports the stage and its vocabulary                 21
    __main__.py      `python -m src.track`                                 5
    tracker.py       PlayerTracker + Track + TrackedObservation
                     + TrackingResult + DetectionLike + ConfigLike
                     + TrackError; refuses a match on torso colour;
                     extends tracks with FR-2's continuations            795
    assignment.py    solve_assignment — Hungarian, pure Python           123
    appearance.py    TorsoColour — a cv2 seam, torso CIELAB (a*, b*)     133
    cli.py           main + describe + read_detections + read_continuations;
                     composition root                                    193
    README.md                                                             88
  rotation/          DONE — RotationClassifier (FR-9), extended 2026-12-11
    __init__.py      exports the stage and its vocabulary                 19
    __main__.py      `python -m src.rotation`                              5
    classifier.py    RotationClassifier + RotationResult
                     + ServeReceiveWindow + ConfigLike + RotationError
                     + apply_slots + FULL_MARGIN;
                     stage C window, stage D overlap-rule assignment     468
    cli.py           main + describe; --write; the composition root      112
    README.md                                                             63
  teams/             DONE — TeamSeparator (FR-8), added 2026-12-11
    __init__.py      exports the stage and its vocabulary                 23
    __main__.py      `python -m src.teams`                                 5
    separator.py     TeamSeparator + TeamResult + TrackTeam + Reason
                     + TrackLike + ObservationLike + ConfigLike
                     + TeamError; colour from the data, no seam          597
    cli.py           main + describe + read_tracks; composition root     163
    README.md                                                             75
  serve/             DONE — ServeDetector (FR-29), added 2026-12-12
    __init__.py      exports the stage and its vocabulary                 19
    __main__.py      `python -m src.serve`                                 5
    detector.py      ServeDetector + ServeResult + Jump + ConfigLike
                     + ServeError + apply_serve; the jump in box heights 294
    cli.py           main + describe; --write; the composition root      103
    README.md                                                             46
  setter/            DONE — SetterIdentifier (FR-10), added 2026-12-12
    __init__.py      exports the stage and its vocabulary                 21
    __main__.py      `python -m src.setter`                                5
    identifier.py    SetterIdentifier + SetterResult + Candidate + Route
                     + ConfigLike + SetterError + apply_roles;
                     stage E libero candidates and fall anchored at
                     serveContact, back-row runner veto, stage F roles  642
    cli.py           main + describe; the composition root               107
    README.md                                                             69
  runner/            RallyAnalysis — not created
config/
  default.yaml       49 tunable values, 4 of them null
data/                gitignored (`/data/`); footage referenced by path, never
  clips/             hardcoded — clip paths come from CLI or config
  frames/            20 extracted stills, every 22 frames
tools/
  overlay_court.py   draws the calibrated court back onto a frame
  track_players.py   FR-4 -> FR-6/7 -> FR-2 on consecutive frames, measures
                     torso colour, writes a detections file for FR-5;
                     --tracks writes FR-5's tracks for FR-8;
                     --dataset runs FR-8, writes a 0.2.0 dataset for FR-9;
                     --overlay draws the tracks                              299
tests/                               tests  lines
  __init__.py
  test_courtmodel.py                   241    615
  test_serve_receive_fixture.py        229    711
  test_rotation.py                     217   1447
  test_track.py                        246   2022
  test_setter.py                       293   2261
  test_rotation_fixture.py             154    338
  test_teams.py                        103    957
  test_config.py                       108    459
  test_court.py                        316   1822
  test_calibration.py                   99   1051
  test_clip.py                          61    535
  test_serve.py                         71    762
  test_detect.py                        90    863
  test_conventions.py                   53    592
  test_notation.py                      28     78
  test_dataset.py                       40    430
  test_court_images.py                  11    191
  fixtures/
    __init__.py
    rotation_5_1.py        six 5-1 rotational states, built from CourtModel
    serve_receive_5_1.py   six serve-receive states, with slots, roles and
                           serveContact (frame 10); reads the lineup and
                           setting zone from CourtModel
    README.md              NOT YET WRITTEN — NFR-R7 outstanding
    data/                  rotation_5_1_setter_slot_{1..6}.json and
                           serve_receive_5_1_setter_slot_{1..6}.json, committed
cspell.json          NOT YET WRITTEN
sample_clip.json     committed, and **schema 0.1.0, which the reader refuses**;
                     kept as an example of a refused version, by decision
                     2026-12-12. This line used to say it was written by
                     build_dataset()
requirements.txt     the partial pip freeze — iniconfig, packaging, pluggy,
                     Pygments, pytest twice, PyYAML. Left as is by decision,
                     2026-12-10. See section 7
```

**2360 tests, all passing.** Without OpenCV: **2276 pass and 84 skip, no
failures and no collection errors** — checked by uninstalling it, not by reading
the code. Both runs in `.venv`, now a native arm64 Python 3.12.

`tools/` sits outside `src/` on purpose: `tests/test_conventions.py` discovers
components by listing `src/`, and `tools/` is the one place allowed to import
two stages at once. Composing them is the runner's job (FR-21) and this stands
in until it exists.

### Outstanding NFR-R7 work

All of it is asserted by `tests/test_conventions.py` and recorded in that file's
allow-lists, so it cannot grow silently and fixing an item fails the test until
the entry is removed:

- READMEs for `clip`, `config` and `courtmodel`; a non-empty one for
  `dataset`
- `tests/fixtures/README.md`
- **15 undocumented public definitions in `src/courtmodel/model.py`**, held by a
  ratchet that may only fall. Every other file in `src/` is clean
- `cspell.json`, which no test asserts because no NFR requires it

`src/detect` and `src/track` were both added without touching an allow-list,
which is what the ratchet is for.

---

## 3. Stage status

| # | Stage | Class | FR | Status |
|---|---|---|---|---|
| 1 | Clip intake | `RallyClip` | FR-1 | **done** |
| 2 | Court lines | `CourtDetector` | FR-4 | **done**, verified on footage |
| 3 | Calibration | `CourtCalibration` | FR-6, FR-7 | **done**, verified on footage |
| 4 | Players | `PlayerDetector` | FR-2 | **done**, verified on footage |
| — | Ball | `PlayerDetector` | FR-3 | **deferred** — see section 7 |
| 5 | Tracking | `PlayerTracker` | FR-5 | **done** (rebuilt), run on 452 consecutive frames; a torso-colour gate stops cross-team swaps at the net, at the cost of fragmenting tracks mid-rally |
| 6 | Team separation | `TeamSeparator` | FR-8 | **done**, run on FR-5's tracks from all 452 frames and every verdict checked by eye |
| 7 | Dataset file | — | NFR-R1, R3 | **done** (0.3.0; 0.2.0 still read) |
| 8 | Rotation | `RotationClassifier` | FR-9 | **done**, serve-receive extension (stages C, D) built and run on rally_0001's dataset; committed in `42a7eab` |
| 9 | Setter identity | `SetterIdentifier` | FR-10 | **done**, stages E and F, convergence window split at FR-29's serve contact; run on rally_0001 through FR-29 and FR-9's `--write` and checked by eye; committed in `42a7eab` |
| — | Serve contact | `ServeDetector` | FR-29 | **done**, from the server's jump; frame 131 on rally_0001, checked by eye; committed in `42a7eab` |
| — | Set contact | — | — | **not designed** — nothing locates it |
| — | Pose | — | — | **not started** — half of RQ1 |
| — | Run harness | `RallyAnalysis` | FR-21 | not started; `tools/overlay_court.py` stands in |
| — | Config loader | — | NFR-R4 | **done** |
| — | Sport geometry | `CourtModel` | NFR-R5 | **done** |
| — | Rotation fixture | — | — | **done** |
| — | Serve-receive fixture | — | — | **done** — fixture and 229 tests |
| — | Conventions | — | NFR-R1..R8 | **done** — 50 tests |

**No FR text exists anywhere in the project.** The proposal has the research
question and the Gantt chart but never enumerates FR-1 to FR-21, so those
numbers refer to a requirements document the assistant cannot see. The stages
were implemented from the role they play in the pipeline. Reconcile the wording
with the real list, and consider pasting one line per FR into this table — it
would remove the single largest gap in this file.

**Two inconsistencies to settle, because they change what gets built.** Section 1
says three classes, LEFT / MIDDLE / RIGHT; `thesis_sprint_plan.md` says a
**6-class** formation prediction. And that plan's auto-labelling item — identify
the setter by second-touch endpoint movement — has been superseded by section
13's libero-plus-convergence route.

### Next up

**1. Infrastructure.** Done 2026-11-24.

**2. The vertical slice: video to metres.** Done 2026-12-07.

**3. Fixtures and conventions.** Done 2026-12-02 and 2026-12-06.

**4. Players on the floor.** Done: `PlayerDetector` (FR-2) and `PlayerTracker`
(FR-5) 2026-12-10, `TeamSeparator` (FR-8) 2026-12-11. FR-8 reads the colour FR-5
measured through the data and opens no frame.

**5. FR-9's serve-receive extension**: done 2026-12-11. **FR-10** (stages E
and F): done 2026-12-12. Stage G, jersey numbers, is optional polish. Next is
the developer's pick; section 1's list says the set contact moment.

**6. Ground-truth labels, then feature extraction.** The remaining blocker on
the machine learning, and pure design work, so it can run in parallel with
step 4.

---

## 4. Dataset file (schema 0.3.0) — IMPLEMENTED

**0.3.0, 2026-12-12, approved by the developer:** `serveContact` (nullable frame
index, FR-29's) on the dataset, and `observations[].trackId` may be null. Both
optional, so 0.2.0 stays supported — the first backward-compatible bump. The
writer always writes the current version; `Dataset.schema_version` keeps the
version read. The key `trackId` must be present; null is accepted from a 0.2.0
file too, since the reader does not branch on version. The rest of this section
describes 0.2.0, which 0.3.0 extends.

Written once per clip by the clip-level pipeline, read by the contact-level
pipeline. The two pipelines never import each other.

**Format: JSON.** Nested and ragged data, hand-inspectable. The swap point is
`read_dataset` / `write_dataset` only.

**Version check:** `read_dataset` validates `schemaVersion` against
`SUPPORTED_SCHEMA_VERSIONS` before parsing any other field, and raises
`UnsupportedSchemaVersionError`. Bump `SCHEMA_VERSION` when a field is added,
removed or changes meaning. **0.1.0 is deliberately not supported**:
`courtLines` changed shape, so an old file would parse into the wrong thing
rather than fail, and nothing held a 0.1.0 file worth reading.

**Error classes:** `DatasetError` is a plain base class that formats no message.
The schema-version message is built in `UnsupportedSchemaVersionError.__init__`.

**Naming:** Python attributes are `snake_case`; JSON keys are `camelCase`.
Conversion happens in `to_dict` / `from_dict` only.

Records (JSON key → Python attribute where they differ):

- `schemaVersion` → `schema_version`
- `clip`: `id`, `sourceFile`, `duration`, `frameRate`, `resolution` (`Size`)
- `calibration` (**nullable**): `transform` (3x3 list of lists), `courtLines`
  (list of `{line, start, end}`, the label a plain string), `confidence`,
  `cameraModel` (nullable `{a, b, c, maxResidual}`), `missingLines` (list of
  strings)
- `frames[]`: `index`, `timestamp`, `ballPosition` (nullable `Point`)
- `observations[]` (`PlayerObservation`): `frameIndex`, `trackId`,
  `boundingBox` (`Rect`, image coords), `courtPosition` (`Point`, metres)
- `players[]`: `trackId`, `team` (nullable `CourtSide`), `slot` (nullable int
  1-6), `role` (nullable `PlayerRole`)
- `teams[]`: `side`, `isAnalysed`

Value types: `Size(width:int, height:int)`, `Point(x:float, y:float)`,
`Rect(x, y, width, height: float)`, `CourtLineSegment(line:str, start, end)`,
`CameraModel(a, b, c, max_residual)` — all frozen dataclasses. `Point` serves
both pixels and metres; the unit is implied by the field holding it.

Enums: `PlayerRole` = SETTER / OUTSIDE / MIDDLE / OPPOSITE / LIBERO / OTHER /
UNKNOWN. `CourtSide` = NEAR / FAR. `OTHER` means the stage ran and placed this
track outside the six on court. `UNKNOWN` means it ran and could not decide.
`None` means it has not run.

`Dataset` is mutable and offers `analysed_team()`, `observations_for_track()`,
`rotation()` and `players_by_slot()`.

**The rotation is derived, not stored.** `Dataset.rotation()` returns the slot
of the track marked `SETTER`. A rotational state in 5-1 *is* that integer, so a
separate field would be a second place to disagree.

**No appearance field**, so the libero's contrasting jersey has nowhere to be
recorded. The fixture gives the libero's identity rather than its appearance,
and the colour clustering that finds it on real footage has to be tested against
real pixels.

**`trackId` was required until 0.3.0**, and that blocked the first real stage handoff. FR-2
produces observations that have not been tracked, and the schema has no way to
say so, so FR-2's output cannot be written as observations and FR-5's CLI reads
a plain detections file instead. (Tracked observations do fit: since 2026-12-11
`tools/track_players.py --dataset` writes FR-5 and FR-8's output as a 0.2.0
dataset, the first real one, which FR-9 reads. This paragraph used to say
nothing wrote observations.) Making the handoff real means `trackId` optional, `None` meaning the stage
has not run, exactly as `team` and `role` already work. That is schema 0.3.0 and
it would be the first backward-compatible bump: every 0.2.0 file has a
`trackId`, so 0.2.0 stays in the supported set. **Approved and done in 0.3.0,
2026-12-12**; FR-2's CLI still has no `--write`, so nothing writes untracked
observations yet.

**CLI:** `python -m src.dataset.io <file>` validates and prints a summary
including `calibrated`, `courtLines`, `rotation` and `serveContact`; exit 0 readable, 1 not.

---

## 5. Config keys

All 49 tunable values resolve from `config/default.yaml` (NFR-R4). No numeric
literals in stage code. The loader is `src/config`.

A key set to `null` is declared but not set: reading it raises
`MissingConfigKeyError`, so an unchosen threshold fails at the point of use
instead of behaving as zero.

Court dimensions are deliberately not here — see section 6. The `court.*`
namespace is detection tuning, not geometry.

| Key | Used by | Status |
|---|---|---|
| `clip.min_duration` | RallyClip | 2.0 |
| `clip.max_duration` | RallyClip | 60.0 |
| `court.min_line_length_fraction` | CourtDetector | 0.15 |
| `court.max_cross_angle_degrees` | CourtDetector | 25.0 |
| `court.min_side_angle_degrees` | CourtDetector | 50.0 |
| `court.merge_tolerance_pixels` | CourtDetector | 10.0 |
| `court.min_frame_support` | CourtDetector | 0.6 |
| `court.max_fit_residual_pixels` | CourtDetector | 2.5 |
| `court.min_cross_line_coverage_fraction` | CourtDetector | 0.8 |
| `court.max_cross_line_overhang_fraction` | CourtDetector | 0.05 |
| `court.max_sample_disagreement_pixels` | CourtDetector | 5.0 |
| `court.side_line_band_margin_pixels` | CourtDetector | 10.0 |
| `court.canny_low` | HoughLineDetector | 60 |
| `court.canny_high` | HoughLineDetector | 180 |
| `court.hough_threshold` | HoughLineDetector | 80 |
| `court.hough_min_length_pixels` | HoughLineDetector | 90 |
| `court.hough_max_gap_pixels` | HoughLineDetector | 12 |
| `calibration.min_confidence` | CourtCalibration | 0.5 |
| `calibration.max_check_error_metres` | CourtCalibration | 0.5 |
| `detector.confidence` | PlayerDetector | 0.2 |
| `detector.min_box_height_pixels` | PlayerDetector | 150 |
| `detector.court_margin_metres` | PlayerDetector | 2.0 |
| `detector.far_margin_metres` | PlayerDetector | 8.0 |
| `detector.occluder_row_tolerance_pixels` | PlayerDetector | 5.0 |
| `detector.min_occluder_frame_fraction` | PlayerDetector | 0.5 |
| `detector.crop_margin` | PlayerDetector | not set |
| `track.max_speed_box_heights_per_second` | PlayerTracker | 8.0 |
| `track.min_confirm_observations` | PlayerTracker | 3 |
| `track.max_missing_seconds` | PlayerTracker | 0.5 |
| `track.max_colour_distance` | PlayerTracker | 20.0 |
| `track.torso_top_fraction` | TorsoColour | 0.2 |
| `track.torso_bottom_fraction` | TorsoColour | 0.5 |
| `track.torso_width_fraction` | TorsoColour | 0.5 |
| `rotation.reference_window_frames` | RotationClassifier | 30 |
| `rotation.min_track_observations` | RotationClassifier | 1 |
| `rotation.min_row_margin` | RotationClassifier | 1.0 |
| `rotation.min_slot_margin` | RotationClassifier | 0.75 |
| `rotation.max_stationary_speed_metres_per_second` | RotationClassifier | 0.5 |
| `sampling.stride` | RallyAnalysis | not set |
| `sampling.serve_window` | RallyAnalysis | not set |
| `sampling.set_window` | RallyAnalysis | not set |
| `teams.min_track_observations` | TeamSeparator | 10 |
| `teams.max_colour_distance` | TeamSeparator | 25.0 |
| `setter.convergence_window_seconds` | SetterIdentifier | 1.5 |
| `setter.setting_zone_radius` | SetterIdentifier | 1.5 |
| `setter.ambiguity_margin` | SetterIdentifier | 0.5 |
| `setter.min_runner_close_metres` | SetterIdentifier | 0.5 |
| `serve.min_jump_box_heights` | ServeDetector | 0.15 |
| `serve.standing_window_seconds` | ServeDetector | 1.0 |

`python -m src.config` prints this from the file: **49 keys declared, 4 not
set.** `tests/test_config.py` pins the table and derives both counts from it, so
a key added without updating the table fails rather than drifting.

Section 13's keys all exist now. `setter.convergence_window_seconds` and
`setter.setting_zone_radius` were added with FR-10 on 2026-12-12 under section
13's names, without a unit suffix. Section 13's `rotation.max_stationary_speed`
was added 2026-12-11 as `rotation.max_stationary_speed_metres_per_second`, the
unit in the name as FR-2's `*_pixels` / `*_metres` keys have it. (This used to list a fourth,
`teams.libero_colour_distance`; FR-8 finds the libero with
`teams.max_colour_distance`, so it was never added.)

`detector.crop_margin` stays unset on purpose: it is padding for a pose crop,
which is a different thing from a court margin, and repurposing it would have
been wrong.

Measured bounds, for when those thresholds are chosen:

- `setter.ambiguity_margin` at 0.5 must sit **below 0.64 m**: the serve-receive
  fixture's thinnest fall gap (state 1) with the window split at serve contact
  and 1.5 s after it. It said 0.84 m with the pre-contact halves window, and
  0.90 m before that, which is the full-travel margin. A starting value.
- `setter.min_runner_close_metres` at 0.5 is a starting value, one clip: on
  rally_0001 the largest close on the net by a back-row track after serve
  contact is 0.22 m (#17, not a runner); the fixture's slot-5 setter run under a
  new track id closes 3.90 m from 5.34 m off the net. Split from
  `setter.ambiguity_margin` on 2026-12-14 at the same value.
- `detector.far_margin_metres` at 8.0, measured 2026-12-12 with YOLO on frames
  96-148 and no margin: the server stands up to 4.7 m behind the far baseline,
  his feet project up to 6.8 m behind mid-jump (the 2 m court margin dropped him
  there), and the first row of spectators projects about 11 m behind. With it,
  FR-2 found 4630 detections (was 4513-4515) and FR-5 67 tracks; FR-9 and FR-10
  give the same answers.
- `serve.min_jump_box_heights` at 0.15, measured on rally_0001's FR-5 tracks:
  in the server's jump the rise is 0.20-0.37 box heights from frame 122 to 135;
  standing or walking behind the baseline it never exceeds 0.109. Net spikers
  reach 0.74 but take off inside the court. A starting value between the two.
- `serve.standing_window_seconds` at 1.0 is a starting value, one clip. The jump
  lasts about 0.5 s, so a shorter window can run out of standing observations
  mid-jump; walking 1.5 m/s for 1 s at the far end moves the foot edge about
  0.07 box heights.
- `setter.setting_zone_radius` at 1.5 is a starting value, one clip: #11 starts
  0.67 m from the zone, the other candidates 7.41 m or more. In fixture state 4
  the non-setter candidate starts exactly 1.50 m away, which only matters if
  convergence stops deciding that state.
- `setter.convergence_window_seconds` at 1.5, the time after serve contact:
  on rally_0001 the set comes 1.57 s after contact (frame 131 to about 178);
  swept 0.75-3.0 on the fixture, the thinnest gap is 0.32, 0.45, 0.51, 0.64 and
  0.71 m at 0.75, 1.0, 1.25, 1.5 and 2.0 s. Was 3.0 from the formation's first
  frame, which on rally_0001 ended 1.3 s before the serve. A starting value;
  no clip has a back-row setter to validate it on.
- `calibration.max_check_error_metres` at 0.5 m has about **five times** the
  observed error on real footage (worst 0.090 m) and on a synthetic court
  (worst 0.096 m). Line width maps to roughly 0.03 m of check error per pixel of
  half-width.
- `track.max_speed_box_heights_per_second` at 8.0 is about **twice a measured
  sprint**: 7 m/s is 3.66 box heights per second, constant with depth. Two
  near-side players 2.5 m apart are 1.31 box heights apart, against a per-frame
  gate of 0.267 at 30 fps, so the gate is nearly five times smaller than the
  spacing it has to respect. **Checked on consecutive real frames 2026-12-10**:
  across 4333 unambiguous frame-to-frame steps on rally_0001 a box centre moved
  a median 0.23 box heights per second, p99 2.77, p99.9 4.72, max 7.01. But the
  nearest other person is under 0.198 box heights away 5% of the time, *below*
  the 0.267 per-frame gate, so on real footage the gate does not separate close
  players and the assignment has to.
- `track.max_colour_distance` at 20.0, in CIELAB (a*, b*) units, measured
  2026-12-10 on all 452 frames: team medians near (38, 11) and far (-5, 37), 50
  apart; one player's own serve-receive colour lies 2.1 from his reference at
  the median, 14 at p95, 41 at p99 (readings through an overlapping body). Swept
  15-40: tracks holding 3+ clearly-red and 3+ clearly-yellow readings fall from
  7 (no gate) to 2 (25) to 0 (20). The cost is 31 tracks becoming 66, all of the
  extra after frame 120. The libero reads (6, -22), blue. **The "0 at 20" was
  measured by that metric only**: looked at 2026-12-11, tracks 15, 28 and 55
  still hold players of both teams, read as blends rather than clear readings.
- `teams.max_colour_distance` at 25.0, measured 2026-12-11 on FR-5's 66 tracks
  from all 452 frames: team colours (37, 11) and (-5, 37), 49.4 apart, so 25 is
  the largest radius reaching only one. At 20, three long USA tracks (1, 9, 21;
  374 observations) read 22-24 from the near colour and go unassigned; at 27.5
  the net blends 15 and 28 are given a team. The net blends lie 3-15 from the
  line between the team colours, the libero's tracks 44-51. Far team's libero
  reads 21 from ours.
- `teams.min_track_observations` at 10 is a starting value, one clip: the four
  tracks below it (3-8 observations) are all fragments or blends.
- `rotation.max_stationary_speed_metres_per_second` at 0.5 is a starting value,
  one clip: over 30-frame windows on rally_0001 the six near tracks move at most
  0.38 m/s from frame 0 to 60, and the fastest reaches 0.63 m/s at frame 70.
  That is not the pass, as this used to say: serve contact is about frame 130
  by eye (the server is in the air at 124-130), so frame 70 is pre-serve
  shuffling. The serve-receive fixture holds its formation for only 11
  frames, so its tests use a shorter `reference_window_frames` than the shipped
  30.

The `clip.*`, `court.*`, `detector.*` and `track.*` keys are **set** rather than
null, unlike the unwritten stages' keys, because a null would make those stages
unconstructable. They are **starting values tuned against one clip, not
validated thresholds**. `court.max_fit_residual_pixels` carries the most weight:
at 2.5 px it accepts the real court at 1.078 px and rejects the net's lower edge
at 3.9 px.

### How a stage reads config

Established by `RotationClassifier` and followed by every stage since. The stage
does **not** import `src.config`. It declares a one-method Protocol:

```python
class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""
    def get(self, key: str) -> Any: ...
```

`Config` satisfies it structurally. Three consequences, all deliberate:

- No stage-to-config import, so NFR-R6 holds and each stage's Protocol describes
  exactly what that stage uses. A shared Protocol in a common module would be
  the cross-stage import the rule forbids.
- Tests pass a stub whose `get` reads a dict, so a stage's tests run with no
  config file and no loader present (NFR-R8).
- Key names live in exported module constants, so tests key their stub off the
  constant and a rename fails at import rather than silently reading a default.

Every threshold is read and validated in `__init__`, raising the stage's own
error type, so an unset key fails when the stage is constructed rather than
mid-clip.

The CLI module is the composition root: `src/clip/cli.py`, `src/court/cli.py`,
`src/calibration/cli.py`, `src/detect/cli.py`, `src/track/cli.py`,
`src/teams/cli.py`, `src/rotation/cli.py`, `src/setter/cli.py` and `src/serve/cli.py` are the only files in those
components importing `src.config.loader`. `main` lives there rather than in
`__main__.py` so tests can call it with an argv list instead of a subprocess.
`src/rotation` was the last with its parser inline, moved 2026-12-11.

**The same pattern now covers data, not only config.** `src/track` declares a
`DetectionLike` Protocol with `frame_index`, `box`, `court_position` and
`appearance`. FR-2's `Detection` supplies the first three structurally; the
composition root measures `appearance` with `src/track/appearance.py` from the
frame FR-2 detected in, so FR-5 itself still opens no frame. (This paragraph
used to say FR-2's output went to FR-5 with no conversion at all.)

---

## 6. Settled decisions

| Decision | Reasoning |
|---|---|
| Dataset file format: JSON | nested/ragged data, hand-inspectable, swap is behind reader/writer |
| `CourtSide` = NEAR / FAR | relative to the fixed camera; HOME/AWAY flips when teams swap ends |
| `courtPosition` stored, not derived on read | keeps the contact-level pipeline free of the homography |
| `SUPPORTED_SCHEMA_VERSIONS` is an explicit set, not a range | adding a version is deliberate, never accidental |
| 0.1.0 dropped from the supported set at the 0.2.0 bump | `courtLines` changed shape, so an old file would parse into the wrong thing rather than fail — the worst of the three outcomes |
| Value types as frozen dataclasses | values, not entities; immutable and hashable |
| `transform` as `list[list[float]]`, not numpy | keeps numpy out of the schema and allows `==` comparison in tests |
| snake_case attributes, camelCase JSON keys | Python convention inside, class diagram vocabulary on disk |
| No cross-record validation in the reader | failures surface in the stage that caused them |
| A court line's label is a plain `str` in the schema, not a `CourtLine` | `src.courtmodel` imports the schema, so the schema cannot import it back |
| The rotation is derived from the setter's slot, never stored | a rotational state in 5-1 *is* that integer |
| An error base class formats no message of its own | a shared base that builds one subclass's message makes every other subclass lie |
| An error-type assertion is not an error test | `pytest.raises(MalformedDatasetError)` passed for days against a message about schema versions |
| Court dimensions are defaults on `CourtModel`, not config keys | sport constants, not tunable values; NFR-R4 governs thresholds |
| `CourtLine` names the seven painted lines, and `CourtModel` owns their distances | the distances derive from `width`, `half_length` and `attack_line_distance` (NFR-R5) |
| `attack_line_distance` is measured from the **net** | so the attack lines sit at 6 m and 12 m from the near baseline. Misreading this as 3 m and 15 m made a correct calibration look impossible on 2026-12-07 |
| `CourtModel.line_distance` raises for a sideline | a sideline has no distance *along* the court, so asking is a caller bug |
| Rotation identified by the setter's slot (1-6) | makes `setter_slot` the identity in 5-1 |
| LEFT/RIGHT always from the attacking team's perspective | the camera is behind the near half, so the far half is mirrored |
| Low `x` is the near team's left | confirmed on rally_0001 |
| Out-of-line positions attributed to the nearest zone/slot band | players step out constantly |
| `AttackZone` lives in `courtmodel`, not the schema | sport geometry (NFR-R5) |
| Rotations are rendered and parsed as text, never stored that way | a rotational state is one integer plus `CourtModel.rotate` |
| The rotation fixture is one lineup in six states, not six lineups | a 5-1 lineup rotates together |
| Fixture lineup follows the usual convention: setter starts in slot 1 | the thesis describes rotations as a coach writes a lineup sheet |
| Fixture bounding boxes use bottom-centre, confined to one function | self-consistent without pre-empting the reference-point decision |
| The two fixtures share one synthetic camera projection | a fixture importing a fixture is not the inter-stage import NFR-R6 forbids |
| Both fixtures write slots and all six roles | a stage can be tested against the **file** rather than the fixture module |
| British spelling in identifiers and JSON keys | `isAnalysed` is already on disk |
| Detect the court once per clip, no per-frame fallback | camera measured static to 0 px across rally_0001 |
| Footage lives in `data/`, gitignored, referenced by path | video cannot be diffed and is permanent in git history |
| FR-9 assigns slots; FR-10 names the setter | one stage doing both would be circular |
| **The setter is not recoverable from an arrangement** | six players in six nominal slots are the same six bodies whichever of them sets |
| One reference position per track: the per-axis median over a window | absorbs a bad frame without letting it move a player |
| Confidence is the smallest of its parts, never the average | one ambiguous thing should cap the result rather than be averaged away |
| Six players or nothing, in FR-9 | a partial assignment would hand FR-10 a lineup that cannot exist |
| A missing analysed team raises; bad footage reports | the first is pipeline wiring, the second is the thing the stage exists to handle |
| Config: `null` means declared but not set, and reading it raises | lists keys for unwritten stages without a stage silently reading zero |
| Config: an overlay key the default does not declare is an error | a mistyped override would leave the stage reading the default |
| Config: an overlay is validated whole before any override applies | a half-applied overlay is worse than a rejected one |
| `Config.get` has no default argument | a stage that could fall back to a literal would carry a threshold of its own |
| Stages depend on a `ConfigLike` Protocol, never on `src.config` | keeps NFR-R6 and lets a stage's tests run with no config file |
| Nothing numeric in a test is restated from a file it checks | three test names went stale against hardcoded numbers |
| **Heavy dependencies sit in a seam module, imported lazily by their callers** | NFR-R8 says tests run with no video, and these stages open video |
| A missing heavy dependency becomes the stage's own error, naming the fix | otherwise the user gets a bare `ModuleNotFoundError` from three frames down |
| **A test module must not import a seam at module level either** | it makes the whole file fail to COLLECT without the library, taking every test in it |
| **`pytest.importorskip` at module level is banned** | it skips, or fails to collect, the WHOLE file |
| A component's `__init__.py` exports the stage and its vocabulary, never its heavy implementation or its composition root | importing the package must stay free of cv2 and of the config loader |
| Stages report; only wiring raises | bad footage is what these stages exist to notice |
| Nothing is opened or detected in a stage's `__init__` | the runner can construct every stage and fail on config before touching the disk |
| Exit codes are 0 / 1 / 2 for the footage stages | an unusable clip is a finding, not a crash |
| `CAP_PROP_FRAME_COUNT` is a header value, never a guarantee | `read_frames` ends on the decoder's own signal |
| Frame timestamps are `index / frame_rate`, not `CAP_PROP_POS_MSEC` | that property is backend-dependent and returns 0.0 on some builds |
| **FR-4 labels cross lines by fitting a camera, not by ordering them** | `y = a + b / (c + distance)` holds for any pinhole camera looking along a plane. Four cross lines determine the model and the rest must agree; three would fit exactly and could never disagree |
| **The net's lower edge is projectively near-degenerate with the far baseline** | it projects within 17 px of it from an end camera, and is longer, straighter and never occluded. Only the camera model rejects it |
| FR-4 takes many frames, not one | a line in most frames is structure and a line in few is a limb |
| Cross lines group by image row; side lines group by `rho` | the midpoints of fragments of a steep line are spread along it |
| A fragment joins a group by its distance to the group's **centre**, not its last member | chained to the last member, 2149 fragments walked one group across four court lines and the net |
| **Side lines are clustered apart by which way they lean** | rho discards the leaning, so a mirror-image fragment with the same rho joined rally_0011's left sideline and the line joining their furthest endpoints ran through a player at -32 degrees, against -55 for the real line. 2026-12-14 |
| **A cross line must span the court between the side lines** | `court.min_cross_line_coverage_fraction` and `court.max_cross_line_overhang_fraction`, 2026-12-14. A camera fit alone was fooled on rally_0011: with about 14 horizontals in the band some wrong set of four or five fits one camera by chance, and did at higher confidence than the true court. Measured on both clips: court lines cover 0.99+ of the width and overhang at most 0.012 (the smaller side); floor arrows cover 0.24-0.53; the net and banner overhang 0.16+. One-sided overhang is allowed for section 7's line extending past its corner |
| **FR-4 refuses a labelling that changes with the frames sampled** | decided by the developer 2026-12-14. The frames are labelled whole and as even and odd halves; a line either half misses, adds, or places more than `court.merge_tolerance_pixels` off (at the frame's centre) makes the detection unresolved, confidence zero, lines kept. The tolerance became its own key, `court.max_sample_disagreement_pixels` (5.0), the same day, by the developer's decision for single responsibility: correct labellings of both clips stay within 1.8 px, every wrong one has a line 13.7 px or more away. With the span check turned off it refused all 14 wrong labellings across tolerances 6-14 and samplings of both clips, and two correct ones; with it on, none. One frame scores zero, as FR-6/7 scores a calibration with nothing held out |
| `court.merge_tolerance_pixels` 14 -> 10 | rally_0011's far baseline (row 304) merged into the net's edge (centre 289) at 14. Every sampling of both clips labels correctly from 6 to 12. It only clusters fragments now: the split-sample check and the side-line band each have their own key (`court.max_sample_disagreement_pixels`, `court.side_line_band_margin_pixels`), both by the developer's decision 2026-12-14 for single responsibility. The band margin keeps the 10 px it had: court lines sit 8 px or more inside the band on both clips, and the net and banner 6-10 px outside it pass and are refused by the span check |
| Line length is checked on the reassembled extent, never on a fragment | filtered per fragment, real sidelines were discarded at 124-176 px against a 192 px minimum while the real line was 466 px |
| A candidate line is represented by the segment joining its two furthest endpoints | FR-6/7 intersects these for corners |
| FR-4 confidence is the smallest of coverage, weakest frame support, and fit agreement | the three ways the answer can be wrong |
| A line the model can place but did not see is reported in `missing`, never in `lines` | inference must never be mistaken for detection |

**FR-6/7, 2026-12-07.**

| Decision | Reasoning |
|---|---|
| **The fit residual is not FR-6/7's confidence** | four corners and eight unknowns means it is zero by construction. It measures arithmetic, not whether those were the court's corners |
| **Confidence is the agreement of the cross lines held OUT of the fit** | a calibration with no such check scores **zero**, with a note, because nothing can contradict it — and that is not the same as being right |
| **Which corner is which is derived from the image, never trusted** | the near corners are lower in the frame, the camera-left corner further left. The sidelines arrive as `first` and `second` for the same reason |
| **Three gates run before the solver** | lines must cross; corners must be convex in order; the near baseline must span more pixels than the far. A bow tie fits at machine precision and maps the court inside out |
| **Inference is flagged, not priced** | any coefficient for how much worse inferred is would be a threshold with no measurement behind it |
| No Hartley normalisation in the solver | measured: the direct solve returns the corners to 7e-15 m and round-trips to 1.8e-14 at image magnitudes |
| **FR-4's confidence gates FR-6/7 and no longer caps it** | decided by the developer 2026-12-14. Zero (FR-4 refused, or one frame) is unresolved, nothing fitted; any other value is unused, so confidence is the held-out agreement alone. FR-4's pixel fit capped rally_0011, checked to 0.03-0.11 m, at 0.25. Measured before choosing: against all 11 wrong courts the earlier FR-4 produced on both clips, the held-out lines alone missed by 1.3-7.2 m (tolerance 0.5) and FR-6/7 refused every one; on the 3 correct ones they missed by 0.10 m at most. A wrong labelling can fit one camera along the court's depth but not the full homography. Out-of-range `detection_confidence` raises: it is wiring |
| An unresolved calibration becomes `None`, not a `Calibration` | `Dataset.calibration` stays unset rather than carrying a transform nobody should use |

**FR-2, 2026-12-10.**

| Decision | Reasoning |
|---|---|
| **Confidence cannot separate players from the crowd; position can** | measured on rally_0001, a spectator scores 0.60 and a court player 0.38. No threshold separates them. Projecting the box's bottom-centre through FR-6/7 turns 24 detected people into 10, and the six on the near side are exactly the six analysed players |
| **A larger model makes it worse** | yolov8n through yolov8l all find 9-11 on court while crowd detections climb from 10 to 25. Inference at 960 or 1280 px found *fewer* players at three to six times the cost |
| **FR-2 takes the transform as plain data, not the calibration stage** | a 3x3 list is the schema's own vocabulary, so the stage that logically follows calibration imports nothing (NFR-R6) |
| **Position is filtered before height, though height is cheaper** | height alone rejects most of the crowd, but then the counts say "too short" about people whose real disqualification is the stands. Reordering moved 249/9 to 235/23 with the same 195 kept |
| **FR-2 does not assign teams or sides** | splitting near from far is one comparison against `net_y`, but ball retrievers and referees walk onto the court and one frame yields seven near-side people. Only jersey colour tells those from players, and that is FR-8 |
| `min_box_height` became `min_box_height_pixels` | to match the config's own `*_pixels` / `*_metres` convention, which is what tells a reader what a number means |
| **A box cut off by a board behind the far baseline is a continuation, never a detection** | decided by the developer 2026-12-14. On rally_0011 the airborne server's box ends at the board's top edge (row 177-180), projecting 29 m out among seated spectators whose boxes end on the same row; one frame cannot tell them apart, a track can. FR-2 finds the edge per call (the bottom row past the far margin with boxes in the most frames, ties to the densest row) and returns such boxes in `continuations`, which FR-5 may use only to extend an existing track. `detections` are unchanged. Edge found at 176-177 on rally_0011 (server continuations at every detected frame 133-147, his raised hand at 139) and 209 on rally_0001 |

**FR-5, 2026-12-10.**

| Decision | Reasoning |
|---|---|
| **Association is in box heights, not court metres** | a player who leaves the floor is off the plane the homography maps. Measured: a 0.9 m jump moves his projected feet 5.0-7.1 m but only 0.474 box heights, where a 7 m/s sprint is 0.23 m or 0.122 box heights per frame. Both units are depth-invariant — box height and pixel displacement both scale as one over distance, measured constant to three decimals across the court — so neither is the pixel comparison the supervisors ruled out. Only one survives players leaving the floor |
| **Every comparison *between* players is still in metres** | the 2026-11-30 instruction is about comparing players; matching a player to himself one frame later is a different operation. Each observation keeps the court position FR-2 computed, so a jump stays visible in the data instead of corrupting the identity. **Worth raising with the supervisors rather than having it discovered** |
| **A track is matched against where its motion says it will be, not where it was** | box heights fix the jump's size but not its direction, and this camera compresses depth 5.5x against lateral. Measured: two players 5.5 m apart in depth are 0.484 box heights apart, two players 1.5 m apart laterally are 0.786, and a 0.9 m jump moves one player 0.474 — so a jumper lands within 0.096 of a teammate 5.5 m up the court. Rescaling the axis to fix it restores the jump explosion in full, because it is the same scaling that makes a metre a metre |
| **The assignment is optimal, not greedy** | greedy takes the cheapest pair first and pays for it: two players crossing produce a frame where the cheapest single pair is the wrong one, and the swap is silent. FR-10 measures how far a player travelled toward the setting zone, so a swap mid-approach turns one converging player into two that each moved half as far. Hungarian is O(n^3) in the number of players on a court, so the cost is irrelevant and the correctness is not |
| The solver takes finite costs and no sentinel infinity | a sentinel makes every matching tie when none is legal, and the result becomes arbitrary. Forbidding a pair is the caller's job |
| **The frame list comes from the timestamps, not from the detections** | a frame where nobody was found is evidence about the tracks expected in it. Taking frames from the detections hid every gap the stage exists to report |
| **A stale track is closed before matching, not after** | the gate grows with time since a track was last seen, so a track left open across a long gap is allowed a step several box heights wide and adopts a stranger |
| A gap in a track is never interpolated | a filled gap is indistinguishable from an observation |
| **A lone player scores a full match margin, not zero** | the opposite of FR-6/7, and deliberately: there the evidence was missing, here there is genuinely nothing to confuse the player with |
| Worst and median margin are both reported | one close pass in a long clip and pervasive ambiguity look identical in a single headline number |
| FR-5 does not re-identify across a death | a reappearance after `track.max_missing_seconds` is a new identity. Colour cannot relink within a team, where five players share a jersey (this row used to say appearance was FR-8's) |
| **FR-5 reads jersey colour, and it refuses a match, never prices one** | decided 2026-12-10 by the developer, reversing "appearance is FR-8's": motion alone swapped near and far players at the net. A pair whose torso colour lies beyond `track.max_colour_distance` from the track's reference is forbidden like one out of reach. A weight trading box heights against colour units would be a threshold with nothing measured behind it |
| The track's reference colour is the median over the whole track | a recent window lets a run of readings through an overlapping body walk the reference to the other team — the swap again, only slower |
| Colour is (a*, b*) without lightness, the median over a torso band | shadow changes lightness and not the jersey; the median ignores a ball or a neighbour's arm in the crop |
| The colour is measured by the composition root, not the tracker | FR-5's stage logic stays pixel-free and tested with no image; `appearance.py` is the one cv2 seam |
| A fragment is preferred to a swap | a gate refusing a genuine match leaves a visible break; a swap is silent |

**FR-8, 2026-12-11.**

| Decision | Reasoning |
|---|---|
| **FR-8 takes colour through the data, with no seam** | FR-5's observations already carry the torso colour the composition root measured, so FR-8 opens no frame |
| **FR-8 works per track, not per player** | FR-5 fragments tracks mid-rally, so section 13's "six tracks near, six far" does not describe its input |
| Team colours are the pooled per-axis median of the observations in each half's tracks | pooling weights a track by how long it was seen, so players outvote a retriever seen for a second |
| **One radius, `teams.max_colour_distance`, for team, blend and libero** | a second libero key would be a threshold with nothing separate measured behind it |
| **A colour near the line between the team colours is a blend, never a libero candidate** | a crop through an opposing body mixes the two jerseys and lands on that line; without this a clip with no libero names a contaminated fragment |
| **The libero is searched for on the near side only** | the far team's libero reads 21 from ours on rally_0001, inside the radius |
| **A team colour on the other team's side is refused, not noted** | a player cannot spend half a track across the net and the median ignores a jump. First built as a note; all three tracks it named on rally_0001 were wrong by eye |
| Confidence is the smallest of separation, near-side coverage and libero clarity | each is a way the answer can be wrong; clarity only counts when a libero is found |
| The libero is the majority off-line colour on the near side | decided 2026-12-11 by the developer: a stranger seen longer than the libero would win, accepted |
| Floor wipers labelled with a team are not a concern | decided 2026-12-11 by the developer: they come on only after the rally is over |
| The tracks file is written by `tools/track_players.py --tracks` | decided 2026-12-11 by the developer over schema 0.3.0 first; no CLI may import FR-5 |

**FR-9 serve-receive extension, 2026-12-11.**

| Decision | Reasoning |
|---|---|
| **The serve-receive window is the earliest one holding exactly six still analysed tracks** | not the clip's opening frames: a clip starting while players walk in, or a track breaking and restarting, has no such six at its start |
| A track's window speed compares the median positions of its two halves | one wild reading, even the window's first or last, cannot make a still player move |
| One observation in a window is not evidence of standing still | a window resting on it is not taken |
| **Slots come from enumerating all 720 assignments against the overlap rule's seven pairwise constraints** | the rule is pairwise; the rank split it replaces misplaces two of six on the serve-receive fixture |
| An assignment's score is its smallest margin, each divided by its own threshold | one tight constraint should decide, as with every other confidence here |
| **The runner-up is reported, with the slots it disputes** | the rule does not always pin a formation down; on rally_0001 two labellings are legal |
| **The overlap rule can never reject a formation** | any six positions admit a legal labelling: three columns across the court, the deeper of each pair at the back. Found by the test-author; the branch reporting an illegal formation was dead and was removed |
| FR-9 reads the first real dataset file, written by `tools/track_players.py --dataset` | decided 2026-12-11 by the developer; schema 0.2.0 holds tracked observations unchanged, the libero as `role: LIBERO` |
| Every key is validated as a type, finite and in range, raising `RotationError` naming the key | the old checks let a NaN margin through, which returned the wrong slots marked resolved |

**FR-10, 2026-12-12.**

| Decision | Reasoning |
|---|---|
| **Convergence only chooses between the libero's two candidates; there is no all-six route** | approved by the developer 2026-12-12, reversing section 13's "both routes run". On rally_0001 the largest fall among all six is #17, an outside hitter moving up to attack, so the all-six route would have overruled a correct answer |
| **No libero in a slot reports unresolved; no fallback to convergence alone** | approved with the above, for the same reason. Closes section 7's "can a clip lack a libero" for this stage |
| A candidate's fall uses the per-axis medians of its first and second half of observations in the window | one wild frame moves neither, as in FR-9's speed |
| Fall first; then "exactly one candidate starts within `setter.setting_zone_radius`"; else unresolved | nothing converging happens only when the setter already stands at the setting position. On the fixture the fall decides five states and the position one; on rally_0001 the position decides |
| **FR-9 writes slots with `--write`; a disputed slot is written empty, its tracks role UNKNOWN** | approved by the developer 2026-12-12 (option A twice). The dataset has nowhere to put a runner-up, and a coin-flip slot would become a coin-flip role |
| A slot is disputed only when the runner-up's lead is under one full margin (`FULL_MARGIN`), in `RotationResult.disputed_slots()` itself, so the CLI summary and `--write` agree (by the developer, 2026-12-12) | the point at which FR-9 already notes the runner-up. First built as "any runner-up", which emptied 2-6 slots on every fixture state and broke the chain on 5 of 6; the test-author found it. "Legal runner-up" was tried next and is wrong too: a zero-margin labelling is legal, and every fixture runner-up is one |
| An empty candidate slot stands for every disputed track at its worst, and never names a setter | which track holds it is exactly what is unknown. On rally_0001 slot 5 is disputed between #1 and #8 and the answer still comes out, because #11 beats both |
| An empty slot with no disputed track reports unresolved | FR-9 is six players or nothing; found by the test-author as a note naming "tracks []" |
| `apply_slots` clears every non-libero role on the analysed side | roles follow from slots, so new slots make them stale; a rerun otherwise left two SETTERs and `rotation()` returned None |
| Unresolved, `apply_roles` marks every slotted non-libero track UNKNOWN | the stage ran and could not decide, which is not "has not run" |
| The setting zone, lineup order, libero rule, candidate rotations and roles by slot live on `CourtModel` | NFR-R5; the fixture now calls them, and its six files regenerate byte-identical |
| **The fall is split at `serveContact`: before is the formation up to contact, after is `setter.convergence_window_seconds` past it** | approved by the developer 2026-12-12: a back-row setter runs at the serve. "Before" reaches back to the formation's first frame, not a fixed time, because FR-5 ends formation tracks early (#1's slot track at frame 16 on rally_0001). Without a contact, the old window from the formation's first frame |
| **The fall stays towards the setting zone, not the net** | decided by the developer 2026-12-12 (option A) after net distance was approved and then measured: a front-row setter sliding along the net to the zone falls 1.72 m towards the zone and -0.11 m towards the net (fixture state 3). A setter chasing an off-target pass moves away from the zone (#11 on rally_0001); the setting position names him |
| A candidate not seen after contact has no fall; the falls are then not compared and only the setting position decides | approved with the above. On rally_0001 slot 5's tracks end before the serve |
| A formation first complete after serve contact reports unresolved before measuring | found by the test-author: sparse frames made `identify` raise instead of report |
| **The setting position is vetoed by a back-row runner after serve contact** | approved by the developer 2026-12-12 (option A over making FR-5 keep tracks through the serve). Any analysed-side track but the one being named and the libero's, seen twice in the window after contact, starting behind the attack line and closing on the net by more than `setter.min_runner_close_metres` between half-medians, makes the result unresolved naming it. Identity-free, because the blind spot is a runner FR-5 gave a new id. It vetoes and never names, so convergence still only chooses between the two candidates. On rally_0001 the largest such close is 0.22 m (#17); on fixture state 5 with the setter's run moved to a new id it fires (5.34 m off the net, closing 3.90 m), where without it the slot-2 decoy is named |
| **The veto has its own key, `setter.min_runner_close_metres`, not `setter.ambiguity_margin`** | decided by the developer 2026-12-14, for single responsibility: one compares two candidates' falls, the other judges one track's run. Both 0.5 for now, so no answer moved |
| The libero never vetoes | it can never be the setter; a libero chasing a short ball would veto a correct answer |

**FR-29, serve contact, 2026-12-12.**

| Decision | Reasoning |
|---|---|
| **Serve contact comes from the server's jump, not the ball** | FR-3 is deferred; the receivers' frame-to-frame speeds spike to 3-12 m/s before the serve as tracks fragment, so their reaction cannot time it. Named FR-29 by the developer |
| The jump is measured in box heights, from the foot edge's rise above the lowest foot edge of the preceding `serve.standing_window_seconds` | the server's projected court position jumps metres backwards in the air and cannot show it; box heights are the depth-invariant unit FR-5 uses for one player against himself, so no comparison between players is made in pixels |
| Only a jump taken off from behind the serving baseline (`CourtModel.is_behind_baseline`) counts | a spiker's jump at the net reaches 0.74 box heights; the take-off is the standing observation, because airborne feet project behind the line from inside the court |
| Contact is the jump's highest box top | the box top is the raised hand; on rally_0001 the feet peak at 124 and the hand at 131, the last frame it touches the ball by eye |
| A run needs two airborne observations | one observation is not evidence, as in FR-9 |
| **A standing float serve reports unresolved** | decided by the developer: nothing on this clip to measure a jumpless serve against |
| More than one jump from behind the baseline reports unresolved | rather than guess which was the serve |
| **FR-2 gets `detector.far_margin_metres`, behind the far baseline only** | approved by the developer: the 2 m margin dropped the server mid-jump. Only the far team serves |
| **Schema 0.3.0: `serveContact`, and `trackId` nullable** | approved by the developer; FR-10 must read the contact from the file, not import FR-29 |
| The writer always writes the current version | found by the test-author: a 0.2.0 file written back stayed labelled 0.2.0 while holding `serveContact` |

**Section 13's design, 2026-11-30 and 2026-12-02.**

| Decision | Reasoning |
|---|---|
| **Every comparison between players is made in court metres, never in pixels** | the supervisors' requirement, and the only way a comparison means anything |
| **The analysed team is resolved by court position, not by configuration** | only the far team serves, so the analysed team is the near, receiving side |
| **No near-side player is behind the near baseline at serve contact** | a free self-check on stage B |
| **The libero's slot narrows the rotation to two candidates, not one** | the two middles are interchangeable in the lineup order, and the back-row constraint eliminates neither. Checked against `CourtModel.rotate`: a libero in slot 6 is consistent with the setter in slot 1 **or** slot 4 |
| **The two candidates are always three slots apart, so one has a front-row setter and the other a back-row setter** | the pairs are (1,4), (2,5) and (3,6), so the movement comparison only has to separate two players who start about 4.5 m apart in depth |
| **The setter arrives at the setting position, not on a point** | rank by how far they travelled, never by how near they end up. Measured: ranking by arrival picks the decoy in five of six states |
| **Nothing converging is itself evidence** | it happens only when the setter starts at the setting position, so it names the other candidate |
| **Net distance cannot separate the setter from the opposite at serve receive** | so FR-10 is a movement comparison, not a threshold |
| **The 5-1 lineup order is fixed: setter, outside, middle, opposite, outside, middle** | one known role names all six |
| **All six roles are derived from the rotation offset, never looked up** | there is no roster |
| **The lineup order and the libero rule live in `courtmodel`** | sport rules (NFR-R5) |
| **Jersey numbers are a within-clip re-identification handle, nothing more** | six players need telling apart, not reading |
| **A fixture validates its own preconditions** | `formation_violations` returns every way the formation breaks the overlap rule, and the builder raises if it is non-empty |

---

## 7. Open decisions

| Decision | Blocks | Note |
|---|---|---|
| **Nothing writes untracked `observations`** | the FR-2 → FR-5 handoff, FR-21 | schema 0.3.0 made `trackId` nullable (2026-12-12); FR-2's CLI still needs `--write`, and FR-5's CLI still reads a detections file |
| **`setter.min_runner_close_metres` is measured on no run** | FR-10 | 0.5 sits above rally_0001's largest non-runner close, 0.22 m, and below the fixture runner's 3.90 m. No back-row run on footage yet; the back-row-setter clip is the test |
| The band margin sits exactly on the measured net | FR-4 | `court.side_line_band_margin_pixels` 10.0 against the net 10 px outside the band on rally_0011; a net further out is refused by the band rather than the span check, with a different note. Accepted by the developer 2026-12-14 |
| **FR-29 cannot see rally_0011's server** | FR-29, FR-10 on any clip framed like rally_0011 | found 2026-12-14. The server stands above the LED banner; once airborne (about frame 128) his legs are behind it, so YOLO's box ends at the banner's top edge (row about 178). That projects 29 m out, past `detector.far_margin_metres` (26 m), and the box is 87-119 px tall, under `detector.min_box_height_pixels` 150. FR-2 drops him twice over; his track 14 ends at frame 120 and FR-29 finds no jump. By eye: airborne 126-148, ball at the hand at 140. **Since 2026-12-14 FR-2 returns his cut-off boxes as continuations and FR-5 can extend a track with them, but his track still breaks at take-off on colour: standing he reads (-6, 18), airborne (-11, 44) to (-8, 47), and with his arm raised (frames 131, 139) (0, -5), 24-31 from his reference against `track.max_colour_distance` 20** |
| **FR-8 leaves rally_0011's #24 without a team** | FR-9 on rally_0011 | found 2026-12-14. Near-team tracks spread along a* from (12, 12) to (62, 13) on this clip; #24's track 5 reads (62, 13), 26.0 from the near colour (36, 12) against `teams.max_colour_distance` 25, and 69 from the far colour. With five teamed receivers FR-9 finds no window of six. An absolute radius cannot see that the nearest team is unambiguous |
| **FR-9's earliest still window is not the formation at serve contact** | FR-9, FR-10 | found 2026-12-14 on rally_0011. The receivers stand still from frame 16 to about 95, then rearrange before contact: #24 runs from right-front to left-front (frames 100-125). FR-9 takes frames 16-45 and slots #11 front-left (slot 4); at frame 136 he stands mid-net with #24 to his left and #17 to his right. Anchoring the window at FR-29's contact needs FR-29 to see the serve |
| **FR-5 swaps #11 and #17 on rally_0011** | FR-9, FR-10 | between frames 45 and 118 tracks 6 and 7 exchange the two players, both USA, so the colour gate cannot stop it (section 7's "swaps within a team"). #11's track used by FR-9 ends at frame 130, so FR-10 cannot see him after contact |
| **rally_0011 is rotation 6: #11 sets from slot 6, the libero in slot 5** | validating FR-9 and FR-10 | stated by the developer 2026-12-14, overruling this file's first reading (#11 front-row by the overlap rule at frame 136). By `CourtModel.roles_by_slot(6)`: setter 6, libero 5, outsides 1 and 4, opposite 3, middle 2. Serve contact is about frames 142-146 by the ball's flight (dig at 154-156). The still stance FR-9 takes (16-95) is the wait before the whistle, which need not be legal; the team moves into its formation at 100-130. Even in the still stance FR-9's best labelling puts the libero in slot 6 (rotations 1 or 4 only), where the rotation-6 labelling has front-row #1 about 0.1 m behind the libero, a margin within measurement error: FR-9 prefers the wide-margin labelling and real formations sit on the line |
| A lone still spectator can be FR-2's occluding edge | FR-2, FR-5 | the camera is static, so a seated spectator past the far margin is on one row in every frame and can be an edge by himself (found by the test-author 2026-12-14). His boxes become continuations, which FR-5 must never start a track from; on both clips the board's pile-up wins. Accepted by the developer 2026-12-14: no minimum |
| Boxes wide of the court never set FR-2's edge | FR-2 | only boxes within the court's width count toward the occluding edge, though the board runs wider. Kept that way by the developer's decision 2026-12-14 |
| `discarded_observations` now includes continuations | FR-5 | a discarded track's continuations are counted with its detections, so the note "every one of N detections stayed unconfirmed" can under-report. Found by the test-author 2026-12-14 |
| FR-5's validation messages call a continuation "a detection" | FR-5 | the shared validator's wording; a message naming the continuation would point to the right input |
| A libero fragment FR-8 did not mark LIBERO still vetoes | FR-10 | the skip goes by role. Asserted by a test, accepted by the developer 2026-12-14 |
| **FR-10's "before" has no time limit** | FR-10 | it runs from the formation's first frame to contact, so a clip that opens on a walk-in puts the walk into the start median. Accepted by the developer 2026-12-12 until a second clip shows it |
| **A jumpless serve is not handled** | FR-29, any clip with a standing float serve | reports unresolved by decision, accepted 2026-12-12 until a clip with one exists; FR-10 then falls back to the window from the formation's first frame. The hand's highest point while behind the baseline is the candidate method, unmeasured |
| **FR-29 is measured on one serve** | every clip after the first | the 0.15 threshold sits between 0.109 standing and 0.20 airborne on rally_0001's server only |
| **A null `trackId` is accepted in a 0.2.0 file** | the reader | 0.2.0 required it set; the reader does not branch on version. Accepted by decision 2026-12-12 |
| **`sample_clip.json` is schema 0.1.0** | nothing | kept as an example of a refused version, by decision 2026-12-12. No test reads it |
| **FR-5 fragments tracks mid-rally** | stage E, anything after serve receive | the cost of the colour gate: 66 tracks on rally_0001 against 31, all of the extra after frame 120. A USA attacker at the net went through three ids in ten frames. Serve receive is untouched. Rejoining fragments within a team needs something colour cannot give — jersey numbers (stage G) or pose |
| **Swaps within a team are not addressed** | stage E | two USA players crossing share a colour, so only motion separates them, as before |
| **A track that starts under overlap locks onto the wrong colour** | FR-5 | its reference is the median of its own readings, so if the first readings come through another body, correct ones are refused until they outnumber them. Nothing claims or tests otherwise |
| **The clip contains a rally cut at frame 421** | rally clip extraction, FR-1 | the clip extraction tool left 31 frames of the next rally on the end. FR-5 broke every track there, correctly — the implied speeds are 10 to 40 box heights per second. FR-1 does not check for this, and phase correlation cannot see it because the camera does not move. **Decided 2026-12-10: FR-1 will not detect cuts.** FR-5 closing every track at a cut is the accepted behaviour |
| **A player in the air has no court position** | FR-10's features, FR-8 | the setter jump-sets, so the feature that matters most is measured at the one instant the floor homography is least valid: a 0.4 m jump displaces the foot point 2.1-3.0 m. The displacement inverts to a height now that the camera is recovered, so the true ground position is recoverable once a player is known to be airborne. Orientation features are angles and barely care |
| **The camera recovery is not in the repo** | anything that needs height | focal length, pose and camera height come out of the stored homography in about forty lines of pure Python, with two independent focal estimates agreeing to 2.5% as a self-check. It belongs in `src/calibration` as an extension of FR-6/7, or nowhere |
| **FR-5 reports confidence but nothing acts on it** | FR-21 | exit code 0 means some track survived, not that the tracks are trustworthy: the stills run exits 0 at confidence 0.0. FR-6/7 has `calibration.min_confidence`; FR-5 has no equivalent. Better set once in the runner for every stage than copied into each |
| **FR-3, ball detection, deferred** | the set contact moment | YOLO's `sports ball` class finds zero to one per frame across the 20 stills. Nothing in section 13 uses the ball, but RQ1 names ball tracking explicitly and the contact moment has to come from somewhere |
| **`requirements.txt` declares neither OpenCV nor ultralytics** | a fresh clone, the examiner | the file holds a partial pip freeze — `iniconfig`, `packaging`, `pluggy`, `Pygments`, `pytest` twice, `PyYAML`. A fresh clone can run the pure-Python tests and not FR-2 or FR-4. **Left as is by decision, 2026-12-10**; it stays open because the examiner will still hit it. The working set is in `.venv`: Python 3.12, torch 2.15.0, ultralytics 8.4.232, opencv-python 5.1.0, numpy 2.5.5, PyYAML, pytest |
| **Commits `6e06ca5`, `cc032a2`, `42a7eab` and `1c3ae61` have no `Co-Authored-By` trailer** | the methodology chapter, the supervisors' agent condition | `tests/test_track.py` in the first and `tests/test_teams.py` in the second were written by the test-author agent (Claude Opus 5.5), which CLAUDE.md requires the commit to record. `42a7eab` likewise holds `tests/test_rotation.py`, `test_setter.py`, `test_serve.py` and additions to four more, all by the test-author. All three are pushed, so amending means rewriting `main`. `AGENTS.md`'s usage log names each commit and the agent, which preserves the evidence without a rewrite. `1c3ae61` holds `tests/test_court.py` and `tests/test_setter.py` changes by the test-author too. Four times now. **Decided 2026-12-14 by the developer: the trailer rule stays**; the log does not replace it |
| **Model weights are not versioned** | reproducibility, the examiner | `yolov8m.pt` is 52 MB fetched from GitHub at first use, not in git and not pinned. `YoloDetector.describe()` reports the resolved path and size; pinning the ultralytics version in `requirements.txt` and recording a checksum is the rest |
| **A detected line's extent can run past the corner it defines** | FR-6/7, FR-4 | on rally_0001 the right sideline spans `(1258,702)` to `(1090,244)`, 93 px beyond the far corner at `(1124,337)`. Harmless because corners come from infinite-line intersections and the extension is nearly collinear; a non-collinear one would rotate the sideline and move both corners with nothing reporting it |
| **Frame decoding is duplicated per component** | nothing yet | `src/court/images.py` and `src/detect/images.py` are near-identical. Decoding knows nothing about courts or players; it is infrastructure, and it belongs in a shared component rather than copied into every stage that needs frames |
| **FR-2 indexes detections by position, not by true frame number** | any dataset built from stills | twenty stills sampled every 22 frames become frames 0-19, so the indices do not match the clip. Fine while the sampling is recorded elsewhere, wrong the moment two samplings meet |
| **Is the analysed team always the near side across the corpus** | stage B, `Team.isAnalysed` | teams swap ends between sets. If ends can swap, the receiving side is still identifiable per clip and the rule becomes "analysed = receiving", which is the same thing stated more robustly |
| **Direction of the lineup-to-slot mapping** | stage F | pinned in code two ways. What remains unverified is only whether a real lineup sheet is written that way. **The consequence of getting it wrong is known**: reversing it swaps every outside with every middle while leaving the setter in place, so it produces a fully plausible assignment that no structural property detects |
| **A seventh still person on the near side blocks every serve-receive window** | FR-9, every clip after the first | "exactly six" is the rule, and FR-2 found seven near-side people in one frame of rally_0001. A ball retriever FR-8 gives the near team, standing still through serve receive, leaves FR-9 unresolved. Did not happen on rally_0001 |
| **FR-9 cannot reject six tracks that are not a formation** | FR-9, FR-10 | the overlap rule admits a legal labelling for any six positions, so a wrong six resolves too; only a low score says so, and nothing acts on confidence (see FR-5's row) |
| **The shipped serve-receive window does not fit the serve-receive fixture** | FR-9's tests, FR-10's | the fixture holds its formation for 11 frames and `rotation.reference_window_frames` is 30, so the shipped config finds no window on five of its six states and the tests use a shorter window. Either the fixture holds longer, or the window is a property of footage not of the fixture |
| **Which of #1 and #8 is in slot 3 and which in slot 5 on rally_0001** | stage F | both labellings are legal; FR-9 reports the runner-up and confidence 0.40, and `--write` leaves both slots empty. FR-10 names the setter anyway and gives #1 and #8 role UNKNOWN: one is the outside, the other the opposite |
| **FR-10's confidence does not include FR-9's** | FR-21 | the dataset carries no confidence, so FR-10's 0.55 on rally_0001 says nothing about FR-9's 0.40. **Decided 2026-12-12 by the developer: the runner (FR-21) carries each stage's confidence and takes the minimum along the chain**, not a schema field. Open until FR-21 exists |
| **FR-10's convergence window is split at serve contact since 2026-12-12; history** | — | closed. FR-29 finds contact (frame 131) and FR-10 reads it. Before that the window started at the first frame holding every slotted track and runs 3 s. On rally_0001 that is frames 0-90 and serve contact is about frame 130, so the convergence route measured pre-serve shuffling and the setting-position route gave the (correct) answer. A back-row setter penetrates only after the serve, so on a clip whose formation holds longer than the window, convergence sees nothing and the answer rests on the start positions. Needs serve contact, which nothing finds; the ball is deferred (FR-3) |
| **Whether a clip can lack a libero on court** | stage E | decided 2026-12-12 for FR-10: no libero in a slot reports unresolved, no fallback. Still open whether such clips exist in the corpus, and how many |
| **Does the libero always stand in for a middle** | stage E | convention is the middle, and that convention is what makes the libero slot narrow to two candidates rather than six |
| Variable-frame-rate footage | RallyClip | timestamps are `index / frame_rate`, correct for CFR and silently wrong for VFR. FR-5 sidesteps it by taking timestamps rather than a frame rate |
| `clip.metadata().id` is the file stem | dataset files | correct and unique, but unwieldy, and it lands in every dataset file |
| Bounding-box reference point | FR-2, FR-5 | settled in practice: bottom-centre is projected to court metres, box centre is matched on. The two serve different purposes and both are now in code |
| Ground-truth representation | evaluation, **and the machine learning** | FR-15 has nothing to compare against and the ML nothing to train on. Likely a `GroundTruthLabel` type; `notation.parse_rotation` is the parser for hand-written labels. Every label is hand-made |
| `PoseKeypoints.confidences` structure | the pose stage | flat array, not tied to its points. The schema has nowhere to put keypoints at all, so this bumps with whatever else is pending |
| **The torso band reads the floor under a lunging or crouching body** | FR-5, FR-8 | the band is a fixed fraction of the box, so a wide lunge puts beige floor in it, which reads as yellowish (8, 25). FR-8 refuses these as side conflicts; FR-5 matches on them |
| **FR-5 still mixes teams in a few tracks** | FR-8, stage E | the colour gate's "0 mixed tracks" was measured by counting clear red and yellow readings. By eye, track 28 holds a Brazil player then a USA player, track 15 a USA player, a Brazil player and the libero, track 55 Brazil then USA. FR-8 calls 15 and 28 blends; 55 reads as no team colour |
| **FR-2 is not bit-reproducible run to run** | reproducibility, the examiner | the same frames gave 4513 and 4515 detections on two runs, so FR-5 gave 66 and 67 tracks with different ids. Track ids in this file refer to the 66-track run |
| A track whose median is exactly on the net | FR-8 | gets side `None`: no side conflict check, left out of team colours, coverage and the libero search. Untested and unclaimed |

Closed since the last revision:
- **`court.merge_tolerance_pixels` widening the side-line band**: the band has
  its own key, `court.side_line_band_margin_pixels`, since 2026-12-14.
- **FR-4's confidence capping FR-6/7** (2026-12-14): FR-6/7's confidence is
  its held-out agreement; FR-4's only gates at zero. rally_0011 resolves at
  0.78-0.79, rally_0001 at 0.82 (was 0.515, capped by FR-4). See section 6.
- **`court.*` keys accepting `true` and truncating floats**: every key FR-4 and
  its Hough seam read is validated as FR-9's are since 2026-12-14 — type
  (booleans refused), finite, range — raising `CourtError` naming the key.
- **FR-4 mislabelling rally_0011 while reporting it resolved** (found and fixed
  2026-12-14): the far baseline merged into the net at tolerance 14, side lines
  leaning opposite ways shared a group, and a wrong set of horizontals fitted
  one camera. All four samplings of rally_0011 and both of rally_0001 now label
  correctly, checked on the overlay; see section 6's FR-4 rows.
- **`setter.ambiguity_margin` having two meanings**: the runner veto got its
  own key, `setter.min_runner_close_metres`, by decision 2026-12-14.
- **How serve contact is located**: it is not; the earliest window of six still
  analysed tracks stands in for it, built 2026-12-11 (section 6).
- **FR-8 choosing the libero by majority**: accepted by decision, 2026-12-11.
  The libero colour is the pooled median of the near side's off-line colours,
  so a stranger seen longer than the libero would win; on rally_0001 the libero
  dominates.
- **The floor wiper given the near team**: irrelevant by decision, 2026-12-11.
  Wipers come on only after the rally is over, so they fall outside every window
  stages C and E look at.
- **How stage B gets colour**: through the data; FR-8 has no seam.
- **Cross-team identity swaps in FR-5**, by the colour gate (section 6) —
  mostly; see "FR-5 still mixes teams" above.
- **ultralytics could not install in `.venv`**: it is now a native arm64 Python
  3.12 from arm64 Homebrew. The old x86 venv is kept as `.venv-x86-backup`,
  gitignored.
- **`yolov8m.pt` untracked in the root**: `.gitignore` now holds `*.pt` and
  `.venv*/`.
- **Whether FR-1 should detect cuts**: no, by decision. The rally cut row above
  stays as a fact about the reference clip.

Closed earlier: "who sets `Team.isAnalysed`", the four 0.2.0 schema bumps, and
the origin-corner question.

---

## 8. Rules for generated code

`CLAUDE.md` is the operative version of this section for Claude Code sessions.
Hold the assistant to these in every chat.

- Complete files only. Never fragments, never "rest unchanged".
- **State the line count of every file handed over**, and check it after
  pasting. On 2026-12-07 a file arrived missing one constant and the error named
  only the first missing symbol; the empty-file check below cannot see a partial
  paste.
- No hardcoded thresholds — everything from the config object (NFR-R4).
- Sport geometry only in `CourtModel` (NFR-R5). A fixture that needs a piece of
  geometry `CourtModel` does not yet own keeps it in **one function**:
  There is no live case: `serve_receive_5_1.setting_zone_centre` moved to
  `CourtModel` on 2026-12-12.
- No imports between stages; no circular imports (NFR-R6). Config is reached
  through a per-stage `ConfigLike` Protocol, and data through a per-stage
  Protocol where it helps. The CLI module is the only place a component may
  import the loader, and no CLI may import another stage.
- Docstring on every public function; README per component (NFR-R7).
- A `__main__` CLI entry per stage, with `main` in an importable module so the
  tests can call it with an argv list (NFR-R1).
- Tests in the same turn, separate file, runnable with no video and no other
  stage (NFR-R8). Assert messages, not just exception types. Request an optional
  dependency through a fixture, never `pytest.importorskip` at module level —
  **and never import a seam module at the top of a test file either**.
- **A fixture's claims are tested too, and the tests are mutation-checked.**
  Break the thing the tests cover and confirm they go red. See section 11.
- Third-party libraries behind their seam only: **OpenCV in `src/clip/source.py`,
  `src/court/hough.py`, `src/court/images.py`, `src/detect/images.py` and
  `src/track/appearance.py`** (the last used to be reserved for
  `src/teams/appearance.py`); YOLO in `src/detect/yolo.py`; PyYAML
  in the config loader (NFR-R2). `tests/test_conventions.py` asserts this,
  separately for module-level imports (NFR-R8) and for any import at all.
- Deliver generated files as downloads, not as code to retype. Hand-transcribing
  cost six typos on 2026-11-20, six more on 2026-11-24, two empty files and four
  other defects on 2026-11-25, a mistyped filename (`calibraton.py`) and a
  partial paste on 2026-12-07. After any batch of pastes, run
  `find src tests -name "*.py" | xargs grep -c . | grep ':0$'` for empty files,
  and compare `wc -l` against the stated counts for partial ones.
- The repo is public at `github.com/LeventeSohar/setter-analysis`. Pointing the
  assistant at it beats pasting files — **but only when it is pushed.** FR-4 sat
  unpushed for twelve days and blocked three pieces of work.

---

## 9. Updating this file

**Instruction to the assistant reading this file:** keep it current without
being asked.

1. **During a module chat** — whenever a turn settles something this file
   records, say so in one line and give the exact replacement lines. Do not wait
   for the end of the chat and do not restate the whole file.
2. **At the end of every module chat** — produce the full updated CONTEXT.md,
   ready to overwrite. Bump `Last updated`. Bump `Schema version` only if the
   dataset file changed, and note what changed in section 10.
3. **If asked for code while this file is stale** — say so before writing
   anything.
4. **Mark a stage done only after running it.** See section 11.
5. **Correct this file the moment a claim in it is found false**, in the same
   turn, naming what it used to say.
6. **Rule 1 is not a substitute for rule 2.** Between 2026-12-02 and 2026-12-07
   four separate correction documents accumulated against this file while the
   file itself went unchanged, and seven of its claims drifted false. It then
   happened again, smaller: FR-2 and FR-5 both landed on 2026-12-10 against a
   file that said FR-2 had not started. Replacement lines are for a turn; the
   full rewrite is for the end of the chat.

---

## 10. Changelog

| Date | Change |
|---|---|
| 2026-11-10 | File created. Nothing implemented yet. |
| 2026-11-17 | Dataset schema 0.1.0 implemented: 12 tests, `sample_clip.json`. |
| 2026-11-21 | `CourtModel` implemented: 102 tests. Coordinate system, slot layout, team-relative LEFT/RIGHT, out-of-line clamping and the 5-1 convention settled. |
| 2026-11-21 | Reference clip checked by eye. Left/right convention confirmed; camera measured static. |
| 2026-11-24 | 5-1 rotation fixture: six files, 148 tests. Lineup convention settled. |
| 2026-11-24 | Rotation text notation: `notation.py`, `slot_grid`, 28 tests. |
| 2026-11-24 | `RotationClassifier` implemented (FR-9): 55 tests. |
| 2026-11-24 | **Audit against the working copy.** Four entries were wrong; the recorded total of 412 was 345. See section 11. |
| 2026-11-24 | Config loader implemented for real: 77 tests. `python -m src.rotation` runs, having crashed on `ModuleNotFoundError: src.config`. |
| 2026-11-25 | **`RallyClip` implemented (FR-1):** `src/clip/`, 61 tests. Decoder seam, lazy OpenCV import, reports-not-raises validation, header-count distrust, computed timestamps, 0/1/2 exit codes. |
| 2026-11-25 | **Module-level `pytest.importorskip` found to skip the whole file.** `test_clip.py` was silently contributing nothing without OpenCV. |
| 2026-11-25 | **`CourtLine` added to `CourtModel`:** seven named lines and their accessors. |
| 2026-11-25 | **`CourtDetector` implemented (FR-4):** `src/court/`, 84 tests, 11 config keys. First attempt labelled the DECATHLON banner as the far baseline while reporting confidence 1.0; the overlay showed it. |
| 2026-11-30 | **Supervisor meeting.** Player identification re-specified; agents approved subject to documentation. |
| 2026-12-02 | **Section 13 written: the player identification pipeline.** FR-10 moves from "blocked on evidence" to designed. |
| 2026-12-02 | **`tests/fixtures/serve_receive_5_1.py` written.** Two of its claims were corrected within the hour: the libero's slot narrows to two candidates, not one, and the first version put the setter on the zone's exact centre so the decoy tested nothing. |
| 2026-12-06 | **`tests/test_serve_receive_fixture.py`: 229 tests.** Mutation run killed four of five; the survivor — flipping the lineup-to-slot sign — needed a fact from outside the code to close. |
| 2026-12-06 | **`tests/test_conventions.py` written.** Mechanical NFRs asserted every run, with staleness-checked allow-lists. |
| 2026-12-06 | **Second audit, by writing that file.** Three section 2 claims were false. |
| 2026-12-07 | **Schema 0.2.0.** `calibration` optional; `courtLines` labelled; `CameraModel` and `missingLines` added; `PlayerRole` holds all court roles; `Player` gains `slot`. 0.1.0 dropped. |
| 2026-12-07 | **`CourtCalibration` implemented (FR-6, FR-7):** 79 tests, 2 config keys. Confidence comes from cross lines held out of the fit. |
| 2026-12-07 | **The vertical slice verified on rally_0001.** Settled by the net post's base landing within ~3 px of the projected centre line — a check sharing no inputs with the thing verified. |
| 2026-12-07 | **Third audit, against a fresh clone of `4d12543`.** Seven claims false, in both directions. A live regression found and fixed: the suite had stopped collecting without OpenCV. |
| 2026-12-10 | **`PlayerDetector` implemented (FR-2):** `src/detect/`, 44 tests, 3 config keys. Confidence cannot separate crowd from players; the homography can. Filter order corrected after reading the output. |
| 2026-12-10 | **The camera recovered from the stored homography**: 8.13 m above the floor, 39.5 m behind the baseline, two focal estimates agreeing to 2.5%, and box heights predicted to within YOLO's measured range. Not yet in the repo. |
| 2026-12-10 | **`PlayerTracker` implemented (FR-5):** `src/track/`, 43 tests, 3 config keys. Association in box heights, optimal assignment, constant-velocity prediction. A synthetic run built from the recovered camera found the design wrong before it shipped; see section 11. |
| 2026-12-10 | **`CLAUDE.md`, `AGENTS.md` and `.claude/agents/test-author.md` written**, and CONTEXT.md committed to the repo root so Claude Code can import it. |
| 2026-12-10 | **`requirements.txt` rewritten.** It declared neither OpenCV nor ultralytics, so a fresh clone could not run FR-2 or FR-4 at all. See section 7. |
| 2026-12-10 | **1059 tests passing** (1029 + 30 skipped without OpenCV), 31 config keys with 6 unset. |
| 2026-12-10 | **Audit against the working copy, fourth.** `src/track`, `tests/test_track.py`, the agent definition and the `requirements.txt` rewrite were recorded as done and were not in the working copy or git history; the suite was 1010 tests and the config 28 keys. |
| 2026-12-10 | **FR-5 rebuilt** from section 6: `src/track/`, `tools/track_players.py`, 111 tests written by the test-author agent, 35 mutations all killed after two survivors were closed. First run on consecutive real frames: 4515 detections, 31 tracks. Found a rally cut at frame 421 and identity swaps in the net cluster. **1127 tests passing** (1097 + 30 skipped without OpenCV), 31 config keys with 6 unset. |
| 2026-12-10 | **`.venv` rebuilt as native arm64 Python 3.12**; `*.pt` and `.venv*/` gitignored. Decided: FR-1 does not detect cuts; `requirements.txt` stays as is for now. |
| 2026-12-10 | **FR-5 stops cross-team swaps with a torso-colour gate**, by the developer's decision, reversing "appearance is FR-8's". `src/track/appearance.py` added, 4 config keys. Gate swept 15-40 on all 452 frames and set at 20; frame 201 checked by eye. The cost is fragmentation: 66 tracks. `test_track.py` rewritten by the test-author agent, 199 tests; 29 mutations all killed. **1219 tests passing** (1180 + 39 skipped without OpenCV), 35 config keys with 6 unset. |
| 2026-12-11 | **Committed and pushed as `6e06ca5`**: FR-2, FR-5 with the colour gate, `tools/`, the working agreement, `AGENTS.md`, this file and the test-author definition, in one commit by the developer. Recorded without the `Co-Authored-By` trailer; see section 7. Full rewrite of this file against that commit: section 2's test table now gives tests and lines separately, `test_config.py` is 96 tests (was recorded as 92) and `src/detect/README.md` 76 lines (was 137). |
| 2026-12-11 | **`TeamSeparator` implemented (FR-8):** `src/teams/`, 2 config keys (one new, one set), `tools/track_players.py --tracks`. Radius swept 20-35 and set at 25. Every verdict checked on crops from the real frames: the first version's side-disagreement note named three tracks and all three were wrong, so it became a refusal. `tests/test_teams.py` written by the test-author agent, 103 tests; it found a false "no libero" note, now fixed. 37 mutations all killed. **1325 tests passing** (1286 + 39 skipped without OpenCV), 36 config keys with 5 unset. |
| 2026-12-11 | **A mutation run reported false kills**, from stale bytecode; see section 11. FR-5's 29 mutations rerun with bytecode off: all still killed. |
| 2026-12-11 | **FR-9 serve-receive extension (section 13 stages C and D).** Earliest window of six still analysed tracks; 720 assignments scored against the overlap rule; runner-up reported. Main moved to `src/rotation/cli.py` with 0/1/2 exit codes; README written; two allow-list entries cleared. Config validation fixed after the test-author showed a NaN margin returned wrong slots as resolved. `tools/track_players.py --dataset` writes the **first real dataset file**, and `python -m src.rotation` resolves rally_0001 at confidence 0.40. `tests/test_rotation.py` rewritten by the test-author agent, 178 tests; 39 mutations all killed after two survivors were closed. 1 config key. **1449 tests passing** (1410 + 39 skipped without OpenCV), 37 config keys with 5 unset. Not committed. Section 2 had no `src/rotation` entry; added. |
| 2026-12-11 | **Committed and pushed as `cc032a2`** by the developer: FR-8, the libero and floor-wiper decisions, and this file. Without the `Co-Authored-By` trailer; see section 7. Suite rerun on the commit: 1325 passed. |
| 2026-12-14 | **Committed and pushed as `42a7eab`** by the developer: FR-9's serve-receive extension, FR-10 with the runner veto, FR-29, schema 0.3.0, FR-2's far margin. Without the `Co-Authored-By` trailer; see section 7. |
| 2026-12-14 | **FR-5 extends tracks with FR-2's continuations**, by the developer's decision. First built offering them to any unmatched track: on rally_0011 38 tracks took 5263, none last seen behind the far baseline, a seated spectator keeping each alive to the end, and FR-8's far colour moved from (-5, 31) to (-1, -5). Two rules followed: only a track last *detected* behind the far baseline is offered one, and a track closes `track.max_missing_seconds` after its last detection. Then 24 are taken, 131 of 133 tracks are unchanged and FR-8's output is identical. Continuations never start or confirm a track, stay out of the reference colour, and their margins and colour refusals count like any match. **FR-29 still finds no serve**: the server's track is refused on colour at take-off (below). `tests/test_track.py` to 246 tests by the test-author agent. 15 mutations all killed after two survivors were closed. **2360 tests passing** (2276 + 84 skipped without OpenCV). Not committed. |
| 2026-12-14 | **FR-2 returns boxes cut off by a board behind the far baseline as continuations**, by the developer's decision, for FR-29 on rally_0011. The occluding edge is found per call; 2 config keys (`detector.occluder_row_tolerance_pixels` 5.0, raised from a first 4.0 that lost the server's raised-hand frame 139 at 180.08 px; `detector.min_occluder_frame_fraction` 0.5). Detections unchanged. Edge 176-177 on rally_0011, 209 on rally_0001; the server is a continuation at every detected frame 133-147, checked on the frame. Also: test_calibration.py's malformed-check test asserts its messages (2 mutations killed). `tests/test_detect.py` to 90 tests by the test-author agent; it found a lone still spectator can be an edge by himself, which the guard's message denied (message corrected; open in section 7). 10 mutations: 9 killed, 1 equivalent. **2313 tests passing** (2229 + 84 skipped without OpenCV), 49 config keys with 4 unset. Not committed. FR-5 does not use continuations yet. |
| 2026-12-14 | **The side-line band gets its own key, `court.side_line_band_margin_pixels`** (10.0, the value it had), by the developer's decision for single responsibility; `court.merge_tolerance_pixels` now only clusters fragments. No answer moved: rally_0011 0.776-0.794, rally_0001 0.820 through FR-6/7. `tests/test_court.py` to 316 tests by the test-author agent, which also rewrote `tests/test_calibration.py`'s stale module docstring. 8 mutations all killed. **2276 tests passing** (2192 + 84 skipped without OpenCV), 47 config keys with 4 unset. Not committed. Decided the same day: the `Co-Authored-By` trailer rule stays. |
| 2026-12-14 | **FR-6/7's confidence is its held-out agreement; FR-4's only gates at zero**, by the developer's decision. Measured first: the held-out lines alone refused all 11 wrong courts the earlier FR-4 produced (worst line 1.3-7.2 m off) and accepted the 3 correct ones (0.10 m at most). rally_0011 now resolves at 0.78-0.79 on four samplings, rally_0001 at 0.82 (was 0.515). An out-of-range FR-4 confidence is a wiring error; the CLI exits 1 on it, 2 on zero. `tests/test_calibration.py` to 99 tests by the test-author agent. 6 mutations all killed. **2239 tests passing** (2155 + 84 skipped without OpenCV). Not committed. |
| 2026-12-14 | **Committed as `1c3ae61`** by the developer: the runner key, FR-4's labelling fixes and split-sample refusal, FR-4's key validation. Without the `Co-Authored-By` trailer; see section 7. |
| 2026-12-14 | **FR-4's split-sample tolerance gets its own key, and every FR-4 key is validated like FR-9's**, both by the developer's decision. `court.max_sample_disagreement_pixels` 5.0, between correct labellings (1.8 px at most) and wrong ones (13.7 px at least). `_read_number` in the detector and `_read_whole` in the Hough seam refuse booleans, non-numbers, non-finite values and (Hough) floats, naming the key. No labelling moved: rally_0011 and rally_0001 as before. `tests/test_court.py` to 280 tests by the test-author agent; it found `court.merge_tolerance_pixels` also widens the side-line band (section 7). 13 mutations, one survivor closed, all killed. **2219 tests passing** (2135 + 84 skipped without OpenCV; the 45 new Hough tests need it), 46 config keys with 4 unset. Not committed. |
| 2026-12-14 | **FR-4 labels rally_0011's court**, which it had mislabelled while reporting resolved. Side lines clustered apart by leaning; a cross line must span the court between the side lines (2 keys); `court.merge_tolerance_pixels` 14 -> 10; and, by the developer's decision, a labelling the even or odd half of the frames does not reproduce is refused. All four samplings of rally_0011 and both of rally_0001 label correctly, checked on the overlay. FR-6/7 still refuses rally_0011 at FR-4's confidence 0.25 (section 7). `tests/test_court.py` to 120 tests by the test-author agent; it found an infinite overhang key switching the check off (fixed). 19 mutations all killed after two survivors were closed. **2058 tests passing** (2019 + 39 skipped without OpenCV), 45 config keys with 4 unset. Not committed. |
| 2026-12-14 | **The runner veto gets its own key, `setter.min_runner_close_metres`** (0.5), by the developer's decision for single responsibility; `setter.ambiguity_margin` now only compares falls. No answer moved: rally_0001 still #11, rotation 2. `tests/test_setter.py` to 293 tests by the test-author agent, with a separate runner constant so the tests can tell the keys apart. 8 mutations all killed. **2020 tests passing** (1981 + 39 skipped without OpenCV), 43 config keys with 4 unset. Not committed. Section 2 still said every piece since `cc032a2` was uncommitted; corrected. |
| 2026-12-13 | **FR-10: a back-row runner vetoes the setting position.** Closes the blind spot the window split exposed: with a candidate unseen after contact, a back-row setter whose run FR-5 gave a new id let the decoy be named. Identity-free, never names, libero exempt. rally_0001 unchanged (largest close 0.22 m). `tests/test_setter.py` to 258 tests by the test-author agent, which also found the no-contact guard dead (removed) and the libero case. 13 mutations all killed. **1984 tests passing** (1945 + 39 skipped without OpenCV). Not committed. |
| 2026-12-12 | **FR-10's convergence window split at serve contact.** Before is the formation up to `serveContact`, after is `setter.convergence_window_seconds` (now 1.5) past it; without a contact, the old window. Distance to the net was approved, measured and dropped for distance to the zone (fixture state 3). The serve-receive fixture writes `serveContact` 10 and its six files are regenerated. On rally_0001 slot 5's tracks end before the serve, so the setting position names #11, confidence 0.66 (was 0.55). `tests/test_setter.py` extended by the test-author agent to 231 tests; it found sparse frames made `identify` raise, now reported. 16 mutations all killed. **1957 tests passing** (1918 + 39 skipped without OpenCV). Not committed. |
| 2026-12-12 | **`ServeDetector` implemented (FR-29):** `src/serve/`, serve contact from the server's jump in box heights, contact at the highest box top. **Schema 0.3.0** (`serveContact`, nullable `trackId`; 0.2.0 still read; 12 fixture files regenerated, only the version and `serveContact` changed). FR-2 gains `detector.far_margin_metres`. 3 config keys. Run on rally_0001 after rerunning FR-2 to FR-8 on all 452 frames: contact frame 131, server track 10, rise 0.37, confidence 1.0; the hand is on the ball at 130-131 by eye. `tests/test_serve.py` (71) and additions to `test_dataset.py`, `test_detect.py`, `test_courtmodel.py` written by the test-author agent; it found the writer labelling a rewritten 0.2.0 file 0.2.0. 27 mutations all killed. **1903 tests passing** (1864 + 39 skipped without OpenCV), 42 config keys with 4 unset. Not committed. |
| 2026-12-12 | **`SetterIdentifier` implemented (FR-10, stages E and F):** `src/setter/`, libero candidates then fall then setting position, roles from `CourtModel.roles_by_slot`. Lineup order, libero rule and setting zone moved onto `CourtModel`; fixture files regenerate byte-identical. FR-9 gains `--write` / `apply_slots`. 2 config keys added, 1 set. Run on rally_0001: #11 setter, rotation 2, confidence 0.55, confirmed by eye at frames 166-178. Found on the way: serve contact is about frame 130, so the 3 s window ends before the serve, and the "pass begins at frame 70" in section 5 was false. `tests/test_setter.py` written by the test-author agent (177 tests), with 113 tests added to `test_courtmodel.py` and 31 to `test_rotation.py`; it found the dispute bug that broke the chain on 5 of 6 fixture states. 62 mutations all killed; then `disputed_slots()` itself took the one-margin rule (8 more tests, 10 mutations all killed). **1782 tests passing** (1743 + 39 skipped without OpenCV), 39 config keys with 4 unset. Not committed. |

---

## 11. What the audits found, and the rules that follow

### 2026-11-24, the first audit

The working copy was compared against this file. The GitHub remote and the local
copy were byte-identical, so nothing had been lost in transit — the items below
had simply never been written, while this file recorded them as done.

| This file claimed | Reality |
|---|---|
| `src/config/` and `config/default.yaml` implemented, 41 tests | neither existed |
| `io.py` error classes fixed | message still in the base class; all three existing tests passed anyway |
| `__all__` fixed in `courtmodel` | still `Back_Row_SLOTS`, still missing `CourtModel` |
| `.gitignore` anchored, fixtures committed | still `data/`; a fresh clone failed 136 of 345 tests |
| 412 tests | 345 |

**The rule:** a status in this file is a claim about the repo, so it gets written
after the thing runs, not after it is designed. A stage is `done` when its tests
pass *and* its `__main__` runs end to end on a real input; a fix enters the
changelog when the broken behaviour has been reproduced and no longer
reproduces; a test count is copied from pytest's output, never incremented by
hand; a file is in section 2 when it is non-empty on disk.

### 2026-12-07, the third audit

Against a fresh clone of `4d12543`. **Seven claims were false**, including the
schema version, FR-6/7's status, the test count, the config counts, three
READMEs recorded as present, a test file recorded as unwritten, and `src/court`
recorded as unpushed.

**What is new there is the shape of the drift.** The first audit found work
recorded as done that was never done. The third found the opposite as well: work
*done* and recorded as pending, and a config change recorded as applied that was
not. Both directions are the same failure — the file was written from intent
rather than from the repo.

### The rule applies to conditions, not only behaviour

`test_clip.py` was documented as running its unit tests with OpenCV absent; that
claim came from reading the code on a machine where OpenCV was present.

**It happened again on 2026-12-07, in a shape no static check sees.**
`tests/test_court_images.py` imported a cv2 seam at the top of the file, so the
whole file failed to *collect* without OpenCV. It was introduced while moving
code behind a seam to protect the very rule it broke. `test_conventions.py` now
runs collection with cv2 blocked, which is the only thing that catches it.

### The rule applies to output: the check is a picture

FR-4's first version reported `is_resolved: true` with confidence 1.0 while
pointing at an advertising banner. Every number in the JSON was plausible.

**Extended 2026-12-07: a wrong reading of a picture is as confident as a wrong
number.** The calibration overlay looked impossible twice, and both readings
were wrong — the attack lines sit 6 m and 12 m from the near baseline because
`attack_line_distance` is measured from the net, and the banner is the net's
*top*. What settled it was a physical object whose floor position is known
independently of everything the pipeline used: the net post's base stands on the
centre line, and that is where the calibration put it, within about 3 px.

### A fixture is a claim about what a test can catch

`serve_receive_5_1.py`'s first version put the setter on the setting zone's
exact centre, so the decoy it existed to test was picked by the method it was
supposed to defeat. **A fixture gets checked by running the wrong method against
it and watching that method fail.**

### A passing suite is not a suite that can fail

On 2026-12-06 one of five mutations survived: reversing the lineup-to-slot
mapping changed nothing, because it swaps outsides with middles while leaving
the setter fixed. **A surviving mutation is not a coverage gap, it is a property
nobody is asserting.** The right answer was a fact from outside the code — an
explicit table of roles against slots for one worked rotation.

### 2026-12-10: simulate from measured geometry, not from round numbers

FR-5's first design matched players on box-height-normalised distance, justified
by a real measurement: a 0.9 m jump moves a player 0.474 box heights where a
sprint is 0.122 per frame. The reasoning was sound and the conclusion was wrong.

Six players were simulated at 30 fps from the camera recovered out of the
calibration — real homography, real box heights, pixel jitter, one player
jumping. First run: six tracks, every observation held, **and three of the six
contained more than one player.**

The number that had not been computed was the one that mattered. This camera
compresses depth 5.5 times against lateral: two players 5.5 m apart up the court
are 0.484 box heights apart, while two 1.5 m apart sideways are 0.786. A jump is
0.474 and travels along the compressed axis, so a jumper arrives within 0.096
box heights of a teammate 5.5 m away. Box heights survived the jump's magnitude
and not its direction.

**Three lessons.** A measurement that supports a design is not a test of it; the
simulation that could have embarrassed the design is the one worth running.
Build the simulation from the geometry already recovered rather than from
plausible round numbers — round numbers would have put the players somewhere the
flaw does not appear. And when two defensible units fail in opposite situations,
neither is the answer: what resolved it was a third thing entirely, that the two
players are *doing* different things, so a track is matched against where its
own motion says it will be.

The same run also justified the confidence design. It reported 0.000 and named
the reason while still producing the wrong answer, which is the behaviour wanted;
after the fix it reports six correct identities and a worst margin of 0.00
against a median of 1.00, which is why both numbers are reported.

### 2026-12-11: a mutation harness can lie

Mutating a file and restoring it within the same second, at the same size,
leaves Python's bytecode cache holding the mutant: the `.pyc` is validated by
source mtime and size only. In FR-8's run one same-size mutation stayed live
after its restore, and the three mutations after it were reported killed by
*its* failure, not their own. Caught because the full suite failed afterwards
on a file that matched its backup byte for byte. **Run mutations with
`python -B` and `PYTHONDONTWRITEBYTECODE=1`**, and check the passed count that
precedes the failure: three different mutations all failing after exactly 30
passes was the tell.

### The remote is a separate claim

A status in this file is a claim about the working copy. The remote is a claim
that only `git push` makes true. FR-4 was correctly recorded as done on
2026-11-25 and sat unpushed until 2026-12-07, during which every chat pointed at
the repo saw a state twelve days old.

---

## 12. Flagged for review

Not bugs. These are places where the code is subtle enough that a later edit
could break it silently, or where a decision was taken for one clip and has not
been tested on another.

**`src/court/detector.py`, four fragile points.**

1. `_cluster` takes `position_key` as a fourth argument, defaulting to `key`.
   Side lines group by `rho` but are *ordered* by `midpoint.x`. Remove the
   argument and they still group correctly but sort by `rho`, which puts them in
   an arbitrary left/right order — and nothing would fail loudly.
2. The `centres[-1]` recomputation inside `_cluster` is the chaining fix.
   Replace it with `centres[-1] = value` and the 2149-fragment blob returns.
3. `_fit_cross_lines` returns early inside the `for size` loop, which is the
   only thing making it prefer five lines to four. The indentation carries the
   preference rule.
4. `_describe_outlier` has two return paths and the first appends to `text`
   rather than replacing it.

**`src/court/detector.py`, two more since 2026-12-14.**

5. The split-sample check compares lines where they cross the frame's centre
   (`_centre_position`), not by their spanning segments' ends, which move with
   occlusion. Compare the ends and a slightly rolled camera refuses its own
   court.
6. `_spans` takes the *smaller* of the two overhangs. Take the larger and the
   far baseline, whose extent runs past its corner on one side (section 7), is
   refused.

**Two scaling concerns in the same file.** `_fit_cross_lines` is
`O(C(n,k) · C(5,k))`, fine at six candidates and unguarded at twenty. `_extent`
is `O(n²)` over every endpoint pair in a group.

**`src/court/perspective.py`.** The ternary refinement assumes the sum of
squares is unimodal in `c`, which is why a coarse scan runs first. If `c` ever
lands on a search boundary — 0.5 or 400 — the fit has failed in a way the code
does not report.

**`src/track/tracker.py`, three places.**

1. `_forbidden_cost` must stay larger than every legal cost put together, so one
   forbidden pair always costs more than rearranging all the legal ones. Make it
   a merely large constant and an unmatched track will take an illegal partner
   when enough legal pairs exist.
2. The velocity prediction is clamped to the gate. Remove the clamp and a
   velocity read off a clipped box aims the track somewhere it can never reach,
   and the track loses itself rather than coasting.
3. Stale tracks are closed **before** matching. Move it back after and the
   growing gate lets a long-gone track adopt a stranger — this was a real bug,
   caught by `test_a_long_disappearance_closes_the_track`.

**`src/detect/detector.py`.** The filter order is position-then-height and the
comment says why. Reversing it changes no count but makes every rejection reason
wrong, which no test can see as a failure — only the printed counts show it.

**`src/rotation/classifier.py`, two places.**

1. `_speed` compares the medians of the two halves of a window. Compare first
   and last observation instead and one wild reading at a window's edge
   rejects a still player's window.
2. `serve_receive_window` stops at the first window that no longer fits in the
   clip. Allow partial windows at the end and a short tail of six still players
   after the rally becomes the "serve receive".

**`src/teams/separator.py`, three places.**

1. `_assign` checks the side conflict only after a team colour is found. Move it
   first and a blend on the wrong side reports a conflict instead of a blend.
2. `_find_libero` takes candidates with reason `NO_TEAM_COLOUR` only. Widen it to
   blends and a clip without a libero names a contaminated fragment.
3. `_pooled` pools every observation, not one colour per track. Changing it
   makes a retriever seen for a second count as much as a player seen all rally.

**Thresholds tuned against one clip.** Every set `clip.*`, `court.*`,
`detector.*`, `track.*` and `calibration.*` value comes from rally_0001.
`court.max_fit_residual_pixels` is the one to watch: 2.5 px accepts the real
court at 1.078 px and rejects the net at 3.9 px. A second clip is the test.

**`tests/fixtures/serve_receive_5_1.py`, three places.**

1. `SERVE_RECEIVE_NET_DISTANCE` has to be legal under the overlap rule *and*
   wrong under a rank split. Those pull in opposite directions.
2. `SETTER_ARRIVAL_OFFSET` at 0.6 m must stay larger than the decoy's own 0.2 m
   offset, or ranking by arrival starts getting the right answer and the fixture
   quietly stops testing what it exists to test.
3. `setting_zone_centre` now calls `CourtModel.setting_zone_centre`. It used to
   derive the zone itself; keep it a one-line delegation.

**`src/setter/identifier.py`, five places.**

1. The empty-slot check in `identify` runs before the candidates are built. The
   `else` branch that makes an empty candidate slot stand for the disputed
   tracks relies on it: remove the check and a candidate with no tracks crashes
   on `min()` of nothing instead of reporting.
2. The fall rule is tried before the setting-position rule. Swap them and the
   fixture's decoy in slot 2 is named setter in state 5.
3. An empty candidate slot takes the *nearest* start and the *largest* fall of
   the disputed tracks, and no fall if any of them has none. Either the other
   way round lets the known candidate win against a disputed track that may be
   the setter.
4. The "formation complete after contact" check comes before measuring, and it
   is what keeps `_Window.span` from taking `max()` of nothing. The "fewer than
   two observations" note is then reachable only on the fallback path.
5. The runner veto runs only on the setting-position route and skips the
   named track. Run it on the convergence route too and it vetoes the setter
   himself running in; drop the skip and the named player can veto himself.

**`src/serve/detector.py`, two places.**

1. The take-off is the *standing* observation the rise is measured against,
   `run[0][2]`. Use the first airborne one and a jump from inside the court
   counts, because airborne feet project behind the baseline.
2. The contact keys on the box top. Key it on the foot edge and contact moves
   to the feet's apex, seven frames early on rally_0001.

**`src/rotation/classifier.py`, `FULL_MARGIN`.** The runner-up note and
`apply_slots`' dispute share it; giving either its own literal lets the dataset
and the note disagree.

**`tests/test_calibration.py`.** `APPROACH_THRESHOLD` must stay under the
thinnest real approach margin, which `test_the_thinnest_approach_margin_bounds_the_threshold`
pins at 0.90 m. That test carries the only recorded link between the fixture and
`setter.ambiguity_margin`'s ceiling.

---

## 13. Player identification pipeline (plan)

Stage A is now implemented. The rest is the design the supervisors' 2026-11-30
feedback produced, written so the stages can be built in order against it.

The problem: with no roster, no cross-clip prior and no serving branch, every
fact about who is who has to come out of one clip. The way through is that the
5-1 lineup order is fixed, so **one identified player names all six**, and the
libero's contrasting jersey is the cheapest player to identify.

### Stage A — tracks in court metres (`src/track`, FR-5) — DONE

Detection and tracking give, for each player, a position in every frame.
FR-6/7's homography converts the bounding box's bottom-centre point from pixels
to metres. Every stage after this works in metres and never touches pixels.

Output: per track, a sequence of `(frame_index, Point)` in court metres —
already the schema's `observations[].courtPosition`. `Track.reference_position()`
gives the per-axis median, which is what stage C and FR-9 want.

Rebuilt 2026-12-10 and run on all 452 frames of rally_0001. With the colour
gate: 66 tracks, 61 closed stale, 7398 pairs refused on colour. The near-side
players hold their identities through serve receive, checked on the overlay,
and tracks fragment at the net. A few tracks still hold players of both teams;
this paragraph used to say none did. See section 7.

### Stage B — sides, the analysed team and the libero (`src/teams`, FR-8) — DONE

Built 2026-12-11. Per track rather than "six tracks near, six far", which is
what this section used to say: FR-5 fragments tracks mid-rally, so FR-8 judges
each track by its median torso colour, which arrives through FR-5's data. The
team colours are anchored by the halves the tracks stand in; the analysed team
is the near, receiving side, resolved by court position rather than configured.

The **libero** is not "the one of six furthest from the other five by more than
`teams.libero_colour_distance`", as this used to say, but the near-side tracks
whose colour lies off the line between the two team colours and within
`teams.max_colour_distance` of their pooled median. A colour on that line is a
blend read through an opposing body at the net and is never a candidate. With no
libero found, stage E runs on convergence alone.

On rally_0001: team colours (37, 11) and (-5, 37); libero (7, -22) on tracks 2,
25, 46 and 62, all #22 in blue by eye; 22 near and 23 far tracks, of which one
near track is wrong (the floor wiper, see section 7); confidence 0.877.

The self-check "no near-side player behind the near baseline at serve contact"
needs serve contact, so it moves to stage C. FR-8 has its own position check
instead: a team colour whose track's median lies on the other side is refused.

FR-2's note applies directly: one frame of rally_0001 yields seven people on the
near side, and only colour tells a ball retriever from a player.

### Stage C — the serve-receive window (`src/rotation`, FR-9) — DONE

Built 2026-12-11. The earliest window of `rotation.reference_window_frames` in
which exactly six analysed tracks, the libero included, are present and all
slower than `rotation.max_stationary_speed_metres_per_second`; each player's
position is his per-axis median across it. Serve-receive formation is held until
the serve, so the median *is* the formation.

On rally_0001: frames 0-29, fastest track 0.21 m/s. The six boxes drawn on frame
15 are exactly the six USA players on court. (This section used to say the
window was proposed, not verified.)

### Stage D — slots (`src/rotation`, FR-9, extension) — DONE

Built 2026-12-11 as designed: all 720 assignments scored against the pairwise
overlap rule, each margin over `rotation.min_row_margin` or
`rotation.min_slot_margin`, the best taken. Confidence is the smaller of the
best score and its lead over the runner-up.

Two things the design did not anticipate. The rule cannot reject a formation —
any six positions admit a legal labelling — so stage D always resolves six
tracks and only its score can be low. And the best is not always unique: on
rally_0001 the best (0.91) and runner-up (0.51) swap #1 and #8 between slots 3
and 5, so confidence is 0.40 and the result names the disputed slots.

On rally_0001: slot 1 the libero, 2 #11 at the net (the setter, by the jersey
number alone, which the pipeline does not read), 3 #1, 4 #24, 5 #8, 6 #17. The
existing 55 tests' slot recoveries all held under the new method, as section 13
predicted; the file was then rewritten (178 tests).

### Stage E — the rotation offset (`src/setter`, FR-10) — DONE

Built 2026-12-12, with two changes from the plan below, both approved by the
developer: convergence only chooses between the libero's two candidates (no
all-six route), and no libero means unresolved (no fallback). The fall is
measured from half-window medians; when it does not decide, exactly one
candidate starting within `setter.setting_zone_radius` does. On rally_0001: libero
slot 1, candidates slot 2 (#11, 0.67 m from the zone) and slot 5 (disputed, 7.41
m or more), falls 0.16 and 0.00, setter #11 by the setting position, confidence
0.55. Since then the window is split at FR-29's serve contact, frame 131: slot
5's tracks end before it, so the falls are not compared and the setting
position names #11 at confidence 0.66, and no back-row track runs in to veto
it. The plan as first written follows.

**Primary route — the libero.** Its slot narrows the rotation to **two**
candidates, always three slots apart, one with a front-row setter and one with a
back-row setter.

**Second route — convergence**, deciding which of the two is the setter rather
than ranking all six. Over `setter.convergence_window_seconds` after serve
contact, measure how far each track's distance to the setting zone falls, and
how long it stays within `setter.setting_zone_radius`. Rank by the **fall**, not
the final distance. The gap between first and second is compared against
`setter.ambiguity_margin`, ceiling 0.90 m.

When nothing converges, that is the answer: it happens only when the setter
starts at the setting position, so it names the other candidate.

The setting zone's position is court geometry and belongs on `CourtModel`
(NFR-R5); the radius and window are tolerances and belong in config (NFR-R4).

**Both routes run** whenever a libero is found. Disagreement reports unresolved
with both candidates named — the lesson of the FR-4 banner.

**Watch the jump here.** The setter jump-sets, so during the convergence window
the setter's projected court position is displaced by metres along the depth
axis. Ranking by the *fall* in distance is partly protected, because the jump
happens at the end of the approach, but this is the stage where section 7's
airborne correction will first matter.

### Stage F — roles (`src/courtmodel` + `src/setter`) — DONE

Built 2026-12-12 as `CourtModel.roles_by_slot`. Every fixture file's roles come
out exactly, through FR-9's `--write` as well as from the file. On rally_0001:
#24 MIDDLE, #17 OUTSIDE, #22 LIBERO, #1 and #8 UNKNOWN between OUTSIDE and
OPPOSITE. The mapping direction is still unverified against a real lineup sheet.

The offset maps the fixed lineup order onto the slots, so all six roles fall
out. `serve_receive_5_1.expected_roles_by_slot` is the whole of this stage in
one expression and is what the implementation gets tested against; the fixture
files carry the same roles, so the stage can be tested against the file.

The mapping direction is the trap — see section 7.

### Stage G — jersey numbers (`src/teams` or `src/detect`)

Read from the setter's track once identified, used only as a within-clip handle.
Six players need telling apart, not reading, so appearance matching suffices and
digit recognition is optional polish.

### The fixtures

`tests/fixtures/serve_receive_5_1.py` with 229 tests in
`tests/test_serve_receive_fixture.py`. One lineup in six rotational states,
mirroring `rotation_5_1.py` and sharing its synthetic camera. Built on
`CourtModel.nominal_position` and `rotate`, so no court dimension and no
rotation rule is restated.

It holds, and the tests assert:

- a **legal spread formation** that a rank split gets wrong by exactly two
  players
- a **setter that converges**, stopping `SETTER_ARRIVAL_OFFSET` short of the zone
- a **decoy** that ends up nearer the zone centre than the setter, so ranking by
  arrival picks it in five of six states while ranking by approach picks the
  setter, with margins from 0.90 m to 8.25 m
- the **libero marked**, with `candidate_rotations_for_libero_slot` returning the
  two rotations it is consistent with
- `convergence_is_decisive`, false in exactly the one state where the setter
  starts at the setting position

Stages C to F are all testable against it with no footage, no OpenCV and no
other stage.
