# CONTEXT.md

Committed at the repository root. Claude Code imports it from `CLAUDE.md`, so it
is in context from the first turn of every session; in a chat, paste it at the
top. It is the only thing the assistant knows about the repo. If it is out of
date, the code you get back will be wrong — update it at the end of every module
chat (see section 9).

**Schema version:** 0.2.0 · **Last updated:** 2026-12-10

> **Verified 2026-12-10 by running the suite and the stages**, not from memory.
> Every count below is copied from pytest's output and every measurement from a
> run on the reference footage. The previous revision (2026-12-07) was correct
> when written and went stale across two stages, which is what section 9 rule 6
> is about.

> **Corrected later on 2026-12-10, against the working copy.** That
> verification was not of this working copy: `src/track/`, `tests/test_track.py`
> and `.claude/agents/test-author.md` did not exist here, nor in git history,
> `requirements.txt` had not been rewritten, and the suite was 1010 tests with
> 28 config keys. FR-5 was then **rebuilt** from section 6's FR-5 decisions and
> run on all 452 consecutive frames. The counts below are from that rebuild.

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
floor, and those players joined into tracks. FR-1, FR-4, FR-6/7, FR-2 and FR-5
are built and run. The next stage is FR-8, then the FR-9 extension and FR-10.

The goal behind the goal is still a training set. Four things stand between here
and analysing a set direction, and only the first is the stage chain:

1. **Who the setter is** — FR-8, FR-9 stages C and D, FR-10 stages E and F.
2. **When the set happens.** Nothing exists for this and it is half of RQ1. FR-3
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
    io.py            read_dataset, write_dataset, describe, CLI entry
    README.md        EMPTY FILE — NFR-R7 outstanding
  courtmodel/        DONE — court dimensions, lines, attack zones, rotation rules
    __init__.py
    model.py         CourtModel + CourtLine + AttackZone + slot constants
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
                     + Detector Protocol + ConfigLike + DetectError      351
    yolo.py          YoloDetector — a YOLO seam                          113
    images.py        load_frames + FrameError — a cv2 seam                50
    cli.py           main + describe; the composition root               132
    README.md                                                            137
  track/             DONE — PlayerTracker (FR-5), REBUILT 2026-12-10; the
                     first version was recorded here but never existed on disk
    __init__.py      exports the stage and its vocabulary                 21
    __main__.py      `python -m src.track`                                 5
    tracker.py       PlayerTracker + Track + TrackedObservation
                     + TrackingResult + DetectionLike + ConfigLike
                     + TrackError; refuses a match on torso colour       668
    assignment.py    solve_assignment — Hungarian, pure Python           123
    appearance.py    TorsoColour — a cv2 seam, torso CIELAB (a*, b*)     133
    cli.py           main + describe + read_detections; composition root 157
    README.md                                                             86
  teams/             TeamSeparator — not created; section 13 stage B, NEXT
  setter/            SetterIdentifier — not created; stages E-G
  runner/            RallyAnalysis — not created
config/
  default.yaml       35 tunable values, 6 of them null
data/                gitignored (`/data/`); footage referenced by path, never
  clips/             hardcoded — clip paths come from CLI or config
  frames/            20 extracted stills, every 22 frames
tools/
  overlay_court.py   draws the calibrated court back onto a frame
  track_players.py   FR-4 -> FR-6/7 -> FR-2 on consecutive frames; writes a
                     detections file for FR-5; --overlay draws the tracks    194
tests/
  __init__.py
  test_serve_receive_fixture.py  229
  test_rotation_fixture.py       154
  test_courtmodel.py             118
  test_config.py                  92
  test_court.py                   84
  test_calibration.py             79
  test_clip.py                    61
  test_rotation.py                55
  test_detect.py                  44
  test_conventions.py             44
  test_track.py                 1415 lines, 199 tests
  test_notation.py                28
  test_dataset.py                 17
  test_court_images.py            11
  fixtures/
    __init__.py
    rotation_5_1.py        six 5-1 rotational states, built from CourtModel
    serve_receive_5_1.py   six serve-receive states, with slots and roles
    README.md              NOT YET WRITTEN — NFR-R7 outstanding
    data/                  rotation_5_1_setter_slot_{1..6}.json and
                           serve_receive_5_1_setter_slot_{1..6}.json, committed
cspell.json          NOT YET WRITTEN
sample_clip.json     fixture written by build_dataset(), committed
requirements.txt     STILL the partial pip freeze — iniconfig, packaging, pluggy,
                     Pygments, pytest twice, PyYAML. Recorded as rewritten; it
                     was not. See section 7
```

**1219 tests, all passing.** Without OpenCV: **1180 pass and 39 skip, no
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

- READMEs for `clip`, `config`, `courtmodel` and `rotation`; a non-empty one for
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
| 6 | Team separation | `TeamSeparator` | FR-8 | not started — **next** |
| 7 | Dataset file | — | NFR-R1, R3 | **done** (0.2.0) |
| 8 | Rotation | `RotationClassifier` | FR-9 | **done**, extension pending |
| 9 | Setter identity | `SetterIdentifier` | FR-10 | not started, **designed** (section 13) |
| — | Set contact | — | — | **not designed** — nothing locates it |
| — | Pose | — | — | **not started** — half of RQ1 |
| — | Run harness | `RallyAnalysis` | FR-21 | not started; `tools/overlay_court.py` stands in |
| — | Config loader | — | NFR-R4 | **done** |
| — | Sport geometry | `CourtModel` | NFR-R5 | **done** |
| — | Rotation fixture | — | — | **done** |
| — | Serve-receive fixture | — | — | **done** — fixture and 229 tests |
| — | Conventions | — | NFR-R1..R8 | **done** — 44 tests |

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

**4. Players on the floor.** `PlayerDetector` (FR-2) and `PlayerTracker` (FR-5)
done 2026-12-10. `TeamSeparator` (FR-8) is what remains, and it is the first
stage that reads real pixels for colour.

**5. FR-9's serve-receive extension**, then **FR-10** (section 13 stages C to
G), against the fixture first and the reference clip second.

**6. Ground-truth labels, then feature extraction.** The remaining blocker on
the machine learning, and pure design work, so it can run in parallel with
step 4.

---

## 4. Dataset file (schema 0.2.0) — IMPLEMENTED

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

**`trackId` is required, and that blocks the first real stage handoff.** FR-2
produces observations that have not been tracked, and the schema has no way to
say so, so nothing writes `observations` yet and FR-5's CLI has no real file to
read. Making the handoff real means `trackId` optional, `None` meaning the stage
has not run, exactly as `team` and `role` already work. That is schema 0.3.0 and
it would be the first backward-compatible bump: every 0.2.0 file has a
`trackId`, so 0.2.0 stays in the supported set. **Not yet approved.** See
section 7.

**CLI:** `python -m src.dataset.io <file>` validates and prints a summary
including `calibrated`, `courtLines` and `rotation`; exit 0 readable, 1 not.

---

## 5. Config keys

All 35 tunable values resolve from `config/default.yaml` (NFR-R4). No numeric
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
| `court.merge_tolerance_pixels` | CourtDetector | 14.0 |
| `court.min_frame_support` | CourtDetector | 0.6 |
| `court.max_fit_residual_pixels` | CourtDetector | 2.5 |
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
| `sampling.stride` | RallyAnalysis | not set |
| `sampling.serve_window` | RallyAnalysis | not set |
| `sampling.set_window` | RallyAnalysis | not set |
| `teams.min_track_observations` | TeamSeparator | not set |
| `setter.ambiguity_margin` | SetterIdentifier | not set |

`python -m src.config` prints this from the file: **35 keys declared, 6 not
set.** `tests/test_config.py` pins the table and derives both counts from it, so
a key added without updating the table fails rather than drifting.

**Section 13 needs four more keys that do not exist yet**:
`teams.libero_colour_distance`, `rotation.max_stationary_speed`,
`setter.convergence_window_seconds` and `setter.setting_zone_radius`. They
should be declared `null` when the stage that reads each one is written, not
before.

`detector.crop_margin` stays unset on purpose: it is padding for a pose crop,
which is a different thing from a court margin, and repurposing it would have
been wrong.

Measured bounds, for when those thresholds are chosen:

- `setter.ambiguity_margin` must sit **below 0.90 m**, the serve-receive
  fixture's thinnest approach margin. The other five states clear 2.4 m or more.
  These are synthetic margins from straight-line movement, so treat 0.90 m as a
  ceiling to stay under rather than a value to pick.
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
  extra after frame 120. The libero reads (6, -22), blue.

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
`src/calibration/cli.py`, `src/detect/cli.py` and `src/track/cli.py` are the
only files in those components importing `src.config.loader`. `main` lives there
rather than in `__main__.py` so tests can call it with an argv list instead of a
subprocess. `src/rotation` still has its parser inline in `__main__.py` and its
CLI is untested; worth retrofitting.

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
| **FR-4 confidence never reaches 1.0, and it caps FR-6/7** | every clip after the first | a perfect detection on rally_0001 scores 0.569, because fit agreement is `1 - residual/tolerance` and the court fits at 1.078 px against a 2.5 px tolerance. FR-6/7 takes the minimum, so a calibration **verified by eye to a few pixels reports 0.569** and clears `calibration.min_confidence: 0.5` by 0.07. On clip two any slight degradation reports unresolved for a correct answer, which stalls the corpus. This is on the critical path to everything in section 1's list |
| **`trackId` is required, so nothing writes `observations`** | the FR-2 → FR-5 handoff, FR-21 | schema 0.3.0 makes it optional, `None` meaning the stage has not run. Backward-compatible: every 0.2.0 file has one, so 0.2.0 stays supported. Needs approving, and needs `--write` on FR-2's CLI |
| ~~FR-5 swaps identities where near and far players overlap~~ **cross-team swaps closed 2026-12-10** | — | found on all 452 frames, verified by eye at frame 201. FR-5 now refuses a match on torso colour (section 6); at the chosen gate no track holds both teams' readings, and frame 201 holds by eye. This row used to say the design was pending |
| **FR-5 fragments tracks mid-rally** | stage E, anything after serve receive | the cost of the colour gate: 66 tracks on rally_0001 against 31, all of the extra after frame 120. A USA attacker at the net went through three ids in ten frames. Serve receive is untouched. Rejoining fragments within a team needs something colour cannot give — jersey numbers (stage G) or pose |
| **Swaps within a team are not addressed** | stage E | two USA players crossing share a colour, so only motion separates them, as before |
| **A track that starts under overlap locks onto the wrong colour** | FR-5 | its reference is the median of its own readings, so if the first readings come through another body, correct ones are refused until they outnumber them. Nothing claims or tests otherwise |
| **The clip contains a rally cut at frame 421** | rally clip extraction, FR-1 | the clip extraction tool left 31 frames of the next rally on the end. FR-5 broke every track there, correctly — the implied speeds are 10 to 40 box heights per second. FR-1 does not check for this, and phase correlation cannot see it because the camera does not move. **Decided 2026-12-10: FR-1 will not detect cuts.** FR-5 closing every track at a cut is the accepted behaviour |
| ~~ultralytics cannot install in `.venv`~~ **closed 2026-12-10** | — | this row used to say `.venv` was an x86_64 Python 3.14 under Rosetta with no torch wheel. `.venv` is now a native arm64 Python 3.12.16 from arm64 Homebrew, with torch 2.15.0, ultralytics 8.4.232, opencv 5.1.0 and numpy 2.5.5. The suite passes in it, with and without OpenCV, and FR-4 → FR-6/7 → FR-2 → FR-5 runs end to end. The old venv is kept as `.venv-x86-backup`, gitignored, and can be deleted |
| ~~`yolov8m.pt` sits untracked in the repo root~~ **closed 2026-12-10** | — | this row used to say the weights were not gitignored. `.gitignore` now holds `*.pt` and `.venv*/`. The file stays where ultralytics put it |
| **A player in the air has no court position** | FR-10's features, FR-8 | the setter jump-sets, so the feature that matters most is measured at the one instant the floor homography is least valid: a 0.4 m jump displaces the foot point 2.1-3.0 m. The displacement inverts to a height now that the camera is recovered, so the true ground position is recoverable once a player is known to be airborne. Orientation features are angles and barely care |
| **The camera recovery is not in the repo** | anything that needs height | focal length, pose and camera height come out of the stored homography in about forty lines of pure Python, with two independent focal estimates agreeing to 2.5% as a self-check. It belongs in `src/calibration` as an extension of FR-6/7, or nowhere |
| **FR-5 reports confidence but nothing acts on it** | FR-21 | exit code 0 means some track survived, not that the tracks are trustworthy: the stills run exits 0 at confidence 0.0. FR-6/7 has `calibration.min_confidence`; FR-5 has no equivalent. Better set once in the runner for every stage than copied into each |
| **FR-3, ball detection, deferred** | the set contact moment | YOLO's `sports ball` class finds zero to one per frame across the 20 stills. Nothing in section 13 uses the ball, but RQ1 names ball tracking explicitly and the contact moment has to come from somewhere |
| **`requirements.txt` declares neither OpenCV nor ultralytics** | a fresh clone, the examiner | still true: the file holds a partial pip freeze — `iniconfig`, `packaging`, `pluggy`, `Pygments`, `pytest` twice, `PyYAML`. This row used to say it had been rewritten; the working copy shows it was not. A fresh clone can run the pure-Python tests and not FR-2 or FR-4 |
| **Model weights are not versioned** | reproducibility, the examiner | `yolov8m.pt` is 52 MB fetched from GitHub at first use, not in git and not pinned. `YoloDetector.describe()` reports the resolved path and size; pinning the ultralytics version in `requirements.txt` and recording a checksum is the rest |
| **A detected line's extent can run past the corner it defines** | FR-6/7, FR-4 | on rally_0001 the right sideline spans `(1258,702)` to `(1090,244)`, 93 px beyond the far corner at `(1124,337)`. Harmless because corners come from infinite-line intersections and the extension is nearly collinear; a non-collinear one would rotate the sideline and move both corners with nothing reporting it |
| **Frame decoding is duplicated per component** | nothing yet | `src/court/images.py` and `src/detect/images.py` are near-identical. Decoding knows nothing about courts or players; it is infrastructure, and it belongs in a shared component rather than copied into every stage that needs frames |
| **FR-2 indexes detections by position, not by true frame number** | any dataset built from stills | twenty stills sampled every 22 frames become frames 0-19, so the indices do not match the clip. Fine while the sampling is recorded elsewhere, wrong the moment two samplings meet |
| **Is the analysed team always the near side across the corpus** | stage B, `Team.isAnalysed` | teams swap ends between sets. If ends can swap, the receiving side is still identifiable per clip and the rule becomes "analysed = receiving", which is the same thing stated more robustly |
| **Direction of the lineup-to-slot mapping** | stage F | pinned in code two ways. What remains unverified is only whether a real lineup sheet is written that way. **The consequence of getting it wrong is known**: reversing it swaps every outside with every middle while leaving the setter in place, so it produces a fully plausible assignment that no structural property detects |
| **How serve contact is located** | stage C | proposed: the earliest window in which all six near tracks exist and are near-stationary. Needs `rotation.max_stationary_speed`, and needs checking that clips really do start at or before serve contact |
| **Whether a clip can lack a libero on court** | stage E | the primary route needs one. A team without one falls back to convergence alone, at lower confidence and with a note |
| **Does the libero always stand in for a middle** | stage E | convention is the middle, and that convention is what makes the libero slot narrow to two candidates rather than six |
| Variable-frame-rate footage | RallyClip | timestamps are `index / frame_rate`, correct for CFR and silently wrong for VFR. FR-5 sidesteps it by taking timestamps rather than a frame rate |
| `clip.metadata().id` is the file stem | dataset files | correct and unique, but unwieldy, and it lands in every dataset file |
| Bounding-box reference point | FR-2, FR-5 | settled in practice: bottom-centre is projected to court metres, box centre is matched on. The two serve different purposes and both are now in code |
| Ground-truth representation | evaluation, **and the machine learning** | FR-15 has nothing to compare against and the ML nothing to train on. Likely a `GroundTruthLabel` type; `notation.parse_rotation` is the parser for hand-written labels. Every label is hand-made |
| `PoseKeypoints.confidences` structure | the pose stage | flat array, not tied to its points. The schema has nowhere to put keypoints at all, so this bumps with whatever else is pending |

Closed since the last revision: "who sets `Team.isAnalysed`", the four 0.2.0
schema bumps, and the origin-corner question.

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
  `serve_receive_5_1.setting_zone_centre` is the live case.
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

**Thresholds tuned against one clip.** Every set `clip.*`, `court.*`,
`detector.*`, `track.*` and `calibration.*` value comes from rally_0001.
`court.max_fit_residual_pixels` is the one to watch: 2.5 px accepts the real
court at 1.078 px and rejects the net at 3.9 px. A second clip is the test.

**`src/rotation`** still has its argument parser inline in `__main__.py`, so its
CLI cannot be tested without a subprocess and currently is not tested at all.

**`tests/fixtures/serve_receive_5_1.py`, three places.**

1. `SERVE_RECEIVE_NET_DISTANCE` has to be legal under the overlap rule *and*
   wrong under a rank split. Those pull in opposite directions.
2. `SETTER_ARRIVAL_OFFSET` at 0.6 m must stay larger than the decoy's own 0.2 m
   offset, or ranking by arrival starts getting the right answer and the fixture
   quietly stops testing what it exists to test.
3. `setting_zone_centre` is sport geometry living in a fixture because
   `CourtModel` does not own it yet. It moves when stage E is built, and the
   fixture and the model must not both define it.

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
players hold their identities through serve receive, checked on the overlay;
no track crosses teams at the net, and tracks fragment there instead. See
section 7.

### Stage B — sides, the analysed team and the libero (`src/teams`, FR-8) — NEXT

Six tracks near, six far, separated by jersey colour. The analysed team is the
near, receiving side, resolved by court position rather than configured.

Self-check, free from the section 1 constraint: no near-side player is behind
the near baseline at serve contact. A near track that is reports as a
mis-assigned track, a substitute or a coach.

The same colour analysis finds the **libero** among the analysed six: the one
whose jersey colour is furthest from the other five, by more than
`teams.libero_colour_distance`. Below that margin no libero is reported and
stage E runs on convergence alone.

Torso colour is already measured, by `src/track/appearance.py` for FR-5, and the
measured values show the split: near (38, 11), far (-5, 37), libero (6, -22) in
CIELAB (a*, b*). Stage B cannot import it (NFR-R6), so it either gets the colour
through the data or keeps its own seam. (This paragraph used to say all pixel
reading lives in this component.)

FR-2's note applies directly: one frame of rally_0001 yields seven people on the
near side, and only colour tells a ball retriever from a player.

### Stage C — the serve-receive window (`src/rotation`, FR-9)

Rather than detecting serve contact from the ball, take the earliest window in
which all six near tracks exist and are near-stationary — speed below
`rotation.max_stationary_speed` over `rotation.reference_window_frames` — and
use each player's per-axis median position across it. Serve-receive formation is
held until the serve, so the median *is* the formation.

Supported by FR-2's measurement: nine consecutive sampled frames covering the
serve and serve receive give exactly six near-side players, degrading only
mid-rally.

Proposed, not verified: see section 7.

### Stage D — slots (`src/rotation`, FR-9, extension)

The overlap rule is **pairwise**, not a ranking: 4 nearer the net than 5, 3 than
6, 2 than 1, and left-to-right order within each row. At serve receive a
front-row outside hitter stands deep to pass, behind a back-row player, so the
current rank-split can put them in the wrong row with nothing failing loudly.

Measured on the fixture: a rank split calls slots 1, 2 and 3 the front row when
the real front row is 2, 3 and 4. It misplaces two of six players, and
`CourtModel.slot_at` inherits the error because it decides the row with
`is_front_row`.

The fix: enumerate all 720 assignments of six tracks to six slots, score each
against the pairwise constraints using the existing `rotation.min_row_margin`
and `rotation.min_slot_margin`, take the best. The gap between best and
second-best is the confidence.

`src/track/assignment.py` already holds an optimal assignment solver, but it
minimises a sum over a cost grid and these constraints are pairwise, so it does
not apply directly — 720 is small enough to enumerate.

The existing 55 tests describe nominal positions, where both methods agree, so
the extension should leave them green — the first thing to check, not to assume.

### Stage E — the rotation offset (`src/setter`, FR-10)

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

### Stage F — roles (`src/courtmodel` + `src/setter`)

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
