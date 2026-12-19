# Agents used in this project

Approved by the supervisors on 2026-11-30, **on the condition that each agent
is documented and the reason for using it is argued**. This file is that
documentation. It is committed and version-controlled so that what was
instructed is inspectable and dated, and it is the source for the methodology
chapter's appendix.

> **Note on how this file is loaded.** Claude Code reads `AGENTS.md` as project
> instructions only when there is no `CLAUDE.md`. This repository has one, so
> `CLAUDE.md` is the operative file and this is a record, not a set of
> instructions. Keeping them separate is deliberate: the working agreement
> changes often, the methodology record should not.

## Why agents at all

The argument is not speed. It is that two of the three jobs below are **checks
on work that has already been done**, and a check is worth more when it is made
by something that did not do the work. A test written by whoever argued for the
design tends to agree with the design; an audit of a document run by whoever
wrote the document tends to confirm it. A subagent starts with no memory of the
conversation that produced the code, which is the property being used.

The third is a scaffolder, and that one *is* just speed.

Every one of them produces work that is checked by something mechanical, never
accepted because an agent said so.

## `test-author`

**Definition:** `.claude/agents/test-author.md`, committed.

**Job.** Given one source module and the repository's conventions, write its
test file, run it, and propose the mutations that would prove each test can
fail.

**Why.** The conventions this repo tests by — a `StubConfig` with no defaults,
optional dependencies through a fixture, assertions on messages rather than
exception types — are mechanical and repetitive, and getting one wrong is
invisible until something else breaks. Writing them from the module rather than
from the design conversation is the point, not a limitation.

**How its output is checked.** Every generated test is checked to fail when the
behaviour it describes is broken. A test that cannot be made to fail is
deleted. The agent proposes the mutations but does not apply them: it writes
only under `tests/`, and the mutation pass is run by the main session with git
as the safety net. On 2026-12-06 one of five mutations survived in work done by
hand, and the survivor was the only one that mattered — reversing the
lineup-to-slot mapping, which swaps every outside hitter with every middle and
which no structural test could see.

## `context-auditor`

**Status:** approved, not yet written.

**Job.** Clone the repository fresh, run the suite, and diff the result against
every claim in `CONTEXT.md`.

**Why.** Three audits have been done by hand — 2026-11-24, 2026-12-06 and
2026-12-07 — and each found something. The third found seven false claims in
both directions: work recorded as done that was not, and work done that was
recorded as pending. `tests/test_conventions.py` now asserts the mechanical
NFRs on every run, which is stronger than an agent because it is deterministic
and needs nobody present. What it cannot see is the claims in `CONTEXT.md`
itself: stage states, test counts, whether a config key recorded as added
exists. All four of 2026-12-07's numeric findings were of that kind.

**How its output is checked.** It asserts nothing of its own. Its output is a
diff between a fresh clone and a document, so every line of it is checkable
against the clone.

## `stage-scaffolder`

**Status:** approved, not yet written.

**Job.** Create a new component's skeleton to the established pattern:
`__init__.py` exporting the stage and its vocabulary, `__main__.py`, a `cli.py`
composition root, an empty README, and the test file's imports.

**Why.** The pattern is fixed and copying it by hand is where the mistakes go —
a component whose `cli.py` imported another stage, a test file that imported a
seam at module level. Both were caught by `tests/test_conventions.py`, which is
the real defence; the scaffolder just makes them rarer.

**How its output is checked.** It produces structure and no logic, so there is
nothing to be wrong beyond what the conventions tests already assert.

## Conditions, from the approval

- The agent definitions and this file are committed and version-controlled, so
  what was instructed is inspectable and dated.
- The methodology chapter describes each agent, argues why it was used, and
  names the model and version, with the definition files in an appendix.
- Any artefact produced with an agent is recorded as such. A `Co-Authored-By`
  trailer on the commits does this at commit granularity, dated and queryable
  with `git log`, which is stronger than a paragraph. The trailer names the
  model actually used.
- Test counts and results quoted anywhere come from pytest's output, never from
  memory — section 11's rule, applied to the thesis as well as to CONTEXT.md.

## Record of use

Fill this in as you go; it is what the appendix is built from.

| Date | Agent | Model | What it produced | Commit |
|---|---|---|---|---|
| 2026-12-10 | test-author (run as a general-purpose agent given `.claude/agents/test-author.md`, because the definition was moved into place after the session started) | Claude Opus 5.5 | `tests/test_track.py`, 110 tests and a 54-row mutation list. The main session fixed one test whose geometry did not produce the case its comment described, and added one test, after two mutations survived | `6e06ca5`, without the trailer |
| 2026-12-10 | test-author (again run as a general-purpose agent given `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_track.py` rewritten for the colour gate and `src/track/appearance.py`: 199 tests, a 26-row mutation list, and five source findings. The main session ran 29 mutations, all killed, and changed no test | `6e06ca5`, without the trailer |
| 2026-12-11 | test-author (as `.claude/agents/test-author.md`, its own agent type) | Claude Opus 5.5 | `tests/test_teams.py`, 103 tests in two passes, a 42-row mutation list, and seven source findings. Three were fixed in `src/teams/separator.py` by the main session (a false "no libero" note, a boundary note, a misleading message) and the agent updated its tests for them; one, the libero chosen by majority, is open. The main session ran 37 mutations, all killed, and changed no test | `cc032a2`, without the trailer |
| 2026-12-11 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_rotation.py` rewritten for FR-9's serve-receive extension, 178 tests in three passes, and six source findings: the overlap rule can never reject a formation (a dead branch, removed), config validation letting a NaN margin return wrong slots (fixed by the main session), and a missing key escaping as the config's own error (fixed). The main session ran 39 mutations; two survived and the agent closed both | committed in `42a7eab` without the trailer |
| 2026-12-12 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_setter.py` (177 tests) for FR-10, 113 tests added to `tests/test_courtmodel.py` for the lineup and setting-zone rules, 31 added to `tests/test_rotation.py` for `apply_slots`, in two passes, and a mutation list for every changed line. Three source findings, all fixed by the main session: `apply_slots` disputed every slot any runner-up touched, which broke FR-9 → FR-10 on 5 of 6 fixture states; an empty slot with no dispute resolved with a note naming no tracks; stale roles survived a rerun and left two setters. The main session ran 62 mutations, all killed, and changed no test | committed in `42a7eab` without the trailer |
| 2026-12-12 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_serve.py` (71 tests) for FR-29, and tests added to `tests/test_dataset.py` (schema 0.3.0), `tests/test_detect.py` (far margin) and `tests/test_courtmodel.py` (`is_behind_baseline`), in two passes. Findings: a rewritten 0.2.0 file kept its 0.2.0 label beside `serveContact` (held as a strict xfail until fixed), a missing `trackId` key no longer refused, `describe` not reporting the contact, `sample_clip.json` being 0.1.0. All but the last fixed by the main session; that one and null `trackId` in 0.2.0 are open. The main session ran 27 mutations, all killed, and changed no test | committed in `42a7eab` without the trailer |
| 2026-12-12 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_setter.py` extended for FR-10's window split at serve contact, 177 → 231 tests in two passes. Found `SHIPPED` in the test file still at the old 3.0 window and added a test tying it to `config/default.yaml`; found sparse frames made `identify` raise (held as a strict xfail until the main session fixed it) and an anchored note that could never fire (removed). The main session ran 16 mutations, all killed, and changed no test | committed in `42a7eab` without the trailer |
| 2026-12-13 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_setter.py` extended for FR-10's back-row runner veto, 231 → 258 tests in two passes (one interrupted by a usage limit and resumed). Found the no-contact guard dead (removed by the main session) and the libero able to veto (exempted). One test, no veto without a contact, is kept though no mutation of the source can kill it alone. The main session ran 13 mutations, all killed, and changed no test | committed in `42a7eab` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_setter.py` and `tests/test_config.py` for `setter.min_runner_close_metres`, 258 → 293 tests: the key in every stub and validation case, a `RUNNER_CLOSE` constant apart from `MARGIN`, and tests that each key moves only its own decision. No source findings; it flagged CONTEXT.md section 5 lacking the key (already being fixed). The main session ran 8 mutations, all killed, and changed no test | committed in `1c3ae61` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_court.py` for FR-4's labelling fixes, 84 -> 120 tests in two passes, and `tests/test_config.py`: synthetic court lines redrawn side line to side line, tests for leaning, spanning, split-sample refusal and the two keys. Found an infinite overhang key switching the span check off (fixed by the main session) and booleans accepted by every `court.*` key (open). The main session ran 19 mutations; two survived and the agent closed both | committed in `1c3ae61` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_court.py` for `court.max_sample_disagreement_pixels` and FR-4's key validation, 120 -> 280 tests in two passes, and `tests/test_config.py`: per-key validation for nine detector and five Hough keys, tests that each tolerance moves only its own decision, an exactly-at-tolerance case built in rational arithmetic. Found `court.merge_tolerance_pixels` also widening the side-line band (open). The main session ran 13 mutations; one survived and the agent closed it | committed in `1c3ae61` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_calibration.py` for FR-6/7 taking FR-4's confidence as a gate, not a cap, 79 -> 99 tests: the reversed cap test replaced, the gate at zero, out-of-range values as wiring errors, the CLI's exit codes. No source findings; flagged the file's own docstring as stale. The main session ran 6 mutations, all killed | committed in `c3dd985` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_court.py` for `court.side_line_band_margin_pixels`, 280 -> 316 tests, and `tests/test_config.py`; separately, `tests/test_calibration.py`'s stale module docstring rewritten. No source findings; noted the shipped 10 px margin sits exactly on the measured 10 px net, and an unasserted error message in `test_a_malformed_check_is_refused`. The main session ran 8 mutations, all killed | committed in `c3dd985` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_calibration.py`'s malformed-check test made to assert its messages; `tests/test_detect.py` for FR-2's continuations, 55 -> 90 tests, and `tests/test_config.py`. Found that a lone still spectator can be an occluding edge, which the guard's message denied (message corrected by the main session, design open), and that boxes wide of the court never set the edge. The main session ran 10 mutations: 9 killed, 1 equivalent; and 2 for the calibration test, both killed | committed in `c3dd985` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_track.py` for FR-5's continuations, 199 -> 246 tests in three passes (one restarted mid-task when the two rules were added). Found continuation matches missing from the margins and colour refusals (fixed by the main session), `discarded_observations` counting continuations, and `src/track/cli.py`'s stale docstring (fixed). The main session ran 15 mutations; two survived and the agent closed both | committed in `c3dd985` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_track.py` for the far half's colour and confirmed-only continuations, 246 -> 267 tests, three tests rewritten for the changed rule. Found the far colour held as state between calls (made an argument by the main session) and the detection-count confirmation now unreachable. The main session ran 15 mutations, all killed but that equivalent one | committed in `a84c591` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_teams.py` for FR-8's past-a-team-colour rule, 103 -> 123 tests, one test updated for the reversed decision. Found the module docstring and README not reconciled with the rule (fixed by the main session) and the projection's strictness untestable. The main session ran 15 mutations; one equivalent led to simpler code, the rest killed | committed in `a84c591` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_setter.py` rewritten for FR-10's movement-only method, 293 -> 127 tests in two passes, the old method's tests removed; `tests/test_config.py` key table updated. Found the window's inclusive end lost to float rounding and `apply_roles` not guarding the libero (both fixed by the main session), and `apply_roles`' docstring overclaiming (corrected). The main session ran 17 mutations, all killed | committed in `a84c591` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_court.py` for FR-4's median-fitted lines, 316 -> 325 tests: five tests rebuilt on the new rule, the exact-boundary test moved to a horizontal line so it is bit-exact. Found the docstring overclaiming for two-member groups and an undocumented nested helper (both fixed by the main session). The main session ran 4 mutations, all killed | committed in `a84c591` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_setter.py` for FR-10's shared-frame rival rule, 127 -> 139 tests, two tests updated for `Candidate.frames`. Flagged section 12 of CONTEXT.md still describing the old identifier (rewritten by the main session). The main session ran 5 mutations, all killed | committed in `a84c591` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_serve.py` for FR-29's serve choice among several jumps, 71 -> 107 tests, the old "several jumps are unresolved" tests rewritten; `tests/test_courtmodel.py` for `distance_behind_baseline`; `tests/test_config.py`. Found an empty heading in FR-29's docstring (fixed by the main session). The main session ran 9 mutations, all killed | committed in `a84c591` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_ball.py` (new, 129 tests) for FR-3's ball path, the seam's `balls()` and the CLI's `--ball` mode, with no model, OpenCV or seam import at module level; `tests/test_config.py`. Found `candidate_count` including boxes under the threshold (pinned as a strict xfail, fixed by the main session, marker removed). The main session ran 15 mutations, all killed | committed in `a84c591` without the trailer |
| 2026-12-14 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_setcontact.py` (new, 178 tests) for FR-30, schema 0.4.0 tests in `tests/test_dataset.py`, `tests/test_config.py`. Found the equal-rows tie reported as the later frame against the docstring (left red, fixed by the main session) and `setContact` read with `int()` (recorded, not acted on). The main session ran 14 mutations, all killed | committed in `a84c591` without the trailer |
| 2026-12-15 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_run_corpus.py` (new, 55 tests) for `tools/run_corpus.py`, and 6 tests in `tests/test_ball.py` for the seam's `people_and_balls`, with no video, model or OpenCV. Found the YOLO cache keyed on neither the weights nor the keys the pass reads, so a changed confidence or torso band reran the chain on stale detections (fixed by the main session, then tested); also loose `usable` matching (fixed). The main session ran 14 mutations, all killed | not committed; needs the trailer |
| 2026-12-15 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | 8 tests in `tests/test_track.py` (267 -> 275) for FR-5's matching cascade, the first two checked failing against `HEAD`'s tracker. Found the module docstring silent about the tiers and `_margin`'s docstring inaccurate (fixed by the main session), and the colour-refusal count changing (recorded). The main session ran 7 mutations, all killed | not committed; needs the trailer |
| 2026-12-15 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | 39 tests in `tests/test_court.py` (325 -> 364) for FR-4's line angle as the median over endpoint pairs and `_wrap_degrees`: sub-pixel leans from whole-pixel fragments, a minority of strays, a vertical side line across the wrap. Found the one stale test's tolerance assuming a level line (fixed by it, derived from the test's geometry); noted two staggered parallel fragments tilt a line 0.074 degrees, an exactly vertical fragment always reads +90, and the 3-in-10 breakdown claim untested at its boundary (recorded). The main session ran 7 mutations, all killed | not committed; needs the trailer |
| 2026-12-15 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-29's analysed-team-serve check and the runner's marking: `tests/test_serve.py` 107 -> 164, `tests/test_run_corpus.py` 55 -> 74, the three new keys in `tests/test_config.py`. Found the docstring saying "serving side NEAR" where the code reports the analysed side (docstring fixed by the main session), that a false flag persists in `clips.csv`, and one equivalent mutation (`if not serving: return 0`). The main session ran 12 mutations, all killed | not committed; needs the trailer |
| 2026-12-15 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | `tests/test_run_corpus.py` section 9 rewritten (74 -> 87) for the runner proposing near serves in a `proposed` column instead of setting `usable`. Found the docstring silent about rewriting the file to add the column (fixed by the main session), and noted the count is clips flagged, not proposals changed, and that hand-typed text in `proposed` is cleared (both as designed). The main session ran 7 mutations, all killed | not committed; needs the trailer |
| 2026-12-15 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-29's fallback on the ball's flight: `tests/test_serve.py` 164 -> 244 (44 from the four new keys in the existing per-key validation, 36 for flights, apex, the server gate, the choice of candidate and confidence), the four keys in `tests/test_config.py`, and `tests/test_run_corpus.py` 87 -> 88 for FR-3 running before FR-29 (its chain fixture now stubs FR-3, without which 3 tests failed). Found the class docstring stale (fixed by the main session); noted the server gate ignores teams and accepts a null track id, and that `serve.max_ball_gap_seconds` restates `ball.max_gap_seconds` (recorded). The main session ran 15 mutations, all killed | not committed; needs the trailer |
| 2026-12-15 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-31 and schema 0.5.0: `tests/test_attack.py` new (206), `tests/test_dataset.py` 68 -> 96 (0.4.0 tests restated as history, a 0.5.0 section), the eight `attack.*` keys in `tests/test_config.py` (127 -> 135), `tests/test_run_corpus.py` 88 -> 125 (FR-31 in the chain, `propose_directions`, `_write_column`). Ran 36 mutations on a scratch copy, all killed. Found ties in the attacker's choice comparing observations, which would raise (fixed by the main session, then 2 tests added), the net rule right for a near team only, and `io.describe` omitting `attackTrack` (recorded); deleted one test that could not fail. The main session ran 15 mutations, all killed | not committed; needs the trailer |
| 2026-12-15 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | The runner shrinking frames wider than `sampling.max_frame_width_pixels` (1280) before every stage: `tests/test_run_corpus.py` 125 -> 175 (`analysis_size`, `fit`, `source_size`, `max_frame_width`, the scan recording the analysis size, the cache reused only at the current analysis size), the key in `tests/test_config.py` (135 -> 136). Found an unopenable clip read as 0x0, which would have discarded a valid cache (fixed by the main session: `source_size` raises), the header size trusted over the decoded frame's, and a height rounding to 0 under an absurd limit (both recorded). The main session deleted one test that could not fail and ran 13 mutations: 12 killed, 1 equivalent (`<=` to `<` at exactly the limit) | not committed; needs the trailer |
| 2026-12-16 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-3 dropping ball candidates at the feet of the body in front: `tests/test_ball.py` 136 -> 185 (the band, the body in front, rally_0180's case, `detect` with and without `person_confidence`, the CLI at FR-2's confidence, the tie-break and `feetDropped` added on a second pass), the key in `tests/test_config.py` (136 -> 137), `tests/test_run_corpus.py` 175 -> 177 (people filtered at `detector.confidence`). Found the tie-break undocumented and `describe_ball` omitting the count (both fixed by the main session). The main session ran 16 mutations, all killed | not committed; needs the trailer |
| 2026-12-16 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | The runner's size guards: `tests/test_run_corpus.py` 177 -> 195 (`source_size` from the decoded frame and its two failures, the capture released on every path, a height never below 1, `scan` recording the fitted first frame). Found `scan` neither releasing its capture on an exception nor checking `isOpened`, and `source_size` and `scan` reading different first frames (recorded). The main session ran 7 mutations, all killed | not committed; needs the trailer |
| 2026-12-16 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-32 and schema 0.6.0: `tests/test_pose.py` new (121), `tests/test_dataset.py` 96 -> 132, the three `pose.*` keys in `tests/test_config.py` (137 -> 140), `tests/test_run_corpus.py` 195 -> 213. Found the runner crashing a clip when some of FR-32's frames fail to decode, FR-32's unresolved reasons never reaching the notes, the writer able to write keypoints its reader refuses, and the `PoseFinder` docstring overstating the count check (all four fixed by the main session, then tested on a second pass). The main session ran 24 mutations: 23 killed, 1 equivalent (`<= 0` to `< 0` on a touching box, whose intersection is zero either way) | not committed; needs the trailer |
| 2026-12-16 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-3 leaving a gap inside a better ball path empty: `tests/test_ball.py` 185 -> 194 (the gap, spans before and after a better path, every better path's span, the start-frame tie, coverage counting placed frames only, rally_0152's shoe point). Found the `in positions` check dead under the span rule (removed by the main session), "longest" undefined and the tie after the start frame and the splice at a span's end undocumented (docstring fixed). The main session ran 10 mutations, all killed | not committed; needs the trailer |
| 2026-12-16 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-3 cutting a shoe run below another ball path (the developer's "the higher is the ball"): `tests/test_ball.py` 194 -> 233 in two passes (which path is lower, runs reaching into the overlap, the feet band above and below, no people, rally_0072's and rally_0028's cases; then the re-sort, the split and the drop count). Found a cut breaking the start-first tie-break and the track ids, a mid-path cut leaving the span that hid the ball above, the keep rule's note blaming it for paths the cut emptied (all three fixed by the main session, then tested), the tie undocumented (documented) and a dead clause (removed). The main session ran 23 mutations, all killed | not committed; needs the trailer |
| 2026-12-16 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-30's other-player check: `tests/test_setcontact.py` 178 -> 220 (the limit at and past it, past the net, the far team analysed, who counts, several players at one reversal, the first named, precedence over the setter-unseen branch, the `court` argument, the CLI fields, the measured 4.13 and 7.2 m), the key in `tests/test_config.py` (140 -> 141), one earlier test's teammate moved beyond the limit. Found the docstring's "a set by another player is not a setter contact" now holding only beyond the limit, "past the net" unbounded, and the setter's exclusion unreachable (docstring qualified, documented; the exclusion and its argument removed by the main session). The main session ran 18 mutations, all killed | not committed; needs the trailer |
| 2026-12-19 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-33, the setter's net distance and shoulder orientation: `tests/test_features.py` new (231, one structural test then deleted by the main session: 230), the nine `features.*` keys in `tests/test_config.py` (141 -> 150), `tests/test_run_corpus.py` 213 -> 226 (FR-33 after FR-32, its summary keys, columns and note). Checked the projection claim against an independent pinhole camera built from CONTEXT.md section 1's numbers. Found the shipped windows reaching the study's frames by a fraction of a frame rather than through the isclose rule, the window unable to reach the contact frame, and several undocumented edges (docstring corrected for the first two). The main session ran 34 mutations, all killed | not committed; needs the trailer |
| 2026-12-19 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | FR-34, the direction classifier: `tests/test_classify.py` new, in two passes (121, then fixes' tests; three structural or wording-only tests deleted by the main session: 137), with its own reference implementation (statistics module, Cramer's rule) and the study's 15 saved scores; the key in `tests/test_config.py` (150 -> 151). Found an undocumented nested function, NaN cells silently predicting LEFT, `score` raising a bare ValueError on an unknown direction, the export tool crashing on a bad cell (all fixed by the main session), and the tie-break terms redundant (removed). The main session ran 29 mutations, all killed | not committed; needs the trailer |
| 2026-12-19 | test-author (as `.claude/agents/test-author.md`) | Claude Opus 5.5 | The setter's lateral position across four components, in two passes: `tests/test_courtmodel.py` 262 -> 297 (`distance_from_team_left`, against `line_endpoints` and `zone_of`), `tests/test_features.py` 230 -> 249, `tests/test_run_corpus.py` 226 -> 231, `tests/test_classify.py` 137 -> 174 (the position sets, the optional column, the export's flight file and its errors). Found the export's KeyError escaping `main`, a bad flight cell blamed on the study file, an unused clip able to stop the export, a repeated row silently winning, and the README misreading the RIGHT result (all fixed by the main session, then tested); one structural test deleted by the main session. The main session ran 26 mutations, all killed | not committed; needs the trailer |
