# Working agreement for this repository

@CONTEXT.md

CONTEXT.md above is the system of record. It is imported, so it is already in
your context: do not re-read it with the Read tool. Everything below is how to
work in this repo; everything about *what* the repo is, what is built and what
is decided, is in CONTEXT.md.

If something here and something in CONTEXT.md disagree, CONTEXT.md wins on
facts about the project and this file wins on how to work. Say so when it
happens rather than picking silently.

## One task, then stop

A task is **one component or one numbered FR** — the granularity of CONTEXT.md's
section 3 table. Not a sprint, not "players on the floor", not two stages
because the second is small.

When a task is done, **stop and ask before starting another.** Do not begin the
next FR, do not refactor a neighbouring file because you noticed something, and
do not start the follow-up you just recommended. Recommending it is the whole
of your job at that point.

Do not run with `--dangerously-skip-permissions` in this repo. The permission
prompts are the backstop for this rule; this file is only the instruction.

## What finishing a task means

In this order:

1. **Design before code.** Say what the stage does, what it deliberately does
   not do, and which existing decision in CONTEXT.md section 6 it follows. If
   the design contradicts one of them, stop and say so.
2. **Measure before choosing a number.** Every threshold is a config key
   (NFR-R4), and every value needs evidence or an explicit "starting value,
   one clip". Never a literal in stage code.
3. **Write the implementation.** Complete files, never fragments.
4. **Delegate the tests** to the `test-author` subagent. Give it the source
   file and nothing else about how you wrote it.
5. **Mutate.** Break the thing each new test claims to cover and confirm it
   goes red. Commit or stash first, and `git checkout -- <file>` after every
   mutation. A surviving mutation is a property nobody is asserting, not a
   coverage gap — fix it with a test that states the fact from outside the
   code, not with a cleverer structural test.
6. **Run the whole suite**, and run it again with OpenCV uninstalled. Quote
   pytest's own output. Never a count from memory.
7. **Run the stage's `__main__`** on a real input. A stage is not done until it
   has run end to end.
8. **Update CONTEXT.md** per its own section 9: replacement lines during, the
   full rewrite at the end of the chat. Rule 6 exists because this was skipped.
9. **Report**, in the shape below, then stop.

## How to report a finished task

- **Line count of every file**, stated plainly. A partial paste shows up as a
  collection error, not a test failure, and the empty-file check cannot see it.
- **What each new file is**, one line each.
- **How it works**, a short paragraph: what goes in, what comes out, and the
  one idea the design turns on.
- **What it deliberately does not do**, and which FR does it instead.
- **What you got wrong on the way**, if anything. Bugs the tests caught are
  more useful to record than the code that works.
- **What is still open**, as questions, not as work you are about to start.

## House rules

These are enforced by `tests/test_conventions.py`, which has staleness-checked
allow-lists: fixing a gap fails the test until its entry is removed. Read that
file before adding to any allow-list, and prefer fixing the gap.

- **No numeric literal in stage code.** Config keys, read and validated in
  `__init__`, so an unset key fails when the stage is built (NFR-R4).
- **A stage never imports another stage** (NFR-R6). Stages talk through the
  dataset file. Config is reached through a per-stage `ConfigLike` Protocol,
  never by importing `src.config`. The CLI module is the only place in a
  component that may import the loader.
- **Sport geometry lives only in `CourtModel`** (NFR-R5).
- **Third-party libraries sit behind a seam module**, imported lazily by their
  callers (NFR-R2). A test file must not import a seam at module level either:
  that makes the whole file fail to *collect* without the library.
- **`pytest.importorskip` at module level is banned.** Request an optional
  dependency through a fixture.
- **Stages report, only wiring raises.** Bad footage is what these stages exist
  to notice. Exit codes 0 / 1 / 2.
- **Confidence is the smallest of its parts, never the average.** One
  ambiguous thing should cap the result, not be averaged away.
- **Docstring on every public definition, README per component** (NFR-R7).
- **Tests run with no video, no model and no other stage** (NFR-R8). Assert
  messages, not just exception types.

## Verification

A number that looks plausible is not a check. Where a stage produces something
that can be looked at, look at it: FR-4 once reported confidence 1.0 while
pointing at an advertising banner, and only drawing the lines on the frame
showed it.

Prefer a check that **shares no inputs with the thing it verifies**. The
calibration was settled by the net post's base landing on the projected centre
line, not by re-reading the residuals.

## Commits

Every artefact produced with an agent is recorded as such — a condition of the
supervisors' approval on 2026-11-30, and the thing that makes `git log` the
evidence for the methodology chapter.

Trailer on every commit where a subagent wrote part of the change, naming the
model actually used, not a fixed string:

```
Co-Authored-By: Claude <model-name> <noreply@anthropic.com>
```

Branch before committing if you are on the default branch. Commit and push only
when asked.
