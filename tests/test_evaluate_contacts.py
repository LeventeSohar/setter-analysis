"""
Tests for ``tools/evaluate_contacts.py``: FR-30's set contact against the
reviewed sets' contact frames and the clips with no setter contact.

Each claim in the module docstring is a test here: how far the pipeline got on
each clip, the share within each tolerance with every reviewed clip in the
denominator and the same share of the contacts found, errors signed pipeline
minus reference, the median absolute error in frames and milliseconds, and
per judge how the no-contact clips came out. The three input paths are patched
to temporary files, so nothing here reads ``data/`` or opens a video (NFR-R8).
Only the last test reads the shipped ``corpus/no_contact_reference.csv``.

The tool imports nothing beyond the standard library, so importing it at the
top of this file is safe without OpenCV or YOLO.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Sequence

import pytest

from tools import evaluate_contacts as ec

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_NO_CONTACT = REPO_ROOT / "corpus" / "no_contact_reference.csv"
SHIPPED_REVIEWED = REPO_ROOT / "corpus" / "reviewed_features.csv"
CLIPS_TABLE = REPO_ROOT / "corpus" / "clips.csv"

RUN_COLUMNS = ("clip_id", "status", "serve_contact", "setter_track", "set_contact", "setter_touched")
REVIEWED_COLUMNS = ("clip_id", "contact_frame")
NO_CONTACT_COLUMNS = ("clip_id", "judged_by")

# The reference footage's frame rate, measured by `python -m src.clip
# --count-frames` on rally_0001 (CONTEXT.md section 1: "30 fps"); every clip in
# the corpus is the same broadcast kind.
MEASURED_FPS = 30.0

# The shipped no-contact reference, as recorded 2026-12-16 (CONTEXT.md and the
# file's own notes): the developer's ground truth and the assistant's contact
# sheet reading, less rally_0095 (removed 2026-12-19: the developer's review
# has a set there, and the review wins).
SHIPPED_NO_CONTACT_ROWS = 24
SHIPPED_BY_DEVELOPER = 5
SHIPPED_BY_ASSISTANT = 19

VERDICTS = ("no setter contact", "false contact", "unresolved or not reached")
"""The three no-contact verdicts, every one reported per judge, zeros included."""

REFERENCE = 200
"""A reference contact frame; its value does not matter."""


# ----------------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------------


def run_row(
    clip: str,
    status: str = "ok",
    serve: str = "",
    setter: str = "",
    contact: str = "",
    touched: str = "",
) -> dict[str, str]:
    """One ``corpus_run.csv`` row; empty cells unless given."""
    return {
        "clip_id": clip, "status": status, "serve_contact": serve,
        "setter_track": setter, "set_contact": contact, "setter_touched": touched,
    }


def found(clip: str, contact: int) -> dict[str, str]:
    """A clip on which FR-30 found the set at ``contact``."""
    return run_row(clip, serve="131", setter="7", contact=str(contact), touched="True")


def no_setter_contact(clip: str) -> dict[str, str]:
    return run_row(clip, serve="131", setter="7", touched="False")


def unresolved(clip: str) -> dict[str, str]:
    return run_row(clip, serve="131", setter="7")


def reviewed(clip: str, frame: object = REFERENCE) -> dict[str, str]:
    return {"clip_id": clip, "contact_frame": "" if frame is None else str(frame)}


def judged(clip: str, judge: str) -> dict[str, str]:
    return {"clip_id": clip, "judged_by": judge}


def by_clip(rows: Sequence[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {r["clip_id"]: r for r in rows}


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    """Point the three input paths at a temporary folder; nothing written yet."""
    paths = {
        "RUN": tmp_path / "derived" / "corpus_run.csv",
        "REVIEWED": tmp_path / "corpus" / "reviewed_features.csv",
        "NO_CONTACT": tmp_path / "corpus" / "no_contact_reference.csv",
    }
    for name, path in paths.items():
        monkeypatch.setattr(ec, name, path)
    return paths


def write_inputs(
    paths: dict[str, Path],
    run: Sequence[dict[str, str]] = (),
    reviewed_rows: Sequence[dict[str, str]] = (),
    no_contact: Sequence[dict[str, str]] = (),
) -> None:
    write_csv(paths["RUN"], RUN_COLUMNS, run)
    write_csv(paths["REVIEWED"], REVIEWED_COLUMNS, reviewed_rows)
    write_csv(paths["NO_CONTACT"], NO_CONTACT_COLUMNS, no_contact)


# ----------------------------------------------------------------------------
# outcome: how far the pipeline got on one clip
# ----------------------------------------------------------------------------


def test_a_clip_missing_from_the_run_is_not_in_the_run():
    assert ec.outcome(None) == ec.NOT_RUN


def test_a_setter_touch_is_a_found_contact():
    assert ec.outcome(found("m/1", 194)) == ec.FOUND


def test_a_setter_not_touching_is_fr30_s_no_setter_contact():
    assert ec.outcome(no_setter_contact("m/1")) == ec.NO_SETTER_CONTACT


def test_a_named_setter_without_a_verdict_is_fr30_unresolved():
    assert ec.outcome(unresolved("m/1")) == ec.UNRESOLVED


def test_a_serve_without_a_setter_stopped_at_fr10():
    assert ec.outcome(run_row("m/1", serve="131")) == ec.NO_SETTER


def test_a_calibrated_clip_without_a_serve_stopped_at_fr29():
    assert ec.outcome(run_row("m/1", status="ok")) == ec.NO_SERVE


@pytest.mark.parametrize("status", [
    "no calibration: FR-4's confidence is zero",
    "no calibration: confidence 0.275 is under 0.5",
])
def test_a_no_calibration_status_stopped_at_fr4_or_fr67(status: str):
    assert ec.outcome(run_row("m/1", status=status)) == ec.NO_CALIBRATION


def test_any_other_status_is_reported_with_the_status_itself():
    status = "analysed team serves: the analysed team's server at frame 40"
    assert ec.outcome(run_row("m/1", status=status)) == f"stopped earlier: {status}"


def test_a_status_that_only_mentions_no_calibration_is_not_a_calibration_stop():
    """The rule is that the status *starts* with it."""
    status = "error: no calibration file"
    assert ec.outcome(run_row("m/1", status=status)) == f"stopped earlier: {status}"


def test_the_furthest_stage_reached_decides_not_the_first_cell_filled():
    """A row with a serve and a setter is FR-30's, not FR-10's or FR-29's."""
    assert ec.outcome(run_row("m/1", serve="131", setter="7", touched="False")) == ec.NO_SETTER_CONTACT
    assert ec.outcome(run_row("m/1", serve="131", setter="7")) == ec.UNRESOLVED
    assert ec.outcome(run_row("m/1", serve="131")) == ec.NO_SETTER


# ----------------------------------------------------------------------------
# evaluate: the reviewed sets
# ----------------------------------------------------------------------------


def test_each_reviewed_clip_is_counted_under_its_outcome():
    run = by_clip([
        found("m/1", REFERENCE), found("m/2", REFERENCE), no_setter_contact("m/3"),
        unresolved("m/4"), run_row("m/5", serve="131"), run_row("m/6"),
        run_row("m/7", status="no calibration: a bounding line is missing"),
        run_row("m/8", status="analysed team serves"),
    ])
    clips = [f"m/{n}" for n in range(1, 10)]
    summary = ec.evaluate(run, [reviewed(c) for c in clips], [])
    assert summary["reviewedSets"] == len(clips)
    assert summary["outcomes"] == {
        ec.FOUND: 2, ec.NO_SETTER_CONTACT: 1, ec.UNRESOLVED: 1, ec.NO_SETTER: 1,
        ec.NO_SERVE: 1, ec.NO_CALIBRATION: 1, "stopped earlier: analysed team serves": 1,
        ec.NOT_RUN: 1,
    }


def test_run_rows_for_clips_not_reviewed_are_ignored():
    run = by_clip([found("m/1", REFERENCE), found("m/extra", REFERENCE + 9)])
    summary = ec.evaluate(run, [reviewed("m/1")], [])
    assert summary["reviewedSets"] == 1
    assert summary["errorsFrames"] == [0]


def test_errors_are_the_pipeline_minus_the_reference_sorted():
    run = by_clip([found("m/late", REFERENCE + 4), found("m/early", REFERENCE - 6), found("m/on", REFERENCE)])
    rows = [reviewed("m/late"), reviewed("m/early"), reviewed("m/on")]
    assert ec.evaluate(run, rows, [])["errorsFrames"] == [-6, 0, 4]


def test_the_reference_frame_is_the_clip_s_own():
    """Different references per clip: an error taken against another clip's
    reference would not be zero for both."""
    run = by_clip([found("m/1", 150), found("m/2", 250)])
    assert ec.evaluate(run, [reviewed("m/2", 250), reviewed("m/1", 150)], [])["errorsFrames"] == [0, 0]


def errors_at_each_tolerance() -> list[int]:
    """One error exactly at each tolerance, signs alternating, so the error at
    tolerance ``t`` is the boundary case for ``t``."""
    return [t if k % 2 else -t for k, t in enumerate(ec.TOLERANCES)]


def test_within_counts_every_reviewed_clip_in_the_denominator_and_the_found_in_the_other():
    """Errors sit exactly on the tolerances, so the share within ``t`` counts
    the errors up to and including ``t``. Two more reviewed clips have no found
    contact and count as misses in ``ofAll`` only."""
    errors = errors_at_each_tolerance()
    run = by_clip([found(f"m/{k}", REFERENCE + e) for k, e in enumerate(errors)] + [unresolved("m/u")])
    rows = [reviewed(f"m/{k}") for k in range(len(errors))] + [reviewed("m/u"), reviewed("m/absent")]
    summary = ec.evaluate(run, rows, [])
    assert list(summary["withinFrames"]) == [str(t) for t in ec.TOLERANCES]
    for k, t in enumerate(ec.TOLERANCES):
        within = summary["withinFrames"][str(t)]
        assert within["count"] == k + 1, t
        assert within["ofAll"] == pytest.approx((k + 1) / len(rows)), t
        assert within["ofFound"] == pytest.approx((k + 1) / len(errors)), t


def test_an_error_one_past_the_largest_tolerance_is_within_none():
    largest = max(ec.TOLERANCES)
    run = by_clip([found("m/1", REFERENCE - largest - 1)])
    summary = ec.evaluate(run, [reviewed("m/1")], [])
    assert all(w["count"] == 0 for w in summary["withinFrames"].values())
    assert summary["errorsFrames"] == [-largest - 1]


def test_a_negative_error_is_within_by_its_size():
    """Early by one frame is as near as late by one."""
    run = by_clip([found("m/1", REFERENCE - 1), found("m/2", REFERENCE + 1)])
    summary = ec.evaluate(run, [reviewed("m/1"), reviewed("m/2")], [])
    for t in ec.TOLERANCES:
        assert summary["withinFrames"][str(t)]["count"] == (2 if t >= 1 else 0)


def test_the_median_absolute_error_is_of_the_sizes_in_frames_and_milliseconds():
    """Errors -9, 1, 2: the median of the sizes is 2, where the median of the
    signed errors is 1 and the mean size 4."""
    run = by_clip([found("m/1", REFERENCE - 9), found("m/2", REFERENCE + 1), found("m/3", REFERENCE + 2)])
    summary = ec.evaluate(run, [reviewed("m/1"), reviewed("m/2"), reviewed("m/3")], [])
    assert summary["medianAbsoluteError"] == 2
    assert summary["medianAbsoluteErrorMs"] == pytest.approx(2 * 1000 / ec.FPS)


def test_an_even_count_of_errors_takes_the_mean_of_the_middle_two_sizes():
    run = by_clip([found("m/1", REFERENCE + 1), found("m/2", REFERENCE - 2)])
    summary = ec.evaluate(run, [reviewed("m/1"), reviewed("m/2")], [])
    assert summary["medianAbsoluteError"] == pytest.approx(1.5)


def test_the_milliseconds_follow_the_frame_rate(monkeypatch):
    run = by_clip([found("m/1", REFERENCE + 3)])
    monkeypatch.setattr(ec, "FPS", 2 * MEASURED_FPS)
    assert ec.evaluate(run, [reviewed("m/1")], [])["medianAbsoluteErrorMs"] == pytest.approx(3 * 1000 / (2 * MEASURED_FPS))


def test_the_frame_rate_is_the_footage_s_measured_one():
    assert ec.FPS == MEASURED_FPS


def test_a_found_contact_with_no_reference_frame_is_not_an_error():
    """It is still a found contact and still in the denominator of ``ofAll``."""
    run = by_clip([found("m/1", REFERENCE), found("m/2", REFERENCE + 50)])
    summary = ec.evaluate(run, [reviewed("m/1"), reviewed("m/2", None)], [])
    assert summary["outcomes"] == {ec.FOUND: 2}
    assert summary["errorsFrames"] == [0]
    assert summary["medianAbsoluteError"] == 0
    for t in ec.TOLERANCES:
        assert summary["withinFrames"][str(t)]["ofAll"] == pytest.approx(1 / 2)
        assert summary["withinFrames"][str(t)]["ofFound"] == pytest.approx(1.0)


def test_no_reviewed_rows_gives_none_for_every_share_and_median():
    summary = ec.evaluate(by_clip([found("m/1", REFERENCE)]), [], [])
    assert summary["reviewedSets"] == 0
    assert summary["outcomes"] == {}
    assert summary["errorsFrames"] == []
    assert summary["medianAbsoluteError"] is None
    assert summary["medianAbsoluteErrorMs"] is None
    for t in ec.TOLERANCES:
        assert summary["withinFrames"][str(t)] == {"count": 0, "ofAll": None, "ofFound": None}


def test_no_found_contact_gives_zero_of_all_and_none_of_found():
    """Reviewed clips that all missed: nothing was within, out of all of them;
    the share of the found has no denominator."""
    run = by_clip([unresolved("m/1"), no_setter_contact("m/2")])
    summary = ec.evaluate(run, [reviewed("m/1"), reviewed("m/2")], [])
    assert summary["medianAbsoluteError"] is None
    assert summary["medianAbsoluteErrorMs"] is None
    for t in ec.TOLERANCES:
        assert summary["withinFrames"][str(t)] == {"count": 0, "ofAll": 0.0, "ofFound": None}


# ----------------------------------------------------------------------------
# evaluate: the no-contact clips
# ----------------------------------------------------------------------------


def test_the_no_contact_verdicts_are_counted_per_judge():
    run = by_clip([
        no_setter_contact("d/1"), found("d/2", REFERENCE), no_setter_contact("d/3"),
        unresolved("a/1"), run_row("a/2"), run_row("a/3", status="no calibration: x"),
        run_row("a/4", serve="131"),
    ])
    no_contact = [
        judged("d/1", "developer"), judged("d/2", "developer"), judged("d/3", "developer"),
        judged("a/1", "assistant"), judged("a/2", "assistant"), judged("a/3", "assistant"),
        judged("a/4", "assistant"), judged("a/absent", "assistant"),
    ]
    assert ec.evaluate(run, [], no_contact)["noContactClips"] == {
        "developer": {"no setter contact": 2, "false contact": 1, "unresolved or not reached": 0},
        "assistant": {"no setter contact": 0, "false contact": 0, "unresolved or not reached": 5},
    }


def test_a_judge_with_one_verdict_still_reports_the_other_two_as_zero():
    """The docstring: "zeros included". A missing key would read as "not
    counted", where zero false contacts is the result wanted."""
    summary = ec.evaluate(by_clip([no_setter_contact("n/1")]), [], [judged("n/1", "developer")])
    assert summary["noContactClips"] == {"developer": dict.fromkeys(VERDICTS, 0) | {"no setter contact": 1}}
    assert list(summary["noContactClips"]["developer"]) == list(VERDICTS)


def test_the_no_contact_clips_do_not_enter_the_reviewed_sets():
    run = by_clip([found("n/1", REFERENCE + 40), found("r/1", REFERENCE)])
    summary = ec.evaluate(run, [reviewed("r/1")], [judged("n/1", "developer")])
    assert summary["reviewedSets"] == 1
    assert summary["outcomes"] == {ec.FOUND: 1}
    assert summary["errorsFrames"] == [0]


def test_no_no_contact_clips_gives_no_judges():
    assert ec.evaluate({}, [], [])["noContactClips"] == {}


# ----------------------------------------------------------------------------
# main: reading, refusing, writing
# ----------------------------------------------------------------------------


def a_small_corpus(paths: dict[str, Path]) -> None:
    write_inputs(
        paths,
        run=[found("m/1", REFERENCE + 1), unresolved("m/2"), no_setter_contact("n/1")],
        reviewed_rows=[reviewed("m/1"), reviewed("m/2")],
        no_contact=[judged("n/1", "developer")],
    )


def test_main_prints_the_evaluation_of_the_three_files(inputs, capsys):
    a_small_corpus(inputs)
    assert ec.main([]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(json.dumps(ec.evaluate(
        by_clip([found("m/1", REFERENCE + 1), unresolved("m/2"), no_setter_contact("n/1")]),
        [reviewed("m/1"), reviewed("m/2")],
        [judged("n/1", "developer")],
    )))
    assert printed["errorsFrames"] == [1]
    assert printed["noContactClips"] == {"developer": {"no setter contact": 1, "false contact": 0, "unresolved or not reached": 0}}


def test_output_writes_exactly_what_is_printed_creating_its_folder(inputs, tmp_path, capsys):
    a_small_corpus(inputs)
    target = tmp_path / "new" / "folder" / "summary.json"
    assert ec.main(["--output", str(target)]) == 0
    assert target.read_text(encoding="utf-8") == capsys.readouterr().out


def test_without_output_nothing_is_written_beside_the_inputs(inputs, capsys):
    a_small_corpus(inputs)
    before = sorted(p for p in inputs["RUN"].parents[1].rglob("*"))
    assert ec.main([]) == 0
    assert sorted(p for p in inputs["RUN"].parents[1].rglob("*")) == before


@pytest.mark.parametrize("missing", ["RUN", "REVIEWED", "NO_CONTACT"])
def test_a_missing_file_exits_one_naming_it(inputs, capsys, missing):
    a_small_corpus(inputs)
    inputs[missing].unlink()
    assert ec.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert f"{inputs[missing]} cannot be read" in captured.err
    for other, path in inputs.items():
        if other != missing:
            assert str(path) not in captured.err


MISSING_COLUMN_CASES = [("RUN", RUN_COLUMNS, c) for c in RUN_COLUMNS] + [
    ("REVIEWED", REVIEWED_COLUMNS, c) for c in REVIEWED_COLUMNS
] + [("NO_CONTACT", NO_CONTACT_COLUMNS, c) for c in NO_CONTACT_COLUMNS]


@pytest.mark.parametrize("name, columns, dropped", MISSING_COLUMN_CASES)
def test_a_file_without_a_column_it_reads_exits_one_naming_the_file_and_column(inputs, capsys, name, columns, dropped):
    a_small_corpus(inputs)
    with inputs[name].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    write_csv(inputs[name], [c for c in columns if c != dropped], rows)
    assert ec.main([]) == 1
    err = capsys.readouterr().err
    assert f"error: {inputs[name]} lacks the column(s) {dropped}" in err


def test_every_missing_column_is_named(inputs, capsys):
    a_small_corpus(inputs)
    write_csv(inputs["RUN"], ("clip_id", "status", "set_contact"), [])
    assert ec.main([]) == 1
    assert "lacks the column(s) serve_contact, setter_track, setter_touched" in capsys.readouterr().err


def test_an_empty_file_is_refused_as_lacking_its_columns(inputs, capsys):
    a_small_corpus(inputs)
    inputs["NO_CONTACT"].write_text("", encoding="utf-8")
    assert ec.main([]) == 1
    assert f"{inputs['NO_CONTACT']} lacks the column(s) clip_id, judged_by" in capsys.readouterr().err


def test_extra_columns_are_ignored(inputs, capsys):
    write_csv(inputs["RUN"], RUN_COLUMNS + ("set_contact_s",), [found("m/1", REFERENCE)])
    write_csv(inputs["REVIEWED"], ("direction",) + REVIEWED_COLUMNS, [reviewed("m/1")])
    write_csv(inputs["NO_CONTACT"], NO_CONTACT_COLUMNS + ("note",), [])
    assert ec.main([]) == 0
    assert json.loads(capsys.readouterr().out)["errorsFrames"] == [0]


@pytest.mark.parametrize("frame", ["200.5", "two hundred", " "])
def test_a_reference_frame_that_is_not_a_whole_number_is_refused(inputs, capsys, frame):
    write_inputs(inputs, run=[found("m/1", REFERENCE)], reviewed_rows=[reviewed("m/1", frame)])
    assert ec.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {inputs['REVIEWED']}: m/1 has frame {frame!r}, not a whole number\n"


@pytest.mark.parametrize("contact", ["194.0", "", "n/a"])
def test_a_found_contact_frame_that_is_not_a_whole_number_is_refused(inputs, capsys, contact):
    row = found("m/1", REFERENCE)
    row["set_contact"] = contact
    write_inputs(inputs, run=[row], reviewed_rows=[reviewed("m/1")])
    assert ec.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {inputs['RUN']}: m/1 has frame {contact!r}, not a whole number\n"


def test_a_bad_frame_names_the_clip_it_is_on_not_another():
    """Two found contacts; only the second clip's reference is bad."""
    run = by_clip([found("m/good", REFERENCE), found("m/bad", REFERENCE)])
    with pytest.raises(ec.EvaluationError, match=r": m/bad has frame '2x0', not a whole number$"):
        ec.evaluate(run, [reviewed("m/good"), reviewed("m/bad", "2x0")], [])


def test_evaluate_names_the_run_for_a_bad_contact_and_the_reviewed_file_for_a_bad_reference():
    """``evaluate`` itself raises, naming the module's own paths, so the
    message is right whoever calls it."""
    bad_contact = found("m/1", REFERENCE)
    bad_contact["set_contact"] = "x"
    with pytest.raises(ec.EvaluationError, match="^" + re.escape(f"{ec.RUN}: m/1 has frame 'x'")):
        ec.evaluate(by_clip([bad_contact]), [reviewed("m/1")], [])
    with pytest.raises(ec.EvaluationError, match="^" + re.escape(f"{ec.REVIEWED}: m/1 has frame 'y'")):
        ec.evaluate(by_clip([found("m/1", REFERENCE)]), [reviewed("m/1", "y")], [])


def test_a_bad_frame_where_it_is_not_used_is_not_read():
    """The docstring: frames are checked only where used. A bad reference on a
    clip with no found contact, and a bad contact on a clip not reviewed,
    stop nothing."""
    stray = run_row("m/other", serve="131", setter="7", contact="n/a", touched="True")
    summary = ec.evaluate(by_clip([unresolved("m/1"), stray]), [reviewed("m/1", "n/a")], [])
    assert summary["outcomes"] == {ec.UNRESOLVED: 1}


def test_nothing_is_written_to_output_when_an_input_is_refused(inputs, tmp_path, capsys):
    a_small_corpus(inputs)
    inputs["REVIEWED"].unlink()
    target = tmp_path / "out" / "summary.json"
    assert ec.main(["--output", str(target)]) == 1
    assert not target.exists()


def test_the_default_inputs_are_the_corpus_files_and_the_run():
    assert ec.REVIEWED == SHIPPED_REVIEWED
    assert ec.NO_CONTACT == SHIPPED_NO_CONTACT
    assert ec.RUN == REPO_ROOT / "data" / "derived" / "corpus_run.csv"


# ----------------------------------------------------------------------------
# The shipped no-contact reference
# ----------------------------------------------------------------------------


def shipped(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_the_shipped_no_contact_reference_is_the_recorded_twenty_four_clips():
    """24 clips, 5 judged by the developer and 19 by the assistant, each a clip
    of the corpus, none twice, and none among the 90 reviewed sets: a reviewed
    set has a setter contact by definition."""
    rows = shipped(SHIPPED_NO_CONTACT)
    clips = [r["clip_id"] for r in rows]
    assert len(rows) == SHIPPED_NO_CONTACT_ROWS
    assert len(set(clips)) == len(clips)
    assert {j: sum(r["judged_by"] == j for r in rows) for j in {r["judged_by"] for r in rows}} == {
        "developer": SHIPPED_BY_DEVELOPER, "assistant": SHIPPED_BY_ASSISTANT,
    }
    corpus = {r["clip_id"] for r in shipped(CLIPS_TABLE)}
    assert [c for c in clips if c not in corpus] == []
    reviewed_sets = {r["clip_id"] for r in shipped(SHIPPED_REVIEWED)}
    assert [c for c in clips if c in reviewed_sets] == []


def test_the_shipped_no_contact_reference_has_the_columns_the_tool_reads():
    with SHIPPED_NO_CONTACT.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert set(NO_CONTACT_COLUMNS) <= set(header)
