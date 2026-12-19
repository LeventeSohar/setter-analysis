"""
Tests for ``tools/analyse_rally.py``, the single-rally runner (FR-21).

The tool composes the corpus runner's chain and FR-34's ``position`` model. Its
own logic is what is tested here: why the chain gave no position
(``stopped``), the model's held-out precision for one zone (``precision``), the
zone and its confidence (``predict``), and the command line (``main``): the row
it hands the chain, its exit codes, its JSON and ``--output``.

No video, no model, no OpenCV, no other stage (NFR-R8). ``run_corpus.run_clip``
is replaced by a stand-in returning a summary dict, ``frame_count`` (cv2) by one
returning a header count, and ``REVIEWED`` by a small synthetic table written
under ``tmp_path``. ``frame_count`` itself is tested against a stand-in ``cv2``
module, so nothing is opened. The config is a stub with no defaults, or a file
holding only the classifier's key.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from src.classify.classifier import (
    CONFIG_KEY_PENALTY,
    DIRECTIONS,
    DirectionClassifier,
    FeatureRow,
)
from src.classify.cli import read_rows
from tools import analyse_rally, run_corpus
from tools.analyse_rally import (
    CLIP_GROUP,
    CONFIDENCE_PARTS,
    FEATURE_SET,
    checksum,
    main,
    precision,
    predict,
    stopped,
)

LEFT, MIDDLE, RIGHT = DIRECTIONS
# Kept before any test patches it, for the tests of frame_count through main.
REAL_FRAME_COUNT = analyse_rally.frame_count
REPO_ROOT = Path(__file__).resolve().parents[1]

# Chosen for the tests, not read from the shipped config.
PENALTY = 10.0

# The header count the stand-in ``frame_count`` reports.
FRAMES = 300


class Reached(Exception):
    """Raised by a stand-in to show the run got that far."""


class StubConfig:
    """A config object with no loader behind it and no defaults."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = dict(values)

    def get(self, key: str) -> object:
        if key not in self._values:
            raise KeyError(f"{key} is not set")
        return self._values[key]


def stub_config() -> StubConfig:
    return StubConfig({CONFIG_KEY_PENALTY: PENALTY})


# ----------------------------------------------------------------------------
# The synthetic reviewed table
# ----------------------------------------------------------------------------

TABLE_COLUMNS = (
    "clip_id", "match_id", "direction", "net_distance", "shoulder_angle", "lateral_position",
)

# Two matches; the lateral position separates the three directions and the net
# distance does not. b/4 is a RIGHT set from the middle, so the held-out
# evaluation gets one row wrong in each of two directions.
TABLE = [
    ("a/1", "a", LEFT, 0.5, 1.0),
    ("a/2", "a", LEFT, 1.0, 1.5),
    ("a/3", "a", MIDDLE, 0.3, 4.5),
    ("a/4", "a", MIDDLE, 0.8, 4.0),
    ("a/5", "a", RIGHT, 1.2, 8.0),
    ("a/6", "a", RIGHT, 0.6, 7.5),
    ("b/1", "b", LEFT, 0.7, 1.2),
    ("b/2", "b", MIDDLE, 0.4, 4.4),
    ("b/3", "b", RIGHT, 0.9, 7.8),
    ("b/4", "b", RIGHT, 0.5, 4.6),
]

# A setter at 0.6 m from the net and 1.0 m across. The position model says
# LEFT; the distance model alone says MIDDLE (asserted below, not assumed).
NET, LATERAL = 0.6, 1.0

# Measured on TABLE by ``evaluate`` (position, leave one match out),
# 2026-12-19: LEFT predicted 4 times, 3 of them LEFT, every LEFT found. So
# LEFT's precision is 3/4 while its recall is 1 and the accuracy 8/10.
LEFT_PRECISION = 0.75


def write_table(path: Path, rows=TABLE) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(TABLE_COLUMNS)
        for clip, match, direction, net, lateral in rows:
            writer.writerow((clip, match, direction, net, "", lateral))
    return path


@pytest.fixture(name="table")
def table_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The synthetic table, standing in for ``corpus/reviewed_features.csv``."""
    path = write_table(tmp_path / "reviewed.csv")
    monkeypatch.setattr(analyse_rally, "REVIEWED", path)
    return path


def feature_rows() -> list[FeatureRow]:
    return [FeatureRow(c, m, d, n, None, lat) for c, m, d, n, lat in TABLE]


def summary(**changes: Any) -> dict[str, Any]:
    """A summary of a clip the chain ran through, every stage part at 1.0."""
    base: dict[str, Any] = {
        "clip_id": f"{CLIP_GROUP}/rally",
        "status": "ok",
        "serve_contact": 131,
        "setter_track": 11,
        "setter_touched": True,
        "set_contact": 194,
        "net_distance": NET,
        "lateral_position": LATERAL,
        **{key: 1.0 for key in CONFIDENCE_PARTS},
    }
    base.update(changes)
    return base


# ----------------------------------------------------------------------------
# The constants the docstring states
# ----------------------------------------------------------------------------


def test_the_model_is_fr34_s_position_set():
    from src.classify.classifier import FEATURE_SETS

    assert FEATURE_SET == "position"
    assert FEATURE_SETS[FEATURE_SET] == ("net_distance", "lateral_position")


def test_the_confidence_parts_are_fr67_fr8_fr29_and_fr10():
    """The docstring: 'the confidences of the stages in CONFIDENCE_PARTS ...
    (FR-6/7, FR-8, FR-29, FR-10)'."""
    assert set(CONFIDENCE_PARTS) == {
        "fr67_confidence", "fr8_confidence", "fr29_confidence", "fr10_confidence",
    }


@pytest.mark.parametrize("left_out", ["fr5_confidence", "fr4_confidence"])
def test_fr5_and_fr4_are_not_confidence_parts(left_out: str):
    """FR-5's is every track's worst margin; FR-4's only gates FR-6/7."""
    assert left_out not in CONFIDENCE_PARTS


def test_the_reviewed_table_is_the_corpus_s():
    assert analyse_rally.REVIEWED == REPO_ROOT / "corpus" / "reviewed_features.csv"


def test_the_docstring_s_held_out_accuracy_is_the_shipped_table_s():
    """The docstring: '40 of 90 leave one match out, against 39 for always
    MIDDLE'. Read from the docstring and checked against the shipped table and
    config, so neither number is restated here."""
    from src.config.loader import load_config

    hit = re.search(
        r"(\d+) of (\d+)\s+leave one match out, against (\d+) for always MIDDLE",
        analyse_rally.__doc__,
    )
    assert hit, "the docstring no longer states the model's held-out accuracy"
    correct, total, majority = (int(g) for g in hit.groups())
    stage = DirectionClassifier(load_config(REPO_ROOT / "config" / "default.yaml"))
    rows = read_rows(REPO_ROOT / "corpus" / "reviewed_features.csv")
    position = stage.evaluate(rows, FEATURE_SET).pooled
    always = stage.evaluate(rows, "majority")
    assert (position.correct, position.total) == (correct, total)
    assert always.pooled.correct == majority
    assert set(always.predictions.values()) == {MIDDLE}


def test_importing_the_tool_does_not_import_cv2():
    code = "import sys, tools.analyse_rally; print('cv2' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    assert out.strip() == "False"


# ----------------------------------------------------------------------------
# checksum
# ----------------------------------------------------------------------------


def test_the_checksum_is_the_sha256_of_the_whole_file_past_one_block(tmp_path: Path):
    """Longer than the 1 MiB read, so a checksum of the first block alone differs."""
    data = bytes(range(256)) * 4097 + b"tail"
    path = tmp_path / "clip.mp4"
    path.write_bytes(data)
    assert checksum(path) == hashlib.sha256(data).hexdigest()
    assert checksum(path) != hashlib.sha256(data[: 1 << 20]).hexdigest()


# ----------------------------------------------------------------------------
# stopped: why the chain gives no position, in order
# ----------------------------------------------------------------------------

# Each reason, the change that triggers it, and a fragment its message holds.
REASONS = [
    ({"status": "near serve: the analysed team serves"}, "the chain stopped: near serve: the analysed team serves"),
    ({"serve_contact": None}, "no serve contact found (FR-29)"),
    ({"setter_track": None}, "no setter named (FR-10)"),
    ({"setter_touched": False}, "the setter did not touch the ball (FR-30)"),
    ({"set_contact": None}, "the set contact is undecided (FR-30)"),
    ({"net_distance": None}, "no setter position before the set (FR-33)"),
]


def test_a_summary_with_a_position_has_not_stopped():
    assert stopped(summary()) is None


@pytest.mark.parametrize("index", range(len(REASONS)), ids=[r[1].split(" (")[0] for r in REASONS])
def test_each_reason_is_given_ahead_of_every_later_one(index: int):
    """Every condition from this one on is broken; the first is the one named."""
    changes: dict[str, Any] = {}
    for change, _ in REASONS[index:]:
        changes.update(change)
    reason = stopped(summary(**changes))
    assert reason is not None
    assert reason.startswith(REASONS[index][1])


@pytest.mark.parametrize("index", range(len(REASONS)), ids=[r[1].split(" (")[0] for r in REASONS])
def test_each_reason_alone_stops_the_chain(index: int):
    reason = stopped(summary(**REASONS[index][0]))
    assert reason is not None
    assert reason.startswith(REASONS[index][1])


def test_a_missing_status_is_a_stopped_chain_naming_it():
    s = summary()
    del s["status"]
    assert stopped(s) == "the chain stopped: no status recorded"


def test_a_missing_key_counts_as_not_found():
    s = summary()
    del s["serve_contact"]
    assert stopped(s) == "no serve contact found (FR-29)"


def test_a_lateral_position_alone_missing_is_no_position():
    assert stopped(summary(lateral_position=None)) == "no setter position before the set (FR-33)"


def test_an_undecided_touch_with_a_set_contact_is_not_a_stop():
    """Only ``setter_touched`` False is "no set"; None is not the same answer."""
    assert stopped(summary(setter_touched=None)) is None


def test_a_zero_frame_or_zero_track_is_found_not_missing():
    assert stopped(summary(serve_contact=0, setter_track=0, set_contact=0, net_distance=0.0, lateral_position=0.0)) is None


# ----------------------------------------------------------------------------
# precision
# ----------------------------------------------------------------------------

# Rows are the true direction, columns the predicted, LEFT, MIDDLE, RIGHT.
# LEFT predicted 3 times, 2 right; MIDDLE 6 times, 3 right; RIGHT once, right.
# The recalls are 2/3, 3/4 and 1/3, so precision and recall differ for MIDDLE
# and RIGHT.
CONFUSION = ((2, 1, 0), (1, 3, 0), (0, 2, 1))


@pytest.mark.parametrize(
    "zone, expected", [(LEFT, 2 / 3), (MIDDLE, 3 / 6), (RIGHT, 1 / 1)]
)
def test_precision_is_the_share_of_a_zone_s_predictions_that_were_right(zone: str, expected: float):
    assert precision(CONFUSION, zone) == pytest.approx(expected)


def test_precision_is_not_recall():
    middle = DIRECTIONS.index(MIDDLE)
    recall = CONFUSION[middle][middle] / sum(CONFUSION[middle])
    assert precision(CONFUSION, MIDDLE) != pytest.approx(recall)


def test_a_zone_never_predicted_has_precision_zero():
    confusion = ((1, 0, 0), (0, 1, 0), (1, 1, 0))
    assert precision(confusion, RIGHT) == 0.0


def test_an_empty_confusion_has_precision_zero_for_every_zone():
    for zone in DIRECTIONS:
        assert precision(((0, 0, 0),) * 3, zone) == 0.0


# ----------------------------------------------------------------------------
# predict
# ----------------------------------------------------------------------------


def test_the_table_s_left_precision_is_the_one_measured(table):
    """Pins the comment on LEFT_PRECISION to the table, so a changed table fails here."""
    evaluation = DirectionClassifier(stub_config()).evaluate(feature_rows(), FEATURE_SET)
    assert precision(evaluation.pooled.confusion, LEFT) == LEFT_PRECISION
    left = DIRECTIONS.index(LEFT)
    assert LEFT_PRECISION != evaluation.pooled.accuracy
    assert LEFT_PRECISION != evaluation.pooled.confusion[left][left] / sum(evaluation.pooled.confusion[left])


def test_the_zone_is_the_position_model_s_fitted_on_the_table(table):
    """And not the distance model's, which answers differently here."""
    stage = DirectionClassifier(stub_config())
    probe = FeatureRow("x", "", "", NET, None, LATERAL)
    position = stage.fit(read_rows(table), "position").predict(probe)
    distance = stage.fit(read_rows(table), "distance").predict(probe)
    assert position != distance
    assert predict(summary(), stub_config())["zone"] == position == LEFT


@pytest.mark.parametrize("net, lateral", [(1.2, 8.0), (0.6, 4.5), (0.3, 8.0), (1.2, 1.0)])
def test_the_zone_agrees_with_the_fitted_model_across_the_court(table, net: float, lateral: float):
    stage = DirectionClassifier(stub_config())
    expected = stage.fit(read_rows(table), FEATURE_SET).predict(FeatureRow("x", "", "", net, None, lateral))
    assert predict(summary(net_distance=net, lateral_position=lateral), stub_config())["zone"] == expected


def test_the_table_is_read_when_predicting_not_when_imported(tmp_path, monkeypatch):
    """Flipping the table's labels moves the answer, so the patched table is the one used."""
    flipped = [(c, m, {LEFT: RIGHT, RIGHT: LEFT}.get(d, d), n, lat) for c, m, d, n, lat in TABLE]
    monkeypatch.setattr(analyse_rally, "REVIEWED", write_table(tmp_path / "flipped.csv", flipped))
    assert predict(summary(), stub_config())["zone"] == RIGHT


def test_the_model_precision_is_the_held_out_precision_of_the_predicted_zone(table):
    result = predict(summary(), stub_config())
    assert result["confidenceParts"]["model_precision"] == LEFT_PRECISION


def test_the_model_precision_is_rounded_to_three_places(table):
    """MIDDLE's held-out precision on the table is 2/3."""
    result = predict(summary(net_distance=0.6, lateral_position=4.5), stub_config())
    assert result["zone"] == MIDDLE
    assert result["confidenceParts"]["model_precision"] == round(2 / 3, 3)


def test_with_every_stage_at_one_the_confidence_is_the_model_s_precision(table):
    assert predict(summary(), stub_config())["confidence"] == LEFT_PRECISION


def test_the_confidence_is_the_smallest_part_never_the_average(table):
    parts = {"fr67_confidence": 0.82, "fr8_confidence": 0.9, "fr29_confidence": 0.95, "fr10_confidence": 0.55}
    result = predict(summary(**parts), stub_config())
    values = [*parts.values(), LEFT_PRECISION]
    assert result["confidence"] == min(values) == parts["fr10_confidence"]
    assert result["confidence"] != pytest.approx(sum(values) / len(values))


@pytest.mark.parametrize("key", CONFIDENCE_PARTS)
def test_each_stage_part_can_cap_the_confidence(table, key: str):
    low = 0.123
    assert predict(summary(**{key: low}), stub_config())["confidence"] == low


def test_the_parts_reported_are_the_stages_and_the_model_s(table):
    parts = predict(summary(), stub_config())["confidenceParts"]
    assert set(parts) == {*CONFIDENCE_PARTS, "model_precision"}


@pytest.mark.parametrize("value", [0.0, 0.01])
def test_fr5_s_confidence_is_not_a_part_even_when_present(table, value: float):
    result = predict(summary(fr5_confidence=value), stub_config())
    assert "fr5_confidence" not in result["confidenceParts"]
    assert result["confidence"] == LEFT_PRECISION


def test_fr4_s_confidence_is_not_a_part_even_when_present(table):
    result = predict(summary(fr4_confidence=0.01), stub_config())
    assert "fr4_confidence" not in result["confidenceParts"]
    assert result["confidence"] == LEFT_PRECISION


def test_parts_absent_from_the_summary_are_skipped_and_reported_as_none(table):
    s = summary(fr67_confidence=0.9)
    for key in ("fr8_confidence", "fr29_confidence", "fr10_confidence"):
        del s[key]
    result = predict(s, stub_config())
    assert result["confidence"] == LEFT_PRECISION
    assert [result["confidenceParts"][k] for k in ("fr8_confidence", "fr29_confidence", "fr10_confidence")] == [None] * 3
    assert result["confidenceParts"]["fr67_confidence"] == 0.9


def test_a_part_recorded_as_none_is_skipped_too(table):
    result = predict(summary(fr10_confidence=None, fr8_confidence=0.8), stub_config())
    assert result["confidence"] == LEFT_PRECISION


def test_a_stage_part_of_zero_is_counted_not_skipped(table):
    assert predict(summary(fr29_confidence=0.0), stub_config())["confidence"] == 0.0


def test_the_model_is_described_with_its_held_out_count(table):
    evaluation = DirectionClassifier(stub_config()).evaluate(feature_rows(), FEATURE_SET)
    model = predict(summary(), stub_config())["model"]
    assert model == {
        "featureSet": FEATURE_SET,
        "heldOut": f"{evaluation.pooled.correct}/{len(TABLE)} leave one match out",
    }


def test_predict_uses_the_config_s_penalty(table):
    from src.classify.classifier import ClassifyError

    with pytest.raises(ClassifyError, match=r"classify\.ridge_penalty is not available"):
        predict(summary(), StubConfig({}))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


@pytest.fixture(name="rally")
def rally_fixture(tmp_path: Path, table, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """A clip file of arbitrary bytes, a config file, and the chain replaced.

    ``state.summary`` is what the stand-in ``run_clip`` returns once
    ``state.answers`` (summaries or exceptions, one per call, in order) is
    used up; ``state.calls`` holds the arguments of each call.
    ``frame_count`` reports ``FRAMES``.
    """
    clip = tmp_path / "clips" / "rally_0042.mp4"
    clip.parent.mkdir()
    clip.write_bytes(b"not a video, only bytes to checksum" * 100)
    config = tmp_path / "config.yaml"
    config.write_text(f"classify:\n  ridge_penalty: {PENALTY}\n", encoding="utf-8")
    state = types.SimpleNamespace(
        clip=clip, config=config, summary=summary(clip_id=f"{CLIP_GROUP}/rally_0042"),
        calls=[], counted=[], answers=[],
    )

    def run_clip(row: dict, config: Any, config_print: str, force: bool) -> dict:
        state.calls.append(types.SimpleNamespace(row=row, config=config, config_print=config_print, force=force))
        if state.answers:
            answer = state.answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return answer
        return state.summary

    def frame_count(path: Path) -> int:
        state.counted.append(path)
        return FRAMES

    monkeypatch.setattr(run_corpus, "run_clip", run_clip)
    monkeypatch.setattr(analyse_rally, "frame_count", frame_count)
    return state


def run(rally, *extra: str) -> int:
    return main([str(rally.clip), "--config", str(rally.config), *extra])


def test_main_hands_the_chain_the_clip_as_a_corpus_row(rally):
    assert run(rally) == 0
    [call] = rally.calls
    assert call.row == {
        "clip_id": f"{CLIP_GROUP}/rally_0042",
        "file": str(rally.clip.resolve()),
        "sha256": hashlib.sha256(rally.clip.read_bytes()).hexdigest(),
        "first_frame": "0",
        "last_frame": str(FRAMES - 1),
    }


def test_main_resolves_a_relative_clip_path(rally, monkeypatch):
    monkeypatch.chdir(rally.clip.parent)
    assert main([rally.clip.name, "--config", str(rally.config)]) == 0
    [call] = rally.calls
    assert call.row["file"] == str(rally.clip.resolve())
    assert Path(call.row["file"]).is_absolute()


def test_main_hands_the_chain_the_loaded_config_and_its_fingerprint(rally):
    run(rally)
    [call] = rally.calls
    assert call.config.get(CONFIG_KEY_PENALTY) == PENALTY
    assert call.config_print == run_corpus.fingerprint(rally.config)


@pytest.mark.parametrize("flags, force", [((), False), (("--force",), True)])
def test_force_is_passed_through_to_the_chain(rally, flags, force: bool):
    run(rally, *flags)
    assert [c.force for c in rally.calls] == [force]


def test_the_frame_range_is_given_as_strings(rally):
    run(rally, "--first", "15", "--last", "404")
    [call] = rally.calls
    assert (call.row["first_frame"], call.row["last_frame"]) == ("15", "404")


def test_with_last_given_the_header_is_not_read(rally):
    run(rally, "--last", "404")
    assert rally.counted == []


def test_without_last_the_last_frame_is_the_header_count_less_one(rally):
    run(rally, "--first", "15")
    assert rally.counted == [rally.clip.resolve()]
    assert rally.calls[0].row["last_frame"] == str(FRAMES - 1)


def test_with_last_given_main_runs_without_opencv(rally, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setattr(analyse_rally, "frame_count", lambda clip: (_ for _ in ()).throw(Reached("cv2")))
    assert run(rally, "--last", "404") == 0


def test_a_clip_with_a_position_exits_zero_with_the_zone_and_its_confidence(rally, capsys):
    rally.summary = summary(clip_id=f"{CLIP_GROUP}/rally_0042", fr10_confidence=0.55)
    assert run(rally, "--first", "15", "--last", "404") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["clip"] == str(rally.clip.resolve())
    assert result["frames"] == [15, 404]
    assert result["setContact"] == rally.summary["set_contact"]
    assert result["setterPosition"] == {"netDistance": NET, "lateralPosition": LATERAL}
    assert result["zone"] == LEFT
    assert result["confidence"] == 0.55
    assert result["confidenceParts"]["model_precision"] == LEFT_PRECISION
    assert result["model"]["featureSet"] == FEATURE_SET
    assert "reason" not in result


def test_a_stopped_chain_exits_two_with_its_reason_and_no_zone(rally, capsys):
    rally.summary = summary(setter_track=None, net_distance=None, lateral_position=None, set_contact=None)
    assert run(rally) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["zone"] is None
    assert result["confidence"] is None
    assert result["reason"] == "no setter named (FR-10)"
    assert result["setContact"] is None
    assert result["setterPosition"] == {"netDistance": None, "lateralPosition": None}
    assert "confidenceParts" not in result


def test_no_setter_contact_exits_two_even_with_a_position(rally, capsys):
    rally.summary = summary(setter_touched=False)
    assert run(rally) == 2
    assert json.loads(capsys.readouterr().out)["reason"].startswith("the setter did not touch the ball")


def test_a_missing_clip_exits_one_naming_it_and_runs_nothing(rally, capsys):
    rally.clip.unlink()
    assert run(rally) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == f"error: no clip at {rally.clip.resolve()}"
    assert rally.calls == []


def test_a_folder_is_not_a_clip(rally, capsys):
    assert main([str(rally.clip.parent), "--config", str(rally.config)]) == 1
    assert "error: no clip at" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags, shown",
    [(("--first", "10", "--last", "5"), "10..5"), (("--first", "-1", "--last", "5"), "-1..5")],
    ids=["last-before-first", "negative-first"],
)
def test_an_empty_frame_range_exits_one_naming_it(rally, capsys, flags, shown: str):
    assert run(rally, *flags) == 1
    assert capsys.readouterr().err.strip() == f"error: the frame range {shown} is empty"
    assert rally.calls == []


def test_a_one_frame_range_is_not_empty(rally):
    assert run(rally, "--first", "7", "--last", "7") == 0


def test_a_header_with_no_frames_is_an_empty_range(rally, monkeypatch, capsys):
    monkeypatch.setattr(analyse_rally, "frame_count", lambda clip: 0)
    assert run(rally) == 1
    assert capsys.readouterr().err.strip() == "error: the frame range 0..-1 is empty"


def test_an_unopenable_clip_exits_one_with_frame_count_s_message(rally, monkeypatch, capsys):
    def unopenable(clip: Path) -> int:
        raise OSError(f"cannot open {clip}")

    monkeypatch.setattr(analyse_rally, "frame_count", unopenable)
    assert run(rally) == 1
    assert capsys.readouterr().err.strip() == f"error: cannot open {rally.clip.resolve()}"


def test_an_unreadable_config_exits_one_with_a_message(rally, capsys):
    rally.config.write_text("classify: [unclosed\n", encoding="utf-8")
    assert run(rally) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert str(rally.config) in err
    assert rally.calls == []


def test_a_missing_config_exits_one_naming_it(rally, capsys):
    rally.config.unlink()
    assert run(rally) == 1
    assert str(rally.config) in capsys.readouterr().err
    assert rally.calls == []


def test_a_config_without_the_classifier_s_key_exits_one_naming_it(rally, capsys):
    rally.config.write_text("other:\n  key: 1\n", encoding="utf-8")
    assert run(rally) == 1
    assert "classify.ridge_penalty" in capsys.readouterr().err


def test_a_missing_table_exits_one_naming_it(rally, tmp_path, monkeypatch, capsys):
    missing = tmp_path / "nowhere.csv"
    monkeypatch.setattr(analyse_rally, "REVIEWED", missing)
    assert run(rally) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(missing) in captured.err


def test_a_table_with_a_bad_cell_exits_one_naming_its_line(rally, tmp_path, monkeypatch, capsys):
    bad = write_table(tmp_path / "bad.csv", [*TABLE[:2], ("a/x", "a", LEFT, "near", 1.0), *TABLE[2:]])
    monkeypatch.setattr(analyse_rally, "REVIEWED", bad)
    assert run(rally) == 1
    assert f"{bad} line 4" in capsys.readouterr().err


def test_a_table_missing_a_direction_exits_one_naming_it(rally, tmp_path, monkeypatch, capsys):
    no_right = write_table(tmp_path / "no_right.csv", [r for r in TABLE if r[2] != RIGHT])
    monkeypatch.setattr(analyse_rally, "REVIEWED", no_right)
    assert run(rally) == 1
    assert capsys.readouterr().err.strip() == "error: the rows hold no RIGHT to fit on"


def test_output_writes_exactly_what_is_printed_creating_its_folder(rally, tmp_path, capsys):
    out = tmp_path / "new" / "folder" / "summary.json"
    assert run(rally, "--output", str(out)) == 0
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out


def test_output_is_written_for_a_stopped_chain_too(rally, tmp_path, capsys):
    rally.summary = summary(serve_contact=None)
    out = tmp_path / "stopped.json"
    assert run(rally, "--output", str(out)) == 2
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["reason"] == "no serve contact found (FR-29)"


def test_nothing_is_written_when_an_input_is_unusable(rally, tmp_path):
    rally.clip.unlink()
    out = tmp_path / "never.json"
    assert run(rally, "--output", str(out)) == 1
    assert not out.exists()


# ----------------------------------------------------------------------------
# A summary cached before the stage confidences were recorded
# ----------------------------------------------------------------------------


def stale(**changes: Any) -> dict[str, Any]:
    """A summary of a clip that reached a position, cached without FR-10's part."""
    s = summary(clip_id=f"{CLIP_GROUP}/rally_0042", cached=True, **changes)
    del s["fr10_confidence"]
    return s


@pytest.mark.parametrize("missing", CONFIDENCE_PARTS)
def test_a_cached_summary_missing_a_part_is_rerun_once_forced(rally, missing: str):
    old = summary(clip_id=f"{CLIP_GROUP}/rally_0042")
    del old[missing]
    rally.answers = [old, summary(clip_id=f"{CLIP_GROUP}/rally_0042")]
    assert run(rally) == 0
    assert [c.force for c in rally.calls] == [False, True]


def test_the_rerun_is_the_same_clip_config_and_fingerprint(rally):
    rally.answers = [stale(), summary(clip_id=f"{CLIP_GROUP}/rally_0042")]
    run(rally)
    first, second = rally.calls
    assert second.row == first.row
    assert second.config is first.config
    assert second.config_print == first.config_print


def test_the_rerun_s_parts_are_the_ones_used(rally, capsys):
    """The stale summary would give LEFT_PRECISION; the rerun's FR-10 part caps it."""
    rally.answers = [stale(), summary(clip_id=f"{CLIP_GROUP}/rally_0042", fr10_confidence=0.2, fr8_confidence=0.3)]
    assert run(rally) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["confidence"] == 0.2
    assert result["confidenceParts"]["fr10_confidence"] == 0.2
    assert result["confidenceParts"]["fr8_confidence"] == 0.3


def test_the_rerun_s_position_and_zone_are_the_ones_used(rally, capsys):
    rally.answers = [stale(), summary(clip_id=f"{CLIP_GROUP}/rally_0042", net_distance=1.2, lateral_position=8.0, set_contact=201)]
    run(rally)
    result = json.loads(capsys.readouterr().out)
    assert result["zone"] == RIGHT
    assert result["setContact"] == 201
    assert result["setterPosition"] == {"netDistance": 1.2, "lateralPosition": 8.0}


def test_a_rerun_still_missing_a_part_is_used_and_not_rerun_again(rally, capsys):
    rally.answers = [stale(), stale()]
    assert run(rally) == 0
    assert len(rally.calls) == 2
    assert json.loads(capsys.readouterr().out)["confidenceParts"]["fr10_confidence"] is None


def test_a_stopped_summary_without_parts_is_not_rerun(rally, capsys):
    """Its confidence is never computed, so the missing parts do not matter."""
    old = stale(setter_track=None)
    for key in CONFIDENCE_PARTS:
        old.pop(key, None)
    rally.answers = [old]
    assert run(rally) == 2
    assert [c.force for c in rally.calls] == [False]
    assert json.loads(capsys.readouterr().out)["reason"] == "no setter named (FR-10)"


def test_a_complete_summary_is_not_rerun(rally):
    assert run(rally) == 0
    assert [c.force for c in rally.calls] == [False]


def test_a_part_recorded_as_none_is_not_a_stale_summary(rally):
    """The key is there: the stage ran and recorded nothing, which a rerun would not change."""
    rally.summary = summary(clip_id=f"{CLIP_GROUP}/rally_0042", fr10_confidence=None)
    run(rally)
    assert len(rally.calls) == 1


def test_fr5_s_part_missing_does_not_trigger_a_rerun(rally):
    rally.summary = summary(clip_id=f"{CLIP_GROUP}/rally_0042")
    assert "fr5_confidence" not in rally.summary
    run(rally)
    assert len(rally.calls) == 1


# ----------------------------------------------------------------------------
# A stage that fails
# ----------------------------------------------------------------------------


def test_a_failing_stage_exits_one_naming_the_clip_and_the_error(rally, capsys):
    rally.answers = [RuntimeError("FR-5 broke")]
    assert run(rally) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == (
        f"error: the chain failed on {rally.clip.resolve()}: RuntimeError('FR-5 broke')"
    )


@pytest.mark.parametrize("error", [KeyError("set_contact"), ValueError("bad"), OSError("disk")], ids=repr)
def test_any_exception_from_the_chain_is_reported_as_a_chain_failure(rally, capsys, error):
    rally.answers = [error]
    assert run(rally) == 1
    assert capsys.readouterr().err.strip() == f"error: the chain failed on {rally.clip.resolve()}: {error!r}"


def test_a_failing_forced_rerun_is_reported_as_a_chain_failure(rally, capsys):
    rally.answers = [stale(), RuntimeError("rerun broke")]
    assert run(rally) == 1
    assert capsys.readouterr().err.strip() == (
        f"error: the chain failed on {rally.clip.resolve()}: RuntimeError('rerun broke')"
    )


def test_nothing_is_written_when_the_chain_fails(rally, tmp_path):
    rally.answers = [RuntimeError("FR-5 broke")]
    out = tmp_path / "never.json"
    assert run(rally, "--output", str(out)) == 1
    assert not out.exists()


def test_a_failure_while_predicting_is_not_called_a_chain_failure(rally, tmp_path, monkeypatch, capsys):
    """The table's error keeps its own message: only run_clip's failures are the chain's."""
    monkeypatch.setattr(analyse_rally, "REVIEWED", tmp_path / "nowhere.csv")
    assert run(rally) == 1
    assert "the chain failed" not in capsys.readouterr().err


# ----------------------------------------------------------------------------
# frame_count, against a stand-in cv2
# ----------------------------------------------------------------------------


@pytest.fixture(name="cv2")
def cv2_fixture(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """A stand-in ``cv2`` whose capture reports ``state.count`` and records release."""
    state = types.SimpleNamespace(opened=True, count=FRAMES + 0.0, released=[], opened_paths=[])

    class VideoCapture:
        def __init__(self, path: str) -> None:
            state.opened_paths.append(path)

        def isOpened(self) -> bool:
            return state.opened

        def get(self, prop: int) -> float:
            assert prop == module.CAP_PROP_FRAME_COUNT
            return state.count

        def release(self) -> None:
            state.released.append(True)

    module = types.SimpleNamespace(VideoCapture=VideoCapture, CAP_PROP_FRAME_COUNT=7)
    monkeypatch.setitem(sys.modules, "cv2", module)
    return state


def test_frame_count_reads_the_header_count_as_an_int(cv2, tmp_path):
    clip = tmp_path / "rally.mp4"
    cv2.count = 452.0
    count = analyse_rally.frame_count(clip)
    assert count == 452 and isinstance(count, int)
    assert cv2.opened_paths == [str(clip)]
    assert cv2.released == [True]


def test_frame_count_refuses_a_clip_it_cannot_open_and_still_releases(cv2, tmp_path):
    cv2.opened = False
    clip = tmp_path / "rally.mp4"
    with pytest.raises(OSError, match=f"cannot open {clip}"):
        analyse_rally.frame_count(clip)
    assert cv2.released == [True]


OPENCV_MESSAGE = (
    "OpenCV is needed to read the clip's frame count: install opencv-python, or give --last"
)


def test_without_opencv_frame_count_raises_an_os_error_naming_the_fix(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(OSError, match=f"^{re.escape(OPENCV_MESSAGE)}$"):
        analyse_rally.frame_count(tmp_path / "rally.mp4")


def test_without_opencv_and_without_last_main_exits_one_naming_the_fix(rally, monkeypatch, capsys):
    monkeypatch.setattr(analyse_rally, "frame_count", REAL_FRAME_COUNT)
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert run(rally) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == f"error: {OPENCV_MESSAGE}"
    assert rally.calls == []
