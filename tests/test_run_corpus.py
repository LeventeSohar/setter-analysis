"""
Tests for ``tools/run_corpus.py``, the tool that runs the pipeline over the corpus.

What can be checked with no video, no YOLO and no OpenCV (NFR-R8) is the tool's
own logic, not the stages it composes: the cached detector FR-2 is handed, the
detection wrapper FR-5 reads, the config fingerprint, which clips ``main``
chooses and what it writes, and when ``run_clip`` skips work it has already done.

Every path the tool writes to is moved under ``tmp_path``. ``scan`` (cv2 and
YOLO), ``stills`` (cv2), ``source_size`` (cv2) and FR-4's class, the first stage
after the cache, are replaced by stand-ins that either return a value or raise
``Reached``, which is how a test proves a step was or was not taken.
``run_clip`` is replaced in the ``main`` tests, so no stage runs there at all.

The frame-width limit is tested twice: its arithmetic (``analysis_size``,
``max_frame_width``) and the cache's use of it with no OpenCV; ``fit``,
``source_size``, ``scan`` and ``stills`` through the ``cv2`` fixture, against a
stand-in ``VideoCapture`` serving synthetic arrays, so no video is opened.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import re
import sys
import types
from pathlib import Path
from typing import Any, Optional

import pytest

from src.dataset.schema import Point, Rect
from src.detect.ball import (
    CONFIG_KEY_FEET_BAND,
    CONFIG_KEY_MAX_GAP,
    CONFIG_KEY_MAX_SPEED,
    CONFIG_KEY_MIN_CONFIDENCE,
    CONFIG_KEY_MIN_POINTS,
    CONFIG_KEY_MIN_TRAVEL,
    BallTracker,
)
from src.detect.detector import (
    CONFIG_KEY_CONFIDENCE as DETECTOR_KEY_CONFIDENCE,
    CONFIG_KEY_COURT_MARGIN,
    CONFIG_KEY_FAR_MARGIN,
    CONFIG_KEY_MIN_BOX_HEIGHT,
    CONFIG_KEY_OCCLUDER_FRACTION,
    CONFIG_KEY_OCCLUDER_TOLERANCE,
    PlayerDetector,
)
from tools import run_corpus
from src.config.loader import DEFAULT_CONFIG_PATH, UnknownConfigKeyError, load_config
from tools.run_corpus import CachedPeople, Observed, fingerprint, main

# Every column of corpus/clips.csv, so a test row reads as a real one does.
CLIP_COLUMNS = [
    "clip_id", "match_id", "rally", "file", "sha256", "first_frame", "last_frame",
    "usable", "near_team", "rotation", "setter_number", "set_time_s",
    "set_direction", "labelled_by", "labelled_on", "notes",
]
FLAG = "CHECK:"
FPS = 25.0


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


# Any values do: the tests only ever change one of them. The key names come
# from the tool, and test_the_scan_settings_name_every_key_the_yolo_pass_reads
# checks them against the stages that own the keys.
SCAN_VALUES = dict(zip(run_corpus.SCAN_KEYS, (0.05, 0.2, 0.5, 0.45)))

# The corpus's frame size: rally_0001 measured by `python -m src.clip
# --count-frames` (CONTEXT.md section 1), and both imported matches alike.
CORPUS_SIZE = (1280, 720)
# USA - Bulgaria's frame size, as config/default.yaml's comment on the width
# key gives it: the footage the limit was added for. Exactly 1.5 times the
# corpus's, so at the corpus's width it comes out at the corpus's size.
LARGER_SIZE = (1920, 1080)
# The limit the tests run under unless they change it: the corpus's width,
# which is what the shipped config says leaves the corpus untouched.
MAX_WIDTH = CORPUS_SIZE[0]


def scan_config(**changes: object) -> StubConfig:
    return StubConfig({**SCAN_VALUES, run_corpus.WIDTH_KEY: MAX_WIDTH, **changes})


# -- helpers -----------------------------------------------------------------


def clip_row(clip_id: str, **values: str) -> dict[str, str]:
    row = {column: "" for column in CLIP_COLUMNS}
    row.update(
        clip_id=clip_id,
        file=f"matches/m/clips/{clip_id.split('/')[-1]}.mp4",
        sha256=f"sha-of-{clip_id}",
        first_frame="15",
        last_frame="40",
        notes="imported",
    )
    row.update(values)
    return row


def write_corpus(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CLIP_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def config_text(width: object = MAX_WIDTH) -> str:
    """The YAML of ``main``'s config file: a ball key and the width limit, which
    ``main`` reads before choosing any clip."""
    sampling = "" if width is None else f"sampling:\n  max_frame_width_pixels: {width}\n"
    return "ball:\n  min_confidence: 0.05\n" + sampling


@pytest.fixture(name="paths")
def paths_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Point the tool's corpus, data and derived paths into ``tmp_path``."""
    data = tmp_path / "data"
    derived = data / "derived"
    derived.mkdir(parents=True)
    corpus = tmp_path / "clips.csv"
    monkeypatch.setattr(run_corpus, "CORPUS", corpus)
    monkeypatch.setattr(run_corpus, "DATA", data)
    monkeypatch.setattr(run_corpus, "DERIVED", derived)
    config = tmp_path / "config.yaml"
    config.write_text(config_text())
    return types.SimpleNamespace(corpus=corpus, data=data, derived=derived, config=config)


@pytest.fixture(name="runs")
def runs_fixture(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Replace ``run_clip``: record each call and answer from ``state.answers``."""
    state = types.SimpleNamespace(calls=[], answers={})

    def fake_run_clip(row: dict, config: Any, config_print: str, force: bool) -> dict:
        state.calls.append(
            types.SimpleNamespace(row=row, config=config, config_print=config_print, force=force)
        )
        answer = state.answers.get(row["clip_id"], {"status": "ok"})
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(run_corpus, "run_clip", fake_run_clip)
    return state


def run_main(paths: types.SimpleNamespace, *extra: str) -> int:
    return main(["--config", str(paths.config), *extra])


def run_ids(runs: types.SimpleNamespace) -> list[str]:
    return [call.row["clip_id"] for call in runs.calls]


def table_rows(paths: types.SimpleNamespace) -> list[dict[str, str]]:
    with (paths.derived / "corpus_run.csv").open() as handle:
        return list(csv.DictReader(handle))


def raw_cache(row: dict[str, str], **changes: Any) -> dict[str, Any]:
    """A cache as a scan under ``scan_config()`` leaves it.

    Its settings come from the tool's own ``scan_settings``: the tests using it
    are about the other fields. The settings themselves are tested by running a
    scan and then changing the config, which restates nothing of their format.
    """
    raw = {
        "settings": run_corpus.scan_settings(scan_config()),
        "version": run_corpus.CACHE_VERSION,
        "sha256": row["sha256"],
        "first": int(row["first_frame"]),
        "last": int(row["last_frame"]),
        "fps": FPS,
        "width": CORPUS_SIZE[0],
        "height": CORPUS_SIZE[1],
        "decoded_last": int(row["last_frame"]),
        "people": {},
        "balls": {},
    }
    raw.update(changes)
    return raw


@pytest.fixture(name="stages")
def stages_fixture(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Replace ``scan``, ``stills`` and ``source_size`` so neither cv2 nor YOLO is touched.

    ``scan`` raises ``Reached("scan")`` unless ``state.scan_result`` is set.
    The chain after the cache starts by building FR-4, so FR-4's class is
    replaced by one raising ``Reached("chain")``, and ``stills`` raises the
    same: either way a test sees the run got past the cache and no further.
    ``source_size`` answers ``state.source`` (the corpus's size unless a test
    changes it) and records the path it was asked about in ``state.sized``.
    """
    state = types.SimpleNamespace(scans=[], scan_result=None, source=CORPUS_SIZE, sized=[])

    def fake_scan(clip_path: Path, first: int, last: int, config: Any) -> dict:
        state.scans.append((clip_path, first, last, config))
        if state.scan_result is None:
            raise Reached("scan")
        return dict(state.scan_result)

    def fake_stills(clip_path: Path, frames: Any, max_width: int) -> list:
        raise Reached("chain")

    def fake_source_size(clip_path: Path) -> tuple[int, int]:
        state.sized.append(clip_path)
        return state.source

    class StoppingCourtDetector:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise Reached("chain")

    import src.court.detector

    monkeypatch.setattr(run_corpus, "scan", fake_scan)
    monkeypatch.setattr(run_corpus, "stills", fake_stills)
    monkeypatch.setattr(run_corpus, "source_size", fake_source_size)
    monkeypatch.setattr(src.court.detector, "CourtDetector", StoppingCourtDetector)
    return state


def write_summary(paths: types.SimpleNamespace, row: dict[str, str], **values: Any) -> Path:
    out = paths.derived / row["clip_id"]
    out.mkdir(parents=True, exist_ok=True)
    summary = {"clip_id": row["clip_id"], "sha256": row["sha256"], "config": "print", "status": "ok"}
    summary.update(values)
    path = out / "summary.json"
    path.write_text(json.dumps(summary))
    return path


# -- 1. CachedPeople ---------------------------------------------------------


def test_cached_people_answers_a_frame_with_its_boxes_and_confidences_without_the_colour() -> None:
    first = Rect(x=1.0, y=2.0, width=3.0, height=4.0)
    second = Rect(x=5.0, y=6.0, width=7.0, height=8.0)
    cached = CachedPeople({7: [(first, 0.9, (30.0, 10.0)), (second, 0.4, (-5.0, 37.0))]})
    assert cached.people(7) == [(first, 0.9), (second, 0.4)]


def test_cached_people_answers_a_frame_it_never_saw_with_nobody() -> None:
    cached = CachedPeople({7: [(Rect(x=1.0, y=2.0, width=3.0, height=4.0), 0.9, (0.0, 0.0))]})
    assert cached.people(8) == []


def test_cached_people_keeps_each_frame_to_its_own_people() -> None:
    one = Rect(x=1.0, y=2.0, width=3.0, height=4.0)
    two = Rect(x=9.0, y=9.0, width=9.0, height=9.0)
    cached = CachedPeople({1: [(one, 0.5, (0.0, 0.0))], 2: [(two, 0.6, (1.0, 1.0))]})
    assert cached.people(1) == [(one, 0.5)]
    assert cached.people(2) == [(two, 0.6)]


# -- 2. Observed -------------------------------------------------------------


def test_observed_carries_fr2_s_frame_box_and_position_with_the_cached_colour() -> None:
    box = Rect(x=10.0, y=20.0, width=30.0, height=90.0)
    position = Point(x=4.5, y=7.0)
    detection = types.SimpleNamespace(frame_index=12, box=box, court_position=position)
    observed = Observed(detection, [37.0, 11.0])
    assert observed.frame_index == 12
    assert observed.box == box
    assert observed.court_position == position
    assert observed.appearance == (37.0, 11.0)


def test_observed_holds_its_own_copy_of_the_colour() -> None:
    detection = types.SimpleNamespace(
        frame_index=0, box=Rect(x=0.0, y=0.0, width=1.0, height=1.0), court_position=None
    )
    colour = [37.0, 11.0]
    observed = Observed(detection, colour)
    colour[0] = -5.0
    assert observed.appearance == (37.0, 11.0)
    assert isinstance(observed.appearance, tuple)


# -- 3. fingerprint ----------------------------------------------------------


def test_the_fingerprint_is_the_same_for_the_same_bytes_wherever_they_are(tmp_path: Path) -> None:
    one = tmp_path / "one.yaml"
    two = tmp_path / "two.yaml"
    one.write_text("ball:\n  min_confidence: 0.05\n")
    two.write_text("ball:\n  min_confidence: 0.05\n")
    assert fingerprint(one) == fingerprint(two)


def test_a_changed_threshold_changes_the_fingerprint(tmp_path: Path) -> None:
    before = tmp_path / "before.yaml"
    after = tmp_path / "after.yaml"
    before.write_text("ball:\n  min_confidence: 0.05\n")
    after.write_text("ball:\n  min_confidence: 0.06\n")
    assert fingerprint(before) != fingerprint(after)


def test_the_fingerprint_is_a_short_form_of_the_file_s_sha256(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("ball:\n  min_confidence: 0.05\n")
    full = hashlib.sha256(path.read_bytes()).hexdigest()
    print_ = fingerprint(path)
    assert 0 < len(print_) < len(full)
    assert full.startswith(print_)


# -- 4. main: which clips run ------------------------------------------------


def test_main_runs_every_usable_unflagged_clip_in_corpus_order(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0002"), clip_row("m/rally_0001")])
    assert run_main(paths) == 0
    assert run_ids(runs) == ["m/rally_0002", "m/rally_0001"]


def test_main_skips_a_clip_marked_unusable_and_runs_any_other_mark(paths, runs) -> None:
    write_corpus(
        paths.corpus,
        [
            clip_row("m/rally_0001", usable="no"),
            clip_row("m/rally_0002", usable=""),
            clip_row("m/rally_0003", usable="yes"),
        ],
    )
    run_main(paths)
    assert run_ids(runs) == ["m/rally_0002", "m/rally_0003"]


@pytest.mark.parametrize("mark", ["No", " no ", "NO", "\tno\n"])
def test_unusable_is_read_whatever_its_case_and_surrounding_space(paths, runs, mark: str) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001", usable=mark), clip_row("m/rally_0002")])
    run_main(paths)
    assert run_ids(runs) == ["m/rally_0002"]


def test_a_mark_that_only_contains_no_is_not_unusable(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001", usable="not checked")])
    run_main(paths)
    assert run_ids(runs) == ["m/rally_0001"]


def test_main_skips_a_flagged_clip_unless_asked_to_include_it(paths, runs) -> None:
    write_corpus(
        paths.corpus,
        [
            clip_row("m/rally_0001", notes=f"{FLAG} 1 cut(s) where 2 are usual"),
            clip_row("m/rally_0002", notes=f"imported; mentions {FLAG} later"),
        ],
    )
    run_main(paths)
    assert run_ids(runs) == ["m/rally_0002"]


def test_main_includes_flagged_clips_when_asked(paths, runs) -> None:
    write_corpus(
        paths.corpus,
        [clip_row("m/rally_0001", notes=f"{FLAG} odd cuts"), clip_row("m/rally_0002")],
    )
    run_main(paths, "--include-flagged")
    assert run_ids(runs) == ["m/rally_0001", "m/rally_0002"]


def test_include_flagged_still_skips_an_unusable_clip(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001", usable="no", notes=f"{FLAG} x")])
    run_main(paths, "--include-flagged")
    assert run_ids(runs) == []


def test_main_runs_only_clips_whose_id_contains_the_clip_argument(paths, runs) -> None:
    write_corpus(
        paths.corpus,
        [clip_row("usa/rally_0001"), clip_row("jpn/rally_0001"), clip_row("usa/rally_0011")],
    )
    run_main(paths, "--clip", "usa/")
    assert run_ids(runs) == ["usa/rally_0001", "usa/rally_0011"]


def test_the_limit_counts_clips_after_the_others_are_skipped(paths, runs) -> None:
    write_corpus(
        paths.corpus,
        [
            clip_row("m/rally_0001", usable="no"),
            clip_row("m/rally_0002", notes=f"{FLAG} x"),
            clip_row("m/rally_0003"),
            clip_row("m/rally_0004"),
            clip_row("m/rally_0005"),
        ],
    )
    run_main(paths, "--limit", "2")
    assert run_ids(runs) == ["m/rally_0003", "m/rally_0004"]


def test_main_hands_every_clip_the_config_s_fingerprint_and_the_force_flag(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001"), clip_row("m/rally_0002")])
    run_main(paths, "--force")
    assert [call.config_print for call in runs.calls] == [fingerprint(paths.config)] * 2
    assert [call.force for call in runs.calls] == [True, True]
    assert runs.calls[0].config.get("ball.min_confidence") == 0.05


def test_main_does_not_force_by_default(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    run_main(paths)
    assert [call.force for call in runs.calls] == [False]


# -- 5. main: failures and the table -----------------------------------------


def test_one_clip_s_exception_is_recorded_and_the_run_goes_on(paths, runs, capsys) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001"), clip_row("m/rally_0002")])
    runs.answers["m/rally_0001"] = ValueError("the clip is broken")
    assert run_main(paths) == 0
    assert run_ids(runs) == ["m/rally_0001", "m/rally_0002"]
    trace = (paths.derived / "m/rally_0001" / "error.txt").read_text()
    assert "Traceback" in trace
    assert "ValueError: the clip is broken" in trace
    assert not (paths.derived / "m/rally_0002" / "error.txt").exists()
    statuses = [row["status"] for row in table_rows(paths)]
    assert statuses == ["error: ValueError: the clip is broken", "ok"]
    out = capsys.readouterr().out
    assert "[1/2] m/rally_0001: error: ValueError: the clip is broken" in out
    assert "[2/2] m/rally_0002: ok" in out


def test_the_table_holds_one_row_per_clip_run_beside_the_developer_s_labels(paths, runs) -> None:
    write_corpus(
        paths.corpus,
        [
            clip_row("m/rally_0001", set_time_s="6", rotation="2", near_team="USA"),
            clip_row("m/rally_0002", usable="no"),
        ],
    )
    contact = 150
    runs.answers["m/rally_0001"] = {
        "status": "ok", "fps": FPS, "fr67_confidence": 0.82, "tracks": 66,
        "libero_found": True, "serve_contact": 131, "setter_track": 11,
        "ball_coverage": 0.5, "set_contact": contact, "setter_touched": True,
    }
    run_main(paths)
    [row] = table_rows(paths)
    assert row["clip_id"] == "m/rally_0001"
    assert row["status"] == "ok"
    assert row["fr67_confidence"] == "0.82"
    assert row["tracks"] == "66"
    assert row["libero_found"] == "True"
    assert row["serve_contact"] == "131"
    assert row["setter_track"] == "11"
    assert row["ball_coverage"] == "0.5"
    assert row["set_contact"] == str(contact)
    assert float(row["set_contact_s"]) == round(contact / FPS, 2)
    assert row["setter_touched"] == "True"
    assert (row["label_set_time_s"], row["label_rotation"], row["label_near_team"]) == (
        "6", "2", "USA",
    )


def test_the_table_gives_no_set_time_when_there_is_no_set_contact(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {
        "status": "ok", "fps": FPS, "set_contact": None, "setter_touched": False,
    }
    run_main(paths)
    [row] = table_rows(paths)
    assert row["set_contact"] == ""
    assert row["set_contact_s"] == ""
    assert row["setter_touched"] == "False"


def test_a_set_contact_at_frame_zero_still_has_a_set_time(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "ok", "fps": FPS, "set_contact": 0}
    run_main(paths)
    [row] = table_rows(paths)
    assert float(row["set_contact_s"]) == 0.0


def test_the_progress_line_marks_a_cached_clip(paths, runs, capsys) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001"), clip_row("m/rally_0002")])
    runs.answers["m/rally_0001"] = {"status": "ok", "cached": True, "set_contact": 7, "fps": FPS}
    run_main(paths)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("[1/2] m/rally_0001: ok (cached); set 7")
    assert "(cached)" not in lines[1]
    assert lines[-1] == f"wrote {paths.derived / 'corpus_run.csv'}"


def test_an_empty_selection_still_writes_the_table_header(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001", usable="no")])
    assert run_main(paths) == 0
    assert runs.calls == []
    assert table_rows(paths) == []
    header = (paths.derived / "corpus_run.csv").read_text().splitlines()[0]
    assert header.startswith("clip_id,status,")


# -- 6. run_clip: skipping what is already done ------------------------------


def test_a_clip_whose_summary_matches_its_checksum_and_config_is_not_run_again(
    paths, stages
) -> None:
    row = clip_row("m/rally_0001")
    write_summary(paths, row, config="print", set_contact=194)
    summary = run_corpus.run_clip(row, config=scan_config(), config_print="print", force=False)
    assert summary["cached"] is True
    assert summary["set_contact"] == 194
    assert summary["clip_id"] == row["clip_id"]
    assert stages.scans == []


def test_the_skip_needs_no_opencv(paths, stages, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cv2", None)
    row = clip_row("m/rally_0001")
    write_summary(paths, row)
    assert run_corpus.run_clip(row, scan_config(), "print", False)["cached"] is True


def test_a_changed_checksum_reruns_the_clip(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    write_summary(paths, row, sha256="the clip before it was recut")
    with pytest.raises(Reached, match="scan"):
        run_corpus.run_clip(row, scan_config(), "print", False)


def test_a_changed_config_reruns_the_clip(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    write_summary(paths, row, config="print")
    with pytest.raises(Reached, match="scan"):
        run_corpus.run_clip(row, scan_config(), "another print", False)


def test_force_reruns_a_clip_whose_summary_matches(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    write_summary(paths, row)
    with pytest.raises(Reached, match="scan"):
        run_corpus.run_clip(row, scan_config(), "print", True)


def test_a_clip_with_no_summary_is_run(paths, stages) -> None:
    with pytest.raises(Reached, match="scan"):
        run_corpus.run_clip(clip_row("m/rally_0001"), scan_config(), "print", False)


# -- 7. run_clip: the YOLO cache ----------------------------------------------


def write_raw(paths: types.SimpleNamespace, row: dict[str, str], raw: dict[str, Any]) -> Path:
    out = paths.derived / row["clip_id"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "raw.json"
    path.write_text(json.dumps(raw))
    return path


def test_a_matching_cache_skips_the_yolo_pass(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    with pytest.raises(Reached, match="chain"):
        run_corpus.run_clip(row, scan_config(), "print", False)
    assert stages.scans == []


def test_force_reruns_the_chain_but_not_a_matching_yolo_pass(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    write_summary(paths, row)
    write_raw(paths, row, raw_cache(row))
    with pytest.raises(Reached, match="chain"):
        run_corpus.run_clip(row, scan_config(), "print", True)
    assert stages.scans == []


@pytest.mark.parametrize(
    "field, stale",
    [
        ("sha256", "the clip before it was recut"),
        ("version", run_corpus.CACHE_VERSION + 1),
        ("first", 0),
        ("last", 999),
    ],
)
def test_a_cache_from_another_clip_version_or_rally_range_is_rescanned(
    paths, stages, field: str, stale: Any
) -> None:
    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row, **{field: stale}))
    with pytest.raises(Reached, match="scan"):
        run_corpus.run_clip(row, scan_config(), "print", False)


def test_the_scan_reads_the_clip_s_file_over_its_rally_frames(paths, stages) -> None:
    row = clip_row("m/rally_0001", first_frame="16", last_frame="974")
    config = scan_config()
    with pytest.raises(Reached, match="scan"):
        run_corpus.run_clip(row, config, "print", False)
    assert stages.scans == [(paths.data / row["file"], 16, 974, config)]


def test_a_new_scan_is_cached_under_the_clip_s_checksum(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    fresh = raw_cache(row)
    del fresh["sha256"], fresh["settings"]
    stages.scan_result = fresh
    with pytest.raises(Reached, match="chain"):
        run_corpus.run_clip(row, scan_config(), "print", False)
    written = json.loads((paths.derived / row["clip_id"] / "raw.json").read_text())
    assert written == {
        **fresh, "sha256": row["sha256"], "settings": run_corpus.scan_settings(scan_config()),
    }


def test_the_rescanned_cache_is_reused_on_the_next_run(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    fresh = raw_cache(row)
    del fresh["sha256"], fresh["settings"]
    stages.scan_result = fresh
    for _ in range(2):
        with pytest.raises(Reached, match="chain"):
            run_corpus.run_clip(row, scan_config(), "print", False)
    assert len(stages.scans) == 1


def test_a_clip_that_stops_before_its_summary_leaves_none_to_skip_on(paths, stages) -> None:
    # Nothing is written as summary.json until a clip finishes, so an
    # interrupted clip is run again rather than skipped as done.
    row = clip_row("m/rally_0001")
    with pytest.raises(Reached):
        run_corpus.run_clip(row, scan_config(), "print", False)
    assert not (paths.derived / row["clip_id"] / "summary.json").exists()


# -- 7b. run_clip: the YOLO cache and the settings it was made under --------
#
# Each test scans once under one config, then runs again under another and
# counts the scans. Nothing about how the settings are stored is restated.


@pytest.fixture(name="torso_keys")
def torso_keys_fixture() -> types.SimpleNamespace:
    """FR-5's torso-crop keys, from the cv2 seam that owns them.

    Imported here, not at the top of the file; the module imports cv2 only to
    measure, so this needs no OpenCV.
    """
    import importlib

    return importlib.import_module("src.track.appearance")


@pytest.fixture(name="yolo_module")
def yolo_module_fixture() -> Any:
    """The YOLO seam, for its weights name; it imports ultralytics only to load."""
    import importlib

    return importlib.import_module("src.detect.yolo")


def scans_after_a_change(
    paths, stages, before: StubConfig, after: StubConfig, between: Any = None
) -> int:
    row = clip_row("m/rally_0001")
    fresh = raw_cache(row)
    del fresh["sha256"], fresh["settings"]
    stages.scan_result = fresh
    with pytest.raises(Reached, match="chain"):
        run_corpus.run_clip(row, before, "print", False)
    if between is not None:
        between()
    with pytest.raises(Reached, match="chain"):
        run_corpus.run_clip(row, after, "print", False)
    return len(stages.scans)


def test_a_cache_made_at_another_ball_confidence_is_rescanned(paths, stages) -> None:
    changed = scan_config(**{CONFIG_KEY_MIN_CONFIDENCE: SCAN_VALUES[CONFIG_KEY_MIN_CONFIDENCE] * 2})
    assert scans_after_a_change(paths, stages, scan_config(), changed) == 2


@pytest.mark.parametrize("name", ["CONFIG_KEY_TORSO_TOP", "CONFIG_KEY_TORSO_BOTTOM", "CONFIG_KEY_TORSO_WIDTH"])
def test_a_cache_made_with_another_torso_crop_is_rescanned(
    paths, stages, torso_keys, name: str
) -> None:
    key = getattr(torso_keys, name)
    changed = scan_config(**{key: SCAN_VALUES[key] + 0.01})
    assert scans_after_a_change(paths, stages, scan_config(), changed) == 2


def test_a_cache_made_with_other_weights_is_rescanned(
    paths, stages, yolo_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = "another-" + yolo_module.DEFAULT_WEIGHTS
    swap = lambda: monkeypatch.setattr(yolo_module, "DEFAULT_WEIGHTS", other)  # noqa: E731
    assert scans_after_a_change(paths, stages, scan_config(), scan_config(), swap) == 2


def test_a_cache_made_under_the_same_settings_is_not_rescanned(paths, stages) -> None:
    assert scans_after_a_change(paths, stages, scan_config(), scan_config()) == 1


def test_a_threshold_the_yolo_pass_does_not_read_does_not_rescan(paths, stages) -> None:
    # The path, not the scan, uses the ball's speed limit: changing it reruns
    # the chain on the cached detections.
    before = scan_config(**{CONFIG_KEY_MAX_SPEED: 1800.0})
    after = scan_config(**{CONFIG_KEY_MAX_SPEED: 900.0})
    assert scans_after_a_change(paths, stages, before, after) == 1


def test_a_new_scan_stores_the_settings_it_was_made_under(
    paths, stages, yolo_module
) -> None:
    row = clip_row("m/rally_0001")
    fresh = raw_cache(row)
    del fresh["sha256"], fresh["settings"]
    stages.scan_result = fresh
    with pytest.raises(Reached, match="chain"):
        run_corpus.run_clip(row, scan_config(), "print", False)
    written = json.loads((paths.derived / row["clip_id"] / "raw.json").read_text())
    settings = written["settings"]
    assert settings["weights"] == yolo_module.DEFAULT_WEIGHTS
    for key, value in SCAN_VALUES.items():
        assert settings[key] == value


def test_the_scan_settings_name_every_key_the_yolo_pass_reads(torso_keys) -> None:
    # Ask FR-5's torso measure which keys it reads, rather than listing them.
    read: list[str] = []
    values = {
        torso_keys.CONFIG_KEY_TORSO_TOP: 0.2,
        torso_keys.CONFIG_KEY_TORSO_BOTTOM: 0.5,
        torso_keys.CONFIG_KEY_TORSO_WIDTH: 0.5,
    }

    class Recording:
        def get(self, key: str) -> object:
            read.append(key)
            return values[key]

    torso_keys.TorsoColour(Recording())
    assert set(read) <= set(run_corpus.SCAN_KEYS)
    assert CONFIG_KEY_MIN_CONFIDENCE in run_corpus.SCAN_KEYS


def test_scan_settings_fail_on_an_unset_key_rather_than_reading_a_default() -> None:
    incomplete = StubConfig({k: v for k, v in SCAN_VALUES.items() if k != CONFIG_KEY_MIN_CONFIDENCE})
    with pytest.raises(KeyError, match=re.escape(f"{CONFIG_KEY_MIN_CONFIDENCE} is not set")):
        run_corpus.scan_settings(incomplete)


# -- 7c. the frame-width limit ------------------------------------------------
#
# A frame wider than WIDTH_KEY is analysed shrunk to it, its aspect kept; the
# cache records the size it was scanned at and is reused only at the size the
# config now gives for the clip's source.


def test_the_width_limit_is_read_from_the_config_as_it_is_set() -> None:
    assert run_corpus.max_frame_width(scan_config(**{run_corpus.WIDTH_KEY: 640})) == 640


@pytest.mark.parametrize(
    "value",
    [0, -1, 1280.0, 1280.5, True, "1280", None],
    ids=["zero", "negative", "float", "fraction", "boolean", "string", "null"],
)
def test_a_width_limit_that_is_not_a_whole_number_above_zero_is_refused_naming_the_key(
    value: object,
) -> None:
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"{run_corpus.WIDTH_KEY} must be a whole number of pixels above zero, got {value!r}"
        ),
    ):
        run_corpus.max_frame_width(scan_config(**{run_corpus.WIDTH_KEY: value}))


def test_an_unset_width_limit_fails_rather_than_reading_a_default() -> None:
    with pytest.raises(KeyError, match=re.escape(f"{run_corpus.WIDTH_KEY} is not set")):
        run_corpus.max_frame_width(StubConfig(SCAN_VALUES))


def test_the_shipped_width_limit_leaves_the_corpus_s_frames_at_their_size() -> None:
    # config/default.yaml: "1280 leaves the existing corpus untouched".
    shipped = run_corpus.max_frame_width(load_config(DEFAULT_CONFIG_PATH))
    assert run_corpus.analysis_size(*CORPUS_SIZE, shipped) == CORPUS_SIZE


def test_the_shipped_width_limit_brings_the_larger_footage_to_the_corpus_s_size() -> None:
    # The pixel thresholds were measured at the corpus's size, which is the point.
    shipped = run_corpus.max_frame_width(load_config(DEFAULT_CONFIG_PATH))
    assert run_corpus.analysis_size(*LARGER_SIZE, shipped) == CORPUS_SIZE


@pytest.mark.parametrize(
    "width, height, limit",
    [(1280, 720, 1280), (640, 480, 1280), (1000, 2000, 1280)],
    ids=["exactly-the-limit", "narrower", "narrower-but-taller"],
)
def test_a_frame_no_wider_than_the_limit_is_analysed_at_its_own_size(
    width: int, height: int, limit: int
) -> None:
    assert run_corpus.analysis_size(width, height, limit) == (width, height)


def test_a_wider_frame_is_analysed_at_the_limit_with_its_aspect_kept() -> None:
    width, height = run_corpus.analysis_size(*LARGER_SIZE, CORPUS_SIZE[0])
    assert width == CORPUS_SIZE[0]
    assert width / height == pytest.approx(LARGER_SIZE[0] / LARGER_SIZE[1])


def test_a_frame_one_pixel_wider_than_the_limit_is_shrunk() -> None:
    assert run_corpus.analysis_size(MAX_WIDTH + 1, 720, MAX_WIDTH)[0] == MAX_WIDTH


@pytest.mark.parametrize(
    "width, height, limit, expected_height",
    [(4, 5, 3, 4), (4, 3, 3, 2)],
    ids=["3.75-rounds-up", "2.25-rounds-down"],
)
def test_the_shrunk_height_is_rounded_to_the_nearest_pixel_not_cut(
    width: int, height: int, limit: int, expected_height: int
) -> None:
    # 5 * 3 / 4 is 3.75 and 3 * 3 / 4 is 2.25: truncating would give 3 and 2.
    assert run_corpus.analysis_size(width, height, limit) == (limit, expected_height)


@pytest.mark.parametrize(
    "width, height, limit",
    [(3000, 1, 1000), (LARGER_SIZE[0] * 10, 1, CORPUS_SIZE[0]), (LARGER_SIZE[0], LARGER_SIZE[1], 1)],
    ids=["strip-a-third", "strip-at-the-corpus-width", "one-pixel-limit"],
)
def test_an_absurdly_narrow_limit_keeps_a_one_pixel_height(
    width: int, height: int, limit: int
) -> None:
    # The first two scale to under half a pixel and would round to nothing;
    # the third scales to 0.5625 and lands on one anyway. A zero-height frame
    # is no frame, so the floor holds for all three.
    assert run_corpus.analysis_size(width, height, limit) == (limit, 1)


def test_no_limit_shrinks_a_frame_to_no_height() -> None:
    # A frame forty times wider than tall: every limit below 20 pixels scales
    # its height under half a pixel.
    width, height = 40 * 41, 41
    heights = {limit: run_corpus.analysis_size(width, height, limit)[1] for limit in range(1, 41)}
    assert min(heights.values()) == 1, heights


# run_clip and the cache, with no OpenCV: the stages fixture answers the
# source's size.


def run_against_cache(
    paths, stages, *, source: tuple[int, int], cached: Optional[tuple[int, int]], limit: int
) -> int:
    """Run one clip whose cache was scanned at ``cached`` (None: no size recorded)."""
    row = clip_row("m/rally_0001")
    raw = raw_cache(row)
    if cached is None:
        del raw["width"], raw["height"]
    else:
        raw.update(width=cached[0], height=cached[1])
    write_raw(paths, row, raw)
    stages.source = source
    with pytest.raises(Reached):
        run_corpus.run_clip(row, scan_config(**{run_corpus.WIDTH_KEY: limit}), "print", False)
    return len(stages.scans)


def test_a_larger_clip_s_cache_scanned_shrunk_to_the_limit_is_reused(paths, stages) -> None:
    assert run_against_cache(
        paths, stages, source=LARGER_SIZE, cached=CORPUS_SIZE, limit=CORPUS_SIZE[0]
    ) == 0


def test_a_cache_scanned_at_full_size_is_rescanned_once_the_limit_shrinks_the_clip(
    paths, stages
) -> None:
    assert run_against_cache(
        paths, stages, source=LARGER_SIZE, cached=LARGER_SIZE, limit=CORPUS_SIZE[0]
    ) == 1


def test_a_shrunk_cache_is_rescanned_when_the_limit_rises_to_the_clip_s_width(
    paths, stages
) -> None:
    assert run_against_cache(
        paths, stages, source=LARGER_SIZE, cached=CORPUS_SIZE, limit=LARGER_SIZE[0]
    ) == 1


@pytest.mark.parametrize("limit", [CORPUS_SIZE[0], LARGER_SIZE[0], 10 * CORPUS_SIZE[0]])
def test_a_clip_already_within_the_limit_keeps_its_cache_whatever_the_limit(
    paths, stages, limit: int
) -> None:
    # The module docstring: a clip already that size keeps its cache when the
    # key is added or changed.
    assert run_against_cache(paths, stages, source=CORPUS_SIZE, cached=CORPUS_SIZE, limit=limit) == 0


def test_a_cache_of_the_right_width_but_another_height_is_rescanned(paths, stages) -> None:
    # A 4:3 clip at the corpus's width: same width as the cache, other height.
    four_by_three = (CORPUS_SIZE[0], CORPUS_SIZE[0] * 3 // 4)
    assert run_against_cache(
        paths, stages, source=four_by_three, cached=CORPUS_SIZE, limit=CORPUS_SIZE[0]
    ) == 1


def test_a_cache_that_records_no_size_is_rescanned(paths, stages) -> None:
    assert run_against_cache(paths, stages, source=CORPUS_SIZE, cached=None, limit=MAX_WIDTH) == 1


def test_the_cache_is_checked_against_the_size_of_the_clip_s_own_file(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    with pytest.raises(Reached, match="chain"):
        run_corpus.run_clip(row, scan_config(), "print", False)
    assert stages.sized == [paths.data / row["file"]]


def test_a_bad_width_limit_stops_the_clip_before_the_yolo_pass(paths, stages) -> None:
    row = clip_row("m/rally_0001")
    with pytest.raises(ValueError, match=re.escape(run_corpus.WIDTH_KEY)):
        run_corpus.run_clip(row, scan_config(**{run_corpus.WIDTH_KEY: 0}), "print", False)
    assert stages.scans == []


def test_the_calibration_stills_are_decoded_at_the_config_s_width_limit(paths, chain) -> None:
    from src.dataset.schema import CourtSide

    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    chain.serve = serve_result(CourtSide.FAR, True, "serve")
    limit = MAX_WIDTH + 64  # any other limit the corpus's clip still fits within
    with pytest.raises(Reached, match="setter"):
        run_corpus.run_clip(row, scan_config(**{run_corpus.WIDTH_KEY: limit}), "print", False)
    assert [(path, width) for path, _, width in chain.stills] == [(paths.data / row["file"], limit)]


def test_fr4_is_told_the_size_the_cache_was_scanned_at(paths, chain) -> None:
    from src.dataset.schema import CourtSide

    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    chain.serve = serve_result(CourtSide.FAR, True, "serve")
    with pytest.raises(Reached, match="setter"):
        run_corpus.run_clip(row, scan_config(), "print", False)
    assert [(size.width, size.height) for size in chain.court_sizes] == [CORPUS_SIZE]


# fit, source_size, scan and stills need OpenCV: requested through a fixture,
# never at module level, so the tests above run without it.


@pytest.fixture(name="cv2")
def cv2_fixture() -> Any:
    """OpenCV, or a skip of only the test that asked for it."""
    return pytest.importorskip("cv2", reason="OpenCV is not installed")


@pytest.fixture(name="numpy")
def numpy_fixture(cv2: Any) -> Any:
    """numpy, which OpenCV's images are; installed with it."""
    import numpy

    return numpy


def frame(numpy: Any, size: tuple[int, int], value: int = 0) -> Any:
    width, height = size
    return numpy.full((height, width, 3), value, numpy.uint8)


def test_fit_returns_a_frame_within_the_limit_untouched(numpy) -> None:
    image = frame(numpy, CORPUS_SIZE)
    assert run_corpus.fit(image, CORPUS_SIZE[0]) is image


def test_fit_does_not_shrink_a_narrower_frame_that_is_taller(numpy) -> None:
    image = frame(numpy, (CORPUS_SIZE[1], CORPUS_SIZE[0]))
    assert run_corpus.fit(image, CORPUS_SIZE[0]) is image


def test_fit_brings_a_wider_frame_to_its_analysis_size(numpy) -> None:
    fitted = run_corpus.fit(frame(numpy, LARGER_SIZE), CORPUS_SIZE[0])
    height, width = fitted.shape[:2]
    assert (width, height) == CORPUS_SIZE
    assert fitted.shape[2] == 3 and fitted.dtype == numpy.uint8


def test_fit_shrinks_by_averaging_the_pixels_it_merges(numpy) -> None:
    # Every third column white, shrunk to a third: area averaging gives each
    # output pixel a third of white; sampling (nearest, bilinear at exactly 3x)
    # gives black or white.
    width, height = 30, 6
    image = numpy.zeros((height, width, 3), numpy.uint8)
    image[:, ::3] = 255
    fitted = run_corpus.fit(image, width // 3)
    assert fitted.shape[:2] == (height // 3, width // 3)
    assert numpy.all(numpy.abs(fitted.astype(int) - 255 / 3) <= 1)


class FakeCapture:
    """A stand-in for ``cv2.VideoCapture``: a header and frames, no file.

    ``read`` serves ``frames`` from the position last ``set``; ``log`` records
    the path it was opened on, every seek and the release.
    """

    def __init__(
        self, cv2: Any, header: tuple[int, int], frames: list, fps: float, log: list,
        opened: bool = True,
    ) -> None:
        self._cv2 = cv2
        self._opened = opened
        self._header = header
        self._frames = frames
        self._fps = fps
        self._position = 0
        self.log = log

    def isOpened(self) -> bool:  # noqa: N802 - cv2's name
        return self._opened

    def get(self, prop: int) -> float:
        values = {
            self._cv2.CAP_PROP_FRAME_WIDTH: float(self._header[0]),
            self._cv2.CAP_PROP_FRAME_HEIGHT: float(self._header[1]),
            self._cv2.CAP_PROP_FPS: self._fps,
        }
        return values[prop]

    def set(self, prop: int, value: float) -> bool:
        assert prop == self._cv2.CAP_PROP_POS_FRAMES
        self._position = int(value)
        self.log.append(("seek", int(value)))
        return True

    def read(self) -> tuple[bool, Any]:
        if self._position >= len(self._frames):
            return False, None
        image = self._frames[self._position]
        self._position += 1
        return True, image

    def release(self) -> None:
        self.log.append(("release",))


@pytest.fixture(name="capture")
def capture_fixture(cv2, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Replace ``cv2.VideoCapture``; set ``state.header`` and ``state.frames`` first.

    ``state.opened`` False makes every capture one that could not be opened.
    """
    state = types.SimpleNamespace(header=CORPUS_SIZE, frames=[], fps=FPS, log=[], opened=True)

    def open_capture(path: str) -> FakeCapture:
        state.log.append(("open", path))
        return FakeCapture(cv2, state.header, state.frames, state.fps, state.log, state.opened)

    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    return state


def test_source_size_is_the_decoded_frame_s_size_not_the_header_s(
    capture, numpy, tmp_path: Path
) -> None:
    # The header is a claim (CONTEXT.md section 6, on frame counts); the
    # frames are what get resized. A header saying 1920x1080 over frames that
    # decode at 1280x720 is 1280x720.
    capture.header = LARGER_SIZE
    capture.frames = [frame(numpy, CORPUS_SIZE)]
    size = run_corpus.source_size(tmp_path / "clip.mp4")
    assert size == CORPUS_SIZE
    assert all(type(side) is int for side in size)


def test_source_size_is_the_first_frame_s_size(capture, numpy, tmp_path: Path) -> None:
    capture.header = LARGER_SIZE
    capture.frames = [frame(numpy, CORPUS_SIZE), frame(numpy, LARGER_SIZE)]
    assert run_corpus.source_size(tmp_path / "clip.mp4") == CORPUS_SIZE


def test_source_size_is_the_frame_s_size_unshrunk(capture, numpy, tmp_path: Path) -> None:
    # The limit is applied by the caller (analysis_size), not here.
    capture.frames = [frame(numpy, LARGER_SIZE)]
    assert run_corpus.source_size(tmp_path / "clip.mp4") == LARGER_SIZE


def test_source_size_opens_the_clip_it_is_given_and_releases_it(
    capture, numpy, tmp_path: Path
) -> None:
    path = tmp_path / "clip.mp4"
    capture.frames = [frame(numpy, CORPUS_SIZE)]
    run_corpus.source_size(path)
    assert capture.log == [("open", str(path)), ("release",)]


def test_source_size_refuses_a_clip_it_cannot_open_naming_it(capture, tmp_path: Path) -> None:
    capture.opened = False
    path = tmp_path / "missing.mp4"
    with pytest.raises(FileNotFoundError, match=re.escape(f"cannot open {path}")):
        run_corpus.source_size(path)


def test_source_size_refuses_a_clip_with_no_decodable_frame_naming_it(
    capture, tmp_path: Path
) -> None:
    # Opened, but read() fails at once: the header still claims a size, and
    # reading it as the clip's would hide a clip that cannot be scanned.
    capture.header = LARGER_SIZE
    capture.frames = []
    path = tmp_path / "empty.mp4"
    with pytest.raises(FileNotFoundError, match=re.escape(f"cannot decode a frame of {path}")):
        run_corpus.source_size(path)


@pytest.mark.parametrize(
    "opened, said, not_said",
    [(False, "cannot open", "cannot decode"), (True, "cannot decode", "cannot open")],
    ids=["unopenable", "undecodable"],
)
def test_source_size_s_message_says_which_of_the_two_failures_it_was(
    capture, tmp_path: Path, opened: bool, said: str, not_said: str
) -> None:
    capture.opened = opened
    with pytest.raises(FileNotFoundError) as raised:
        run_corpus.source_size(tmp_path / "clip.mp4")
    assert said in str(raised.value)
    assert not_said not in str(raised.value)


@pytest.mark.parametrize("opened", [False, True], ids=["unopenable", "undecodable"])
def test_source_size_releases_the_capture_when_it_raises(
    capture, tmp_path: Path, opened: bool
) -> None:
    capture.opened = opened
    path = tmp_path / "clip.mp4"
    with pytest.raises(FileNotFoundError, match=re.escape(str(path))):
        run_corpus.source_size(path)
    assert capture.log == [("open", str(path)), ("release",)]


def test_an_undecodable_clip_leaves_its_matching_cache_as_it_was(
    paths, capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The header still answers 1280x720, which the cache records, so a size
    # read from the header would pass the check and skip YOLO; the frames say
    # the clip cannot be scanned, and run_clip stops before touching the cache.
    capture.frames = []
    scans: list = []
    monkeypatch.setattr(
        run_corpus, "scan", lambda *a, **k: scans.append(a) or (_ for _ in ()).throw(Reached("scan"))
    )
    row = clip_row("m/rally_0001")
    cache = write_raw(paths, row, raw_cache(row))
    before = cache.read_bytes()
    with pytest.raises(
        FileNotFoundError, match=re.escape(f"cannot decode a frame of {paths.data / row['file']}")
    ):
        run_corpus.run_clip(row, scan_config(), "print", False)
    assert scans == []
    assert cache.read_bytes() == before


def test_an_unopenable_clip_leaves_its_matching_cache_as_it_was(
    paths, capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Read as 0 x 0, the clip would fail the cache check and an empty scan
    # would replace a good cache. The real source_size runs here; only the
    # capture behind it is a stand-in.
    capture.opened = False
    scans: list = []
    monkeypatch.setattr(
        run_corpus, "scan", lambda *a, **k: scans.append(a) or (_ for _ in ()).throw(Reached("scan"))
    )
    row = clip_row("m/rally_0001")
    cache = write_raw(paths, row, raw_cache(row))
    before = cache.read_bytes()
    with pytest.raises(FileNotFoundError, match=re.escape(f"cannot open {paths.data / row['file']}")):
        run_corpus.run_clip(row, scan_config(), "print", False)
    assert scans == []
    assert cache.read_bytes() == before


def test_stills_come_back_at_their_analysis_size(capture, numpy, tmp_path: Path) -> None:
    capture.header = LARGER_SIZE
    capture.frames = [frame(numpy, LARGER_SIZE, value) for value in range(4)]
    images = run_corpus.stills(tmp_path / "clip.mp4", [0, 2], CORPUS_SIZE[0])
    assert [image.shape[1::-1] for image in images] == [CORPUS_SIZE, CORPUS_SIZE]
    assert [int(image[0, 0, 0]) for image in images] == [0, 2]


def test_stills_within_the_limit_are_the_decoded_frames_themselves(
    capture, numpy, tmp_path: Path
) -> None:
    capture.frames = [frame(numpy, CORPUS_SIZE, value) for value in range(3)]
    images = run_corpus.stills(tmp_path / "clip.mp4", [1, 2], CORPUS_SIZE[0])
    assert images[0] is capture.frames[1] and images[1] is capture.frames[2]


@pytest.fixture(name="scanner")
def scanner_fixture(capture, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Stand-ins for YOLO, FR-3's tracker and FR-5's torso colour, recording what they saw.

    YOLO finds one person filling the frame's top-left quarter in every image,
    and no ball. ``state.yolo_shapes`` and ``state.torso_shapes`` hold the shape
    of each image the two were handed.
    """
    import src.detect.ball
    import src.detect.yolo
    import src.track.appearance

    state = types.SimpleNamespace(yolo_shapes=[], torso_shapes=[], capture=capture)

    class Yolo:
        def __init__(self, *a: Any, **k: Any) -> None:
            pass

        def people_and_balls(self, image: Any) -> tuple[list, list]:
            state.yolo_shapes.append(image.shape)
            height, width = image.shape[:2]
            return [(Rect(x=0.0, y=0.0, width=width / 2, height=height / 2), 0.9)], []

    class Torso:
        def __init__(self, *a: Any, **k: Any) -> None:
            pass

        def measure(self, image: Any, box: Rect) -> tuple[float, float]:
            state.torso_shapes.append(image.shape)
            return 1.0, 2.0

    class Ball:
        def __init__(self, *a: Any, **k: Any) -> None:
            self.min_confidence = SCAN_VALUES[CONFIG_KEY_MIN_CONFIDENCE]

    monkeypatch.setattr(src.detect.yolo, "YoloDetector", Yolo)
    monkeypatch.setattr(src.track.appearance, "TorsoColour", Torso)
    monkeypatch.setattr(src.detect.ball, "BallTracker", Ball)
    return state


def test_a_scan_of_a_wider_clip_records_its_analysis_size_and_boxes_in_it(
    scanner, numpy, tmp_path: Path
) -> None:
    scanner.capture.header = LARGER_SIZE
    scanner.capture.frames = [frame(numpy, LARGER_SIZE) for _ in range(3)]
    raw = run_corpus.scan(tmp_path / "clip.mp4", 0, 2, scan_config(**{run_corpus.WIDTH_KEY: CORPUS_SIZE[0]}))
    assert (raw["width"], raw["height"]) == CORPUS_SIZE
    for boxes in raw["people"].values():
        assert boxes[0][2:4] == [CORPUS_SIZE[0] / 2, CORPUS_SIZE[1] / 2]


def test_yolo_and_the_torso_colour_see_only_shrunk_frames(scanner, numpy, tmp_path: Path) -> None:
    scanner.capture.header = LARGER_SIZE
    scanner.capture.frames = [frame(numpy, LARGER_SIZE) for _ in range(3)]
    run_corpus.scan(tmp_path / "clip.mp4", 0, 2, scan_config(**{run_corpus.WIDTH_KEY: CORPUS_SIZE[0]}))
    expected = (CORPUS_SIZE[1], CORPUS_SIZE[0], 3)
    assert scanner.yolo_shapes == [expected] * 3
    assert scanner.torso_shapes == [expected] * 3


def test_a_scan_within_the_limit_records_the_clip_s_own_size(scanner, numpy, tmp_path: Path) -> None:
    scanner.capture.frames = [frame(numpy, CORPUS_SIZE) for _ in range(2)]
    raw = run_corpus.scan(tmp_path / "clip.mp4", 0, 1, scan_config(**{run_corpus.WIDTH_KEY: LARGER_SIZE[0]}))
    assert (raw["width"], raw["height"]) == CORPUS_SIZE
    assert scanner.yolo_shapes == [(CORPUS_SIZE[1], CORPUS_SIZE[0], 3)] * 2


def test_a_scan_s_size_is_what_run_clip_will_later_expect_of_its_cache(
    scanner, numpy, tmp_path: Path
) -> None:
    # The two halves of the cache rule must agree, or every run rescans.
    scanner.capture.header = LARGER_SIZE
    scanner.capture.frames = [frame(numpy, LARGER_SIZE)]
    path = tmp_path / "clip.mp4"
    raw = run_corpus.scan(path, 0, 0, scan_config())
    expected = run_corpus.analysis_size(*run_corpus.source_size(path), MAX_WIDTH)
    assert (raw["width"], raw["height"]) == expected


def test_a_scan_records_the_decoded_frame_s_size_when_the_header_claims_another(
    scanner, numpy, tmp_path: Path
) -> None:
    # Limit at the header's width, so the header alone would give 1920x1080.
    scanner.capture.header = LARGER_SIZE
    scanner.capture.frames = [frame(numpy, CORPUS_SIZE) for _ in range(2)]
    raw = run_corpus.scan(tmp_path / "clip.mp4", 0, 1, scan_config(**{run_corpus.WIDTH_KEY: LARGER_SIZE[0]}))
    assert (raw["width"], raw["height"]) == CORPUS_SIZE


def test_a_scan_records_the_fitted_size_of_frames_whose_aspect_the_header_misstates(
    scanner, numpy, tmp_path: Path
) -> None:
    # The header's 16:9 at the corpus's width is 1280x720; the frames are 4:3
    # and fit to 1280x960. The boxes are in the fitted frames, so that is the size.
    four_by_three = (LARGER_SIZE[0], LARGER_SIZE[0] * 3 // 4)
    scanner.capture.header = LARGER_SIZE
    scanner.capture.frames = [frame(numpy, four_by_three)]
    raw = run_corpus.scan(tmp_path / "clip.mp4", 0, 0, scan_config(**{run_corpus.WIDTH_KEY: CORPUS_SIZE[0]}))
    assert (raw["width"], raw["height"]) == run_corpus.analysis_size(*four_by_three, CORPUS_SIZE[0])
    assert (raw["width"], raw["height"]) != run_corpus.analysis_size(*LARGER_SIZE, CORPUS_SIZE[0])


def test_a_scan_records_the_size_of_the_rally_s_first_frame_not_a_later_one(
    scanner, numpy, tmp_path: Path
) -> None:
    # Frames 0-1 are one size and 2-3 another; the rally starts at 2.
    scanner.capture.header = LARGER_SIZE
    scanner.capture.frames = [frame(numpy, LARGER_SIZE)] * 2 + [
        frame(numpy, CORPUS_SIZE), frame(numpy, (640, 360))
    ]
    raw = run_corpus.scan(tmp_path / "clip.mp4", 2, 3, scan_config(**{run_corpus.WIDTH_KEY: LARGER_SIZE[0]}))
    assert (raw["width"], raw["height"]) == CORPUS_SIZE


def test_a_scan_with_no_decodable_frame_falls_back_on_the_header_s_analysis_size(
    scanner, tmp_path: Path
) -> None:
    scanner.capture.header = LARGER_SIZE
    scanner.capture.frames = []
    raw = run_corpus.scan(tmp_path / "clip.mp4", 0, 5, scan_config(**{run_corpus.WIDTH_KEY: CORPUS_SIZE[0]}))
    # Fitted like a frame would be: the header's 1920x1080 at the corpus's width.
    assert (raw["width"], raw["height"]) == CORPUS_SIZE
    assert all(type(side) is int for side in (raw["width"], raw["height"]))
    assert raw["people"] == {} and raw["balls"] == {}
    assert scanner.yolo_shapes == []


def test_a_scan_releases_its_capture(scanner, numpy, tmp_path: Path) -> None:
    scanner.capture.frames = [frame(numpy, CORPUS_SIZE)]
    run_corpus.scan(tmp_path / "clip.mp4", 0, 0, scan_config())
    assert scanner.capture.log[-1] == ("release",)


def test_a_scan_of_a_clip_whose_header_lies_is_still_what_run_clip_expects_of_its_cache(
    scanner, numpy, tmp_path: Path
) -> None:
    # Both halves of the cache rule read the frames; were either to read the
    # header, this clip would be rescanned on every run.
    scanner.capture.header = LARGER_SIZE
    scanner.capture.frames = [frame(numpy, CORPUS_SIZE)]
    path = tmp_path / "clip.mp4"
    config = scan_config(**{run_corpus.WIDTH_KEY: LARGER_SIZE[0]})
    raw = run_corpus.scan(path, 0, 0, config)
    expected = run_corpus.analysis_size(*run_corpus.source_size(path), LARGER_SIZE[0])
    assert (raw["width"], raw["height"]) == expected == CORPUS_SIZE


# main reads the width limit before it chooses any clip.


@pytest.mark.parametrize("width", [0, -1, 1280.5, "wide"], ids=["zero", "negative", "fraction", "string"])
def test_main_with_a_bad_width_limit_fails_before_running_any_clip_saying_the_key(
    paths, runs, width: object
) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    paths.config.write_text(config_text(width))
    with pytest.raises(ValueError, match=re.escape(f"{run_corpus.WIDTH_KEY} must be a whole number")):
        run_main(paths)
    assert runs.calls == []
    assert not (paths.derived / "corpus_run.csv").exists()


def test_main_with_a_config_that_does_not_declare_the_width_limit_runs_no_clip(
    paths, runs
) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    paths.config.write_text(config_text(None))
    with pytest.raises(UnknownConfigKeyError, match=re.escape(run_corpus.WIDTH_KEY)):
        run_main(paths)
    assert runs.calls == []


def test_main_with_a_bad_width_limit_fails_even_when_every_clip_is_cached(
    paths, stages
) -> None:
    # Before, the limit was first read inside run_clip after the summary skip,
    # so a fully cached corpus never noticed it.
    row = clip_row("m/rally_0001")
    write_corpus(paths.corpus, [row])
    paths.config.write_text(config_text(0))
    write_summary(paths, row, config=fingerprint(paths.config))
    with pytest.raises(ValueError, match=re.escape(run_corpus.WIDTH_KEY)):
        run_main(paths)


# -- 8. finish ---------------------------------------------------------------


def test_finish_writes_the_summary_it_returns_with_its_run_time(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    summary = run_corpus.finish({"clip_id": "m/rally_0001", "status": "ok"}, path, started=0.0)
    assert json.loads(path.read_text()) == summary
    assert summary["status"] == "ok"
    assert summary["seconds"] > 0


# -- 9. Clips where the analysed (near) team serves --------------------------
#
# The tool proposes such a clip as unusable in its own column and never touches
# ``usable``: the developer approves by setting ``usable`` "no", and the runner
# skips on ``usable`` alone (decided 2026-12-15).

NEAR_SERVE_REASON = "the analysed team serves: track 4 stands cut off by the frame's bottom edge"
# Text the tool did not write, standing for anything already in the column.
OTHER_PROPOSAL = "reviewed by hand"
WITH_PROPOSED = [*CLIP_COLUMNS, run_corpus.PROPOSED_COLUMN]


def near_serve_summary() -> dict[str, str]:
    """A summary as ``run_clip`` leaves it when FR-29 finds the near team serving."""
    return {"status": f"{run_corpus.NEAR_SERVE_STATUS}: {NEAR_SERVE_REASON}"}


def read_corpus(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def corpus_row(path: Path, clip_id: str) -> dict[str, str]:
    [row] = [row for row in read_corpus(path)[1] if row["clip_id"] == clip_id]
    return row


def proposed_row(clip_id: str, proposed: str = "", **values: str) -> dict[str, str]:
    """A corpus row that already has the proposal column."""
    return {**clip_row(clip_id, **values), run_corpus.PROPOSED_COLUMN: proposed}


def write_corpus_unix(
    path: Path, rows: list[dict[str, str]], columns: Optional[list[str]] = None
) -> bytes:
    """Write with bare newlines, so any rewrite through ``csv`` shows in the bytes."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns or CLIP_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return path.read_bytes()


def test_a_near_serve_clip_gets_the_proposal_in_a_column_added_after_the_last(paths) -> None:
    row = clip_row("m/rally_0001")
    write_corpus(paths.corpus, [row])
    assert run_corpus.mark_near_serves([(row, near_serve_summary())]) == 1
    fields, [after] = read_corpus(paths.corpus)
    assert fields == WITH_PROPOSED
    assert after[run_corpus.PROPOSED_COLUMN] == run_corpus.PROPOSAL


@pytest.mark.parametrize("usable", ["", "yes", "maybe", "no"])
def test_a_proposal_never_writes_usable_or_notes(paths, usable: str) -> None:
    row = clip_row("m/rally_0001", usable=usable, notes="checked by eye")
    write_corpus(paths.corpus, [row])
    run_corpus.mark_near_serves([(row, near_serve_summary())])
    after = corpus_row(paths.corpus, "m/rally_0001")
    assert after == {**row, run_corpus.PROPOSED_COLUMN: run_corpus.PROPOSAL}


def test_the_proposal_is_the_tool_s_own_text_not_fr29_s_note(paths) -> None:
    row = clip_row("m/rally_0001")
    write_corpus(paths.corpus, [row])
    run_corpus.mark_near_serves([(row, near_serve_summary())])
    proposal = corpus_row(paths.corpus, "m/rally_0001")[run_corpus.PROPOSED_COLUMN]
    assert NEAR_SERVE_REASON not in proposal
    assert proposal.startswith("no")


@pytest.mark.parametrize("old", [run_corpus.PROPOSAL, OTHER_PROPOSAL])
def test_a_clip_run_and_not_flagged_has_its_proposal_cleared(paths, old: str) -> None:
    row = proposed_row("m/rally_0001", proposed=old)
    write_corpus_unix(paths.corpus, [row], WITH_PROPOSED)
    assert run_corpus.mark_near_serves([(row, {"status": "ok"})]) == 0
    assert corpus_row(paths.corpus, "m/rally_0001") == {
        **row, run_corpus.PROPOSED_COLUMN: ""
    }


def test_a_flagged_clip_holding_other_text_gets_the_proposal(paths) -> None:
    row = proposed_row("m/rally_0001", proposed=OTHER_PROPOSAL)
    write_corpus_unix(paths.corpus, [row], WITH_PROPOSED)
    run_corpus.mark_near_serves([(row, near_serve_summary())])
    after = corpus_row(paths.corpus, "m/rally_0001")
    assert after[run_corpus.PROPOSED_COLUMN] == run_corpus.PROPOSAL


@pytest.mark.parametrize("kept", [run_corpus.PROPOSAL, OTHER_PROPOSAL, ""])
def test_a_row_not_run_keeps_whatever_its_proposal_column_holds(paths, kept: str) -> None:
    rows = [proposed_row("m/rally_0001", proposed=kept), proposed_row("m/rally_0002")]
    write_corpus_unix(paths.corpus, rows, WITH_PROPOSED)
    run_corpus.mark_near_serves([(rows[1], near_serve_summary())])
    assert corpus_row(paths.corpus, "m/rally_0001") == rows[0]
    assert corpus_row(paths.corpus, "m/rally_0002")[run_corpus.PROPOSED_COLUMN] == (
        run_corpus.PROPOSAL
    )


def test_a_row_not_run_gets_an_empty_cell_when_the_column_is_added(paths) -> None:
    rows = [clip_row("m/rally_0001"), clip_row("m/rally_0002")]
    write_corpus(paths.corpus, rows)
    run_corpus.mark_near_serves([(rows[1], near_serve_summary())])
    assert corpus_row(paths.corpus, "m/rally_0001") == {
        **rows[0], run_corpus.PROPOSED_COLUMN: ""
    }


def test_proposing_changes_only_the_flagged_clip_s_proposal(paths) -> None:
    rows = [
        proposed_row("m/rally_0001", rotation="2", set_time_s="6", near_team="USA"),
        proposed_row("m/rally_0002", rotation="3", notes="CHECK: three cuts"),
        proposed_row("m/rally_0003", usable="yes", labelled_by="LS"),
    ]
    write_corpus_unix(paths.corpus, rows, WITH_PROPOSED)
    run_corpus.mark_near_serves(
        [(rows[1], near_serve_summary()), (rows[0], {"status": "ok"}), (rows[2], {"status": "ok"})]
    )
    fields, after = read_corpus(paths.corpus)
    assert fields == WITH_PROPOSED
    assert [row["clip_id"] for row in after] == [row["clip_id"] for row in rows]
    assert after[0] == rows[0]
    assert after[2] == rows[2]
    changed = {key for key in WITH_PROPOSED if after[1][key] != rows[1][key]}
    assert changed == {run_corpus.PROPOSED_COLUMN}


def test_proposing_keeps_a_column_the_tool_does_not_know_and_adds_its_own_after_it(
    paths,
) -> None:
    columns = [*CLIP_COLUMNS, "reviewer"]
    row = {**clip_row("m/rally_0001"), "reviewer": "supervisor"}
    with paths.corpus.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(row)
    run_corpus.mark_near_serves([(row, near_serve_summary())])
    fields, [after] = read_corpus(paths.corpus)
    assert fields == [*columns, run_corpus.PROPOSED_COLUMN]
    assert after["reviewer"] == "supervisor"
    assert after[run_corpus.PROPOSED_COLUMN] == run_corpus.PROPOSAL


def test_an_existing_proposal_column_is_not_added_twice_or_moved(paths) -> None:
    columns = [*CLIP_COLUMNS[:3], run_corpus.PROPOSED_COLUMN, *CLIP_COLUMNS[3:]]
    row = proposed_row("m/rally_0001")
    write_corpus_unix(paths.corpus, [row], columns)
    run_corpus.mark_near_serves([(row, near_serve_summary())])
    fields, [after] = read_corpus(paths.corpus)
    assert fields == columns
    assert after[run_corpus.PROPOSED_COLUMN] == run_corpus.PROPOSAL


@pytest.mark.parametrize(
    "status",
    [
        "ok",
        "no teams: nothing on the near side",
        f"error: ValueError: {run_corpus.NEAR_SERVE_STATUS}",
        f"no calibration: {run_corpus.NEAR_SERVE_STATUS}",
    ],
)
def test_only_a_status_starting_with_the_near_serve_status_proposes_a_clip(
    paths, status: str
) -> None:
    row = proposed_row("m/rally_0001")
    before = write_corpus_unix(paths.corpus, [row], WITH_PROPOSED)
    assert run_corpus.mark_near_serves([(row, {"status": status})]) == 0
    assert paths.corpus.read_bytes() == before


def test_a_summary_with_no_status_proposes_nothing(paths) -> None:
    row = proposed_row("m/rally_0001")
    write_corpus_unix(paths.corpus, [row], WITH_PROPOSED)
    assert run_corpus.mark_near_serves([(row, {})]) == 0
    assert corpus_row(paths.corpus, "m/rally_0001") == row


def test_the_count_is_every_flagged_clip_run(paths) -> None:
    rows = [proposed_row(f"m/rally_000{n}") for n in (1, 2, 3)]
    write_corpus_unix(paths.corpus, rows, WITH_PROPOSED)
    results = [
        (rows[0], near_serve_summary()),
        (rows[1], {"status": "ok"}),
        (rows[2], near_serve_summary()),
    ]
    assert run_corpus.mark_near_serves(results) == 2
    proposals = [row[run_corpus.PROPOSED_COLUMN] for row in read_corpus(paths.corpus)[1]]
    assert proposals == [run_corpus.PROPOSAL, "", run_corpus.PROPOSAL]


def test_nothing_changing_leaves_the_corpus_file_untouched(paths) -> None:
    row = proposed_row("m/rally_0001")
    before = write_corpus_unix(paths.corpus, [row], WITH_PROPOSED)
    run_corpus.mark_near_serves([(row, {"status": "ok"})])
    assert paths.corpus.read_bytes() == before


def test_a_proposal_already_in_place_leaves_the_corpus_file_untouched(paths) -> None:
    row = proposed_row("m/rally_0001", proposed=run_corpus.PROPOSAL)
    before = write_corpus_unix(paths.corpus, [row], WITH_PROPOSED)
    assert run_corpus.mark_near_serves([(row, near_serve_summary())]) == 1
    assert paths.corpus.read_bytes() == before


def test_a_flagged_clip_rewrites_the_corpus_file(paths) -> None:
    """The guard on the rewrite is not a guard against every rewrite."""
    row = proposed_row("m/rally_0001")
    before = write_corpus_unix(paths.corpus, [row], WITH_PROPOSED)
    run_corpus.mark_near_serves([(row, near_serve_summary())])
    assert paths.corpus.read_bytes() != before


def test_main_proposes_a_near_serve_clip_and_the_next_run_still_runs_it(
    paths, runs, capsys
) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001"), clip_row("m/rally_0002")])
    runs.answers["m/rally_0001"] = near_serve_summary()
    assert run_main(paths) == 0
    first = corpus_row(paths.corpus, "m/rally_0001")
    assert first["usable"] == ""
    assert first[run_corpus.PROPOSED_COLUMN] == run_corpus.PROPOSAL
    assert corpus_row(paths.corpus, "m/rally_0002")[run_corpus.PROPOSED_COLUMN] == ""
    out = capsys.readouterr().out
    assert "proposed 1 clip(s)" in out
    assert run_corpus.PROPOSAL in out
    assert str(paths.corpus) in out
    statuses = [row["status"] for row in table_rows(paths)]
    assert statuses[0].startswith(run_corpus.NEAR_SERVE_STATUS)

    runs.calls.clear()
    run_main(paths)
    assert run_ids(runs) == ["m/rally_0001", "m/rally_0002"]


def test_main_skips_a_proposed_clip_once_the_developer_sets_usable_no(paths, runs) -> None:
    write_corpus_unix(
        paths.corpus,
        [
            proposed_row("m/rally_0001", proposed=run_corpus.PROPOSAL, usable="no"),
            proposed_row("m/rally_0002", proposed=run_corpus.PROPOSAL),
        ],
        WITH_PROPOSED,
    )
    run_main(paths)
    assert run_ids(runs) == ["m/rally_0002"]


def test_main_clears_a_proposal_when_the_rerun_clip_no_longer_flags(paths, runs) -> None:
    write_corpus_unix(
        paths.corpus, [proposed_row("m/rally_0001", proposed=run_corpus.PROPOSAL)], WITH_PROPOSED
    )
    run_main(paths)
    assert corpus_row(paths.corpus, "m/rally_0001")[run_corpus.PROPOSED_COLUMN] == ""


def test_main_with_no_near_serve_says_nothing_of_proposing_and_leaves_the_corpus(
    paths, runs, capsys
) -> None:
    before = write_corpus_unix(paths.corpus, [proposed_row("m/rally_0001")], WITH_PROPOSED)
    run_main(paths)
    assert paths.corpus.read_bytes() == before
    lines = capsys.readouterr().out.splitlines()
    assert not [line for line in lines if line.startswith("proposed")]


@pytest.fixture(name="chain")
def chain_fixture(
    paths, monkeypatch: pytest.MonkeyPatch
) -> types.SimpleNamespace:
    """Every stage up to FR-29 replaced by a stand-in that resolves; FR-10 raises ``Reached``.

    ``state.serve`` is the ``ServeResult`` FR-29's stand-in returns. Teams
    resolve with the near side analysed, as ``run_clip`` always marks it.
    FR-3's stand-in places the ball at ``BALL_MARK`` in the first frame and
    reports ``BALL_COVERAGE``; ``state.order`` records FR-3 and FR-29 as they
    run, and ``state.served`` is the dataset FR-29 was given. The clip's source
    is the corpus's size, so a ``raw_cache`` is reused; ``state.stills`` holds
    the arguments each ``stills`` call was given and ``state.court_sizes`` the
    frame size FR-4 was handed.
    """
    import src.calibration.calibration
    import src.court.detector
    import src.detect.ball
    import src.detect.detector
    import src.serve.detector
    import src.setter.identifier
    import src.teams.separator
    import src.track.tracker
    import tools.overlay_court

    state = types.SimpleNamespace(serve=None, order=[], served=None, stills=[], court_sizes=[])

    def place_ball(dataset: Any, result: Any) -> Any:
        state.order.append("FR-3")
        frames = [
            dataclasses.replace(frame, ball_position=BALL_MARK) if i == 0 else frame
            for i, frame in enumerate(dataset.frames)
        ]
        return dataclasses.replace(dataset, frames=frames)

    def detect_serve(self: Any, dataset: Any) -> Any:
        state.order.append("FR-29")
        state.served = dataset
        return state.serve

    def stand_in(**methods: Any) -> type:
        return type("StandIn", (), {"__init__": lambda self, *a, **k: None, **methods})

    calibration = types.SimpleNamespace(
        confidence=0.8, is_resolved=True, notes=(), transform=[[1.0, 0.0, 0.0]] * 3,
        as_calibration=lambda: None,
    )
    patches = {
        (src.court.detector, "CourtDetector"): stand_in(
            detect=lambda self, images, size, *a, **k: (
                state.court_sizes.append(size), types.SimpleNamespace(confidence=0.9)
            )[1]
        ),
        (tools.overlay_court, "boundary_from_detection"): lambda detection: object(),
        (tools.overlay_court, "checks_from_detection"): lambda detection, court: [],
        (src.calibration.calibration, "CourtCalibration"): stand_in(
            calibrate=lambda self, *a, **k: calibration
        ),
        (src.detect.detector, "PlayerDetector"): stand_in(
            detect=lambda self, *a, **k: types.SimpleNamespace(detections=[], continuations=[])
        ),
        (src.track.tracker, "PlayerTracker"): stand_in(
            track=lambda self, *a, **k: types.SimpleNamespace(tracks=[], confidence=FR5_CONFIDENCE)
        ),
        (src.teams.separator, "TeamSeparator"): stand_in(
            separate=lambda self, *a, **k: types.SimpleNamespace(
                is_resolved=True, tracks=[], notes=(), confidence=FR8_CONFIDENCE
            )
        ),
        (src.detect.ball, "BallTracker"): stand_in(
            track=lambda self, *a, **k: types.SimpleNamespace(coverage=BALL_COVERAGE)
        ),
        (src.detect.ball, "apply_ball"): place_ball,
        (src.serve.detector, "ServeDetector"): stand_in(detect=detect_serve),
    }
    for (module, name), value in patches.items():
        monkeypatch.setattr(module, name, value)

    class StoppingSetter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise Reached("setter")

    monkeypatch.setattr(src.setter.identifier, "SetterIdentifier", StoppingSetter)
    monkeypatch.setattr(
        run_corpus, "stills",
        lambda clip_path, frames, max_width: state.stills.append(
            (clip_path, list(frames), max_width)
        ) or [],
    )
    monkeypatch.setattr(run_corpus, "source_size", lambda clip_path: CORPUS_SIZE)
    monkeypatch.setattr(
        run_corpus, "scan", lambda *a, **k: (_ for _ in ()).throw(Reached("scan"))
    )
    return state


# The confidences the stand-ins for FR-5, FR-8, FR-29 (in ``full_chain``) and
# FR-10 report: distinct, so a summary key reading the wrong stage is seen,
# and each with a fourth decimal place that rounds one way only.
FR5_CONFIDENCE = 0.1234
FR8_CONFIDENCE = 0.8766
FR29_CONFIDENCE = 0.6667
FR10_CONFIDENCE = 0.5554

# What FR-3's stand-in reports, and where it places the ball.
BALL_COVERAGE = 0.5
BALL_MARK = Point(x=1.0, y=2.0)


def serve_result(side: Any, resolved: bool, *notes: str) -> Any:
    from src.serve.detector import ServeResult

    return ServeResult(
        serving_side=side, is_resolved=resolved, confidence=0.0, notes=tuple(notes),
        contact_frame=20 if resolved else None,
    )


def test_run_clip_stops_at_fr29_when_the_analysed_team_serves(paths, chain) -> None:
    from src.dataset.io import read_dataset
    from src.dataset.schema import CourtSide

    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    chain.serve = serve_result(CourtSide.NEAR, False, NEAR_SERVE_REASON, "second note")
    summary = run_corpus.run_clip(row, scan_config(), "print", False)
    assert summary["status"] == (
        f"{run_corpus.NEAR_SERVE_STATUS}: {NEAR_SERVE_REASON} | second note"
    )
    assert summary["serve_contact"] is None
    assert summary["ball_coverage"] == BALL_COVERAGE, "FR-3 ran before FR-29 stopped the chain"
    assert "setter_track" not in summary
    out = paths.derived / row["clip_id"]
    assert json.loads((out / "summary.json").read_text()) == summary
    assert read_dataset(out / "dataset.json").serve_contact is None


@pytest.mark.parametrize("resolved", [True, False], ids=["resolved", "unresolved"])
def test_run_clip_goes_on_to_fr10_when_the_other_team_serves(
    paths, chain, resolved: bool
) -> None:
    """An unresolved far serve is not a near serve: FR-10 still runs, as before."""
    from src.dataset.schema import CourtSide

    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    chain.serve = serve_result(CourtSide.FAR, resolved, "no FAR track jumps")
    with pytest.raises(Reached, match="setter"):
        run_corpus.run_clip(row, scan_config(), "print", False)


def test_run_clip_runs_fr3_before_fr29_so_fr29_can_fall_back_on_the_ball(paths, chain) -> None:
    """FR-29 reads ``frames[].ballPosition`` when it finds no jump, so FR-3 must have written it."""
    from src.dataset.schema import CourtSide

    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    chain.serve = serve_result(CourtSide.FAR, True, "from the ball")
    with pytest.raises(Reached, match="setter"):
        run_corpus.run_clip(row, scan_config(), "print", False)
    assert chain.order == ["FR-3", "FR-29"]
    assert chain.served.frames[0].ball_position == BALL_MARK


# -- FR-3 is handed FR-2's people ----------------------------------------------
# The cache holds every person YOLO found at ball.min_confidence; FR-3 drops
# shoes only by the people FR-2 itself would keep, at detector.confidence.

PERSON_CONFIDENCE = 0.4
# FR-3's and FR-2's keys for the real stages; only the two confidences and the
# feet band act on this test, the rest only have to validate.
CHAIN_FR3_VALUES = {
    CONFIG_KEY_MAX_SPEED: 1800.0,
    CONFIG_KEY_MAX_GAP: 0.17,
    CONFIG_KEY_MIN_POINTS: 6,
    CONFIG_KEY_MIN_TRAVEL: 60.0,
    CONFIG_KEY_FEET_BAND: 0.25,
    DETECTOR_KEY_CONFIDENCE: PERSON_CONFIDENCE,
    CONFIG_KEY_MIN_BOX_HEIGHT: 150.0,
    CONFIG_KEY_COURT_MARGIN: 2.0,
    CONFIG_KEY_FAR_MARGIN: 8.0,
    CONFIG_KEY_OCCLUDER_TOLERANCE: 5.0,
    CONFIG_KEY_OCCLUDER_FRACTION: 0.5,
}
# A standing player 80 px tall, whose shoes are the bottom 20 px of his box.
SHOE_PLAYER = Rect(x=100.0, y=100.0, width=40.0, height=80.0)
OTHER_PLAYER = Rect(x=600.0, y=100.0, width=40.0, height=80.0)


def shoe_of(box: Rect) -> list[float]:
    """A 4 px ball box centred two pixels above the box's bottom, as the cache holds it."""
    return [box.x + box.width / 2 - 2.0, box.y + box.height - 4.0, 4.0, 4.0, 0.9]


@pytest.mark.parametrize("below", [False, True], ids=["at_threshold", "just_under"])
def test_run_clip_hands_fr3_the_people_fr2_keeps_by_frame_number(
    paths, chain, monkeypatch: pytest.MonkeyPatch, below: bool
) -> None:
    """Both players' shoes are found; only the player scored at FR-2's
    ``detector.confidence`` drops his, the other scored under it."""
    import src.detect.ball
    import src.detect.detector
    from src.dataset.schema import CourtSide

    class People(PlayerDetector):
        def detect(self, *a: Any, **k: Any) -> Any:
            return types.SimpleNamespace(detections=[], continuations=[])

    class Recording(BallTracker):
        def track(self, candidates: Any, timestamps: Any, people: Any = None) -> Any:
            chain.ball_people = people
            chain.ball_result = super().track(candidates, timestamps, people)
            return chain.ball_result

    monkeypatch.setattr(src.detect.detector, "PlayerDetector", People)
    monkeypatch.setattr(src.detect.ball, "BallTracker", Recording)
    row = clip_row("m/rally_0001")
    frame = int(row["first_frame"])
    kept_score = PERSON_CONFIDENCE - (0.01 if below else 0.0)
    people = {
        str(frame): [
            [SHOE_PLAYER.x, SHOE_PLAYER.y, SHOE_PLAYER.width, SHOE_PLAYER.height, kept_score, 0.0, 0.0],
            [OTHER_PLAYER.x, OTHER_PLAYER.y, OTHER_PLAYER.width, OTHER_PLAYER.height,
             PERSON_CONFIDENCE - 0.01, 0.0, 0.0],
        ]
    }
    balls = {str(frame): [shoe_of(SHOE_PLAYER), shoe_of(OTHER_PLAYER)]}
    write_raw(paths, row, raw_cache(row, people=people, balls=balls))
    chain.serve = serve_result(CourtSide.FAR, True, "serve from the jump")
    with pytest.raises(Reached, match="setter"):
        run_corpus.run_clip(row, scan_config(**CHAIN_FR3_VALUES), "print", False)
    assert chain.ball_people[frame] == ([] if below else [SHOE_PLAYER])
    assert all(isinstance(key, int) for key in chain.ball_people)
    assert chain.ball_result.feet_dropped == (0 if below else 1)
    assert chain.ball_result.candidate_count == (2 if below else 1)


def _real_setter_pose() -> type:
    from src.detect.pose import SetterPose

    return SetterPose


REAL_SETTER_POSE = _real_setter_pose()
"""FR-32's own class, kept before any fixture replaces it."""

# What FR-32's stand-in in ``full_chain`` reports as its threshold, and the
# object the stand-in pose model loader returns.
POSE_CONFIDENCE = 0.3
POSE_FINDER = object()


# -- FR-31 in the chain --------------------------------------------------------
# run_clip runs FR-31 after FR-30, on the dataset FR-30 wrote into, and records
# the attack's contact, track and zone in the summary and the dataset file.

SET_FRAME = 30
ATTACK_FRAME = 45
ATTACK_TRACK = 5
FR10_NOTE = "track 11 nearest the setting zone"
FR30_NOTE = "the ball turns at the setter's hands"


@pytest.fixture(name="full_chain")
def full_chain_fixture(chain, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """``chain`` with FR-10 and FR-30 resolving and FR-31 answering ``state.attack``.

    FR-30's stand-in writes ``SET_FRAME`` into the dataset, so a test can see
    FR-31 was handed FR-30's output. ``apply_attack`` is the real one, so the
    dataset file shows what FR-31's result writes. ``state.attack_built`` holds
    the arguments FR-31 was built with.
    """
    import src.attack.detector
    import src.setcontact.detector
    import src.setter.identifier
    from src.dataset.schema import CourtSide

    chain.serve = dataclasses.replace(
        serve_result(CourtSide.FAR, True, "serve from the jump"), confidence=FR29_CONFIDENCE
    )
    chain.attack = None
    chain.attacked = None
    chain.attack_built = None
    # FR-30's answer: the setter's own set unless a test replaces it, e.g.
    # with one where the ball named another track (``named_by_ball``).
    chain.contact = types.SimpleNamespace(
        set_contact=SET_FRAME, setter_touched=True, notes=(FR30_NOTE,),
        setter_track=11, named_by_ball=False,
    )

    class Setter:
        def __init__(self, *a: Any, **k: Any) -> None:
            pass

        def identify(self, dataset: Any) -> Any:
            chain.order.append("FR-10")
            return types.SimpleNamespace(setter_track=11, notes=(FR10_NOTE,), confidence=FR10_CONFIDENCE)

    class SetContact:
        def __init__(self, *a: Any, **k: Any) -> None:
            pass

        def detect(self, dataset: Any) -> Any:
            chain.order.append("FR-30")
            return chain.contact

    def apply_contact(dataset: Any, result: Any) -> Any:
        return dataclasses.replace(
            dataset, set_contact=result.set_contact, setter_touched=result.setter_touched
        )

    class Attack:
        def __init__(self, config: Any, court: Any = None) -> None:
            chain.attack_built = (config, court)

        def detect(self, dataset: Any) -> Any:
            chain.order.append("FR-31")
            chain.attacked = dataset
            return chain.attack

    monkeypatch.setattr(src.setter.identifier, "SetterIdentifier", Setter)
    monkeypatch.setattr(src.setter.identifier, "apply_roles", lambda dataset, result: dataset)
    monkeypatch.setattr(src.setcontact.detector, "SetContactDetector", SetContact)
    monkeypatch.setattr(src.setcontact.detector, "apply_set_contact", apply_contact)
    monkeypatch.setattr(src.attack.detector, "AttackDetector", Attack)

    # FR-32 after FR-31: a stand-in naming no frames unless a test sets
    # ``chain.pose_needed``, so the FR-31 tests run past it untouched.
    import src.detect.pose

    chain.pose = src.detect.pose.PoseResult(is_resolved=False, notes=())
    chain.pose_needed = ()
    chain.pose_built = None
    chain.posed = None
    chain.pose_measures = []
    chain.pose_models = []

    class Pose:
        min_confidence = POSE_CONFIDENCE

        def __init__(self, config: Any) -> None:
            chain.pose_built = config

        def frames_needed(self, dataset: Any) -> tuple[int, ...]:
            chain.order.append("FR-32")
            chain.posed = dataset
            return chain.pose_needed

        def measure(self, dataset: Any, images: Any, finder: Any) -> Any:
            chain.pose_measures.append((dataset, dict(images), finder))
            return chain.pose

    def load_pose_model(confidence: float) -> Any:
        chain.pose_models.append(confidence)
        return POSE_FINDER

    monkeypatch.setattr(src.detect.pose, "SetterPose", Pose)
    monkeypatch.setattr(run_corpus, "pose_model", load_pose_model)

    # FR-33 after FR-32: a stand-in answering ``chain.features``, recording what
    # it was built with and the dataset it was handed.
    import src.features.extractor

    chain.features = src.features.extractor.FeatureResult(is_resolved=False, notes=())
    chain.features_built = None
    chain.featured = None

    class Features:
        def __init__(self, config: Any, court: Any = None) -> None:
            chain.features_built = (config, court)

        def extract(self, dataset: Any) -> Any:
            chain.order.append("FR-33")
            chain.featured = dataset
            return chain.features

    monkeypatch.setattr(src.features.extractor, "FeatureExtractor", Features)
    return chain


def attack_result(resolved: bool, *notes: str) -> Any:
    from src.attack.detector import AttackResult

    if not resolved:
        return AttackResult(is_resolved=False, notes=tuple(notes))
    return AttackResult(
        is_resolved=True, notes=tuple(notes), attack_contact=ATTACK_FRAME,
        attack_track=ATTACK_TRACK, attack_zone="RIGHT", apex_frame=ATTACK_FRAME - 5,
    )


def run_full(paths, full_chain, result: Any) -> tuple[dict, Any]:
    from src.dataset.io import read_dataset

    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    full_chain.attack = result
    summary = run_corpus.run_clip(row, scan_config(), "print", False)
    return summary, read_dataset(paths.derived / row["clip_id"] / "dataset.json")


def test_run_clip_runs_fr31_after_fr30_on_the_dataset_fr30_wrote(paths, full_chain) -> None:
    run_full(paths, full_chain, attack_result(True, "found"))
    assert full_chain.order == ["FR-3", "FR-29", "FR-10", "FR-30", "FR-31", "FR-32", "FR-33"]
    assert full_chain.attacked.set_contact == SET_FRAME
    assert full_chain.attacked.setter_touched is True


def test_run_clip_builds_fr31_with_the_run_s_config_and_court(paths, full_chain) -> None:
    from src.courtmodel.model import CourtModel

    config = scan_config()
    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    full_chain.attack = attack_result(True, "found")
    run_corpus.run_clip(row, config, "print", False)
    built_config, court = full_chain.attack_built
    assert built_config is config
    assert isinstance(court, CourtModel)


def test_run_clip_records_the_attack_in_the_summary_and_the_dataset(paths, full_chain) -> None:
    summary, dataset = run_full(paths, full_chain, attack_result(True, "the ball reaches track 5"))
    assert summary["status"] == "ok"
    assert (summary["attack_contact"], summary["attack_track"], summary["attack_zone"]) == (
        ATTACK_FRAME, ATTACK_TRACK, "RIGHT",
    )
    assert summary["notes"]["fr31"] == "the ball reaches track 5"
    assert summary["notes"]["fr30"] == FR30_NOTE
    assert (dataset.attack_contact, dataset.attack_track, dataset.attack_zone) == (
        ATTACK_FRAME, ATTACK_TRACK, "RIGHT",
    )
    assert dataset.set_contact == SET_FRAME
    on_disk = json.loads((paths.derived / "m/rally_0001" / "summary.json").read_text())
    assert on_disk == summary


def test_run_clip_records_an_unresolved_attack_as_empty_with_its_note(paths, full_chain) -> None:
    summary, dataset = run_full(paths, full_chain, attack_result(False, "no apex"))
    assert summary["status"] == "ok", "an attack not found is a finding, not a failed clip"
    assert (summary["attack_contact"], summary["attack_track"], summary["attack_zone"]) == (
        None, None, None,
    )
    assert summary["notes"]["fr31"] == "no apex"
    assert (dataset.attack_contact, dataset.attack_track, dataset.attack_zone) == (None, None, None)


def test_run_clip_records_an_empty_fr31_note_when_there_is_none(paths, full_chain) -> None:
    summary, _ = run_full(paths, full_chain, attack_result(False))
    assert summary["notes"]["fr31"] == ""


# -- FR-30 naming the setter from the ball -------------------------------------

NAMED_TRACK = 17
"""A track other than FR-10's 11, which the ball names the setter."""


def test_a_setter_named_by_the_ball_replaces_fr10_s_in_the_summary(paths, full_chain) -> None:
    full_chain.contact = types.SimpleNamespace(
        set_contact=SET_FRAME, setter_touched=True, notes=(FR30_NOTE,),
        setter_track=NAMED_TRACK, named_by_ball=True,
    )
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert summary["setter_track"] == NAMED_TRACK
    assert summary["setter_named_by_ball"] is True
    assert summary["set_contact"] == SET_FRAME
    assert summary["setter_touched"] is True
    on_disk = json.loads((paths.derived / "m/rally_0001" / "summary.json").read_text())
    assert on_disk["setter_track"] == NAMED_TRACK
    assert on_disk["setter_named_by_ball"] is True


def test_fr10_s_setter_stays_in_the_summary_when_the_ball_named_nobody(
    paths, full_chain
) -> None:
    """FR-30's own setter_track is not copied over unless the ball named him."""
    full_chain.contact = types.SimpleNamespace(
        set_contact=SET_FRAME, setter_touched=True, notes=(FR30_NOTE,),
        setter_track=NAMED_TRACK, named_by_ball=False,
    )
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert summary["setter_track"] == 11
    assert "setter_named_by_ball" not in summary


def test_run_clip_cuts_fr31_s_note_as_it_cuts_the_others(paths, full_chain) -> None:
    long_note = "x" * 1000
    summary, _ = run_full(paths, full_chain, attack_result(True, long_note, "second"))
    assert summary["notes"]["fr31"] == long_note[: len(summary["notes"]["fr31"])]
    assert len(summary["notes"]["fr31"]) < len(long_note)


def test_run_clip_does_not_run_fr31_when_the_near_team_serves(paths, full_chain) -> None:
    from src.dataset.schema import CourtSide

    full_chain.serve = serve_result(CourtSide.NEAR, False, NEAR_SERVE_REASON)
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert "FR-31" not in full_chain.order
    assert "attack_zone" not in summary


# -- the table and the progress line --


def test_run_clip_records_fr5_fr8_fr29_and_fr10_s_confidences_rounded_to_three_places(
    paths, full_chain
) -> None:
    """For the rally runner's confidence (FR-21): each stage's own, read off its result."""
    summary, _ = run_full(paths, full_chain, attack_result(False, "no apex"))
    assert (
        summary["fr5_confidence"], summary["fr8_confidence"],
        summary["fr29_confidence"], summary["fr10_confidence"],
    ) == (0.123, 0.877, 0.667, 0.555)


def test_the_stage_confidences_are_written_to_the_clip_s_summary_file(paths, full_chain) -> None:
    summary, _ = run_full(paths, full_chain, attack_result(False, "no apex"))
    written = json.loads((paths.derived / "m/rally_0001" / "summary.json").read_text())
    for key in ("fr5_confidence", "fr8_confidence", "fr29_confidence", "fr10_confidence"):
        assert written[key] == summary[key]


def test_a_cached_summary_returns_the_confidences_it_recorded(paths, full_chain) -> None:
    first, _ = run_full(paths, full_chain, attack_result(False, "no apex"))
    row = clip_row("m/rally_0001")
    again = run_corpus.run_clip(row, scan_config(), "print", False)
    assert again["cached"] is True
    assert again["fr10_confidence"] == first["fr10_confidence"]


def test_a_near_serve_records_fr29_s_confidence_but_none_for_fr10(paths, chain) -> None:
    """FR-29's confidence is recorded before the near-serve stop; FR-10 never ran."""
    from src.dataset.schema import CourtSide

    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    chain.serve = dataclasses.replace(
        serve_result(CourtSide.NEAR, False, NEAR_SERVE_REASON), confidence=FR29_CONFIDENCE
    )
    summary = run_corpus.run_clip(row, scan_config(), "print", False)
    assert summary["status"].startswith(run_corpus.NEAR_SERVE_STATUS)
    assert (summary["fr5_confidence"], summary["fr8_confidence"], summary["fr29_confidence"]) == (
        0.123, 0.877, 0.667,
    )
    assert "fr10_confidence" not in summary


def test_a_confidence_of_zero_is_recorded_as_zero_not_left_out(paths, chain) -> None:
    from src.dataset.schema import CourtSide

    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    chain.serve = serve_result(CourtSide.NEAR, False, NEAR_SERVE_REASON)
    summary = run_corpus.run_clip(row, scan_config(), "print", False)
    assert summary["fr29_confidence"] == 0.0


def test_the_table_holds_the_attack_beside_the_developer_s_set_direction(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001", set_direction="LEFT")])
    runs.answers["m/rally_0001"] = {
        "status": "ok", "fps": FPS, "set_contact": 30, "attack_contact": ATTACK_FRAME,
        "attack_track": ATTACK_TRACK, "attack_zone": "RIGHT",
    }
    run_main(paths)
    [row] = table_rows(paths)
    assert row["attack_contact"] == str(ATTACK_FRAME)
    assert row["attack_zone"] == "RIGHT"
    assert row["label_set_direction"] == "LEFT"


def test_the_table_leaves_the_attack_empty_when_none_was_found(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "ok", "fps": FPS}
    run_main(paths)
    [row] = table_rows(paths)
    assert (row["attack_contact"], row["attack_zone"], row["label_set_direction"]) == ("", "", "")


def test_the_progress_line_names_the_attack_zone(paths, runs, capsys) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "ok", "fps": FPS, "set_contact": 7, "attack_zone": "MIDDLE"}
    run_main(paths)
    first = capsys.readouterr().out.splitlines()[0]
    assert "attack MIDDLE," in first


# -- proposing the set direction --

WITH_DIRECTION = [*CLIP_COLUMNS, run_corpus.DIRECTION_COLUMN]
OTHER_DIRECTION = "LEFT?"
"""Text the tool did not write, standing for anything already in the column."""


def attack_summary(zone: Optional[str] = "RIGHT") -> dict[str, Any]:
    """A summary as ``run_clip`` leaves it when FR-31 ran."""
    return {"status": "ok", "attack_zone": zone}


def direction_row(clip_id: str, direction: str = "", **values: str) -> dict[str, str]:
    return {**clip_row(clip_id, **values), run_corpus.DIRECTION_COLUMN: direction}


def test_a_found_zone_is_proposed_in_a_column_added_after_the_last(paths) -> None:
    row = clip_row("m/rally_0001")
    write_corpus(paths.corpus, [row])
    assert run_corpus.propose_directions([(row, attack_summary("RIGHT"))]) == 1
    fields, [after] = read_corpus(paths.corpus)
    assert fields == WITH_DIRECTION
    assert after == {**row, run_corpus.DIRECTION_COLUMN: "RIGHT"}


@pytest.mark.parametrize("label", ["", "LEFT", "RIGHT"])
def test_a_proposed_direction_never_writes_the_developer_s_set_direction(paths, label: str) -> None:
    row = clip_row("m/rally_0001", set_direction=label, notes="checked by eye")
    write_corpus(paths.corpus, [row])
    run_corpus.propose_directions([(row, attack_summary("MIDDLE"))])
    after = corpus_row(paths.corpus, "m/rally_0001")
    assert after == {**row, run_corpus.DIRECTION_COLUMN: "MIDDLE"}


@pytest.mark.parametrize(
    "summary",
    [attack_summary(None), attack_summary(""), {"status": "ok"}, near_serve_summary()],
    ids=["none", "empty", "absent", "near-serve"],
)
def test_no_zone_anywhere_and_no_column_leaves_the_corpus_file_untouched(
    paths, summary: dict
) -> None:
    """A missing column is added only when there is a value to write."""
    row = clip_row("m/rally_0001")
    before = write_corpus_unix(paths.corpus, [row])
    assert run_corpus.propose_directions([(row, summary)]) == 0
    assert paths.corpus.read_bytes() == before


@pytest.mark.parametrize("old", ["LEFT", OTHER_DIRECTION])
def test_a_clip_run_with_no_attack_has_its_proposed_direction_cleared(paths, old: str) -> None:
    row = direction_row("m/rally_0001", direction=old)
    write_corpus_unix(paths.corpus, [row], WITH_DIRECTION)
    assert run_corpus.propose_directions([(row, attack_summary(None))]) == 0
    assert corpus_row(paths.corpus, "m/rally_0001") == {**row, run_corpus.DIRECTION_COLUMN: ""}


def test_a_rerun_with_another_zone_replaces_the_proposal(paths) -> None:
    row = direction_row("m/rally_0001", direction="LEFT")
    write_corpus_unix(paths.corpus, [row], WITH_DIRECTION)
    run_corpus.propose_directions([(row, attack_summary("RIGHT"))])
    assert corpus_row(paths.corpus, "m/rally_0001")[run_corpus.DIRECTION_COLUMN] == "RIGHT"


@pytest.mark.parametrize("kept", ["LEFT", OTHER_DIRECTION, ""])
def test_a_row_not_run_keeps_whatever_its_direction_column_holds(paths, kept: str) -> None:
    rows = [direction_row("m/rally_0001", direction=kept), direction_row("m/rally_0002")]
    write_corpus_unix(paths.corpus, rows, WITH_DIRECTION)
    run_corpus.propose_directions([(rows[1], attack_summary("MIDDLE"))])
    assert corpus_row(paths.corpus, "m/rally_0001") == rows[0]
    assert corpus_row(paths.corpus, "m/rally_0002")[run_corpus.DIRECTION_COLUMN] == "MIDDLE"


def test_a_row_not_run_gets_an_empty_direction_when_the_column_is_added(paths) -> None:
    rows = [clip_row("m/rally_0001"), clip_row("m/rally_0002")]
    write_corpus(paths.corpus, rows)
    run_corpus.propose_directions([(rows[1], attack_summary("LEFT"))])
    assert corpus_row(paths.corpus, "m/rally_0001") == {**rows[0], run_corpus.DIRECTION_COLUMN: ""}


def test_proposing_a_direction_changes_only_that_column(paths) -> None:
    rows = [
        direction_row("m/rally_0001", rotation="2", set_time_s="6", near_team="USA"),
        direction_row("m/rally_0002", usable="yes", set_direction="LEFT", notes="CHECK: cuts"),
    ]
    write_corpus_unix(paths.corpus, rows, WITH_DIRECTION)
    run_corpus.propose_directions([(rows[1], attack_summary("RIGHT")), (rows[0], attack_summary(None))])
    fields, after = read_corpus(paths.corpus)
    assert fields == WITH_DIRECTION
    assert [row["clip_id"] for row in after] == [row["clip_id"] for row in rows]
    assert after[0] == rows[0]
    changed = {key for key in WITH_DIRECTION if after[1][key] != rows[1][key]}
    assert changed == {run_corpus.DIRECTION_COLUMN}


def test_the_direction_count_is_every_clip_run_with_a_zone(paths) -> None:
    rows = [direction_row(f"m/rally_000{n}") for n in (1, 2, 3)]
    write_corpus_unix(paths.corpus, rows, WITH_DIRECTION)
    results = [
        (rows[0], attack_summary("LEFT")),
        (rows[1], attack_summary(None)),
        (rows[2], attack_summary("RIGHT")),
    ]
    assert run_corpus.propose_directions(results) == 2
    directions = [row[run_corpus.DIRECTION_COLUMN] for row in read_corpus(paths.corpus)[1]]
    assert directions == ["LEFT", "", "RIGHT"]


def test_a_direction_already_in_place_leaves_the_corpus_file_untouched(paths) -> None:
    row = direction_row("m/rally_0001", direction="LEFT")
    before = write_corpus_unix(paths.corpus, [row], WITH_DIRECTION)
    assert run_corpus.propose_directions([(row, attack_summary("LEFT"))]) == 1
    assert paths.corpus.read_bytes() == before


def test_a_new_direction_rewrites_the_corpus_file(paths) -> None:
    row = direction_row("m/rally_0001")
    before = write_corpus_unix(paths.corpus, [row], WITH_DIRECTION)
    run_corpus.propose_directions([(row, attack_summary("LEFT"))])
    assert paths.corpus.read_bytes() != before


def test_the_two_proposal_columns_sit_side_by_side_and_each_keeps_its_own(paths) -> None:
    columns = [*CLIP_COLUMNS, run_corpus.PROPOSED_COLUMN, run_corpus.DIRECTION_COLUMN]
    row = {**proposed_row("m/rally_0001", proposed=run_corpus.PROPOSAL), run_corpus.DIRECTION_COLUMN: ""}
    write_corpus_unix(paths.corpus, [row], columns)
    run_corpus.propose_directions([(row, attack_summary("MIDDLE"))])
    fields, [after] = read_corpus(paths.corpus)
    assert fields == columns
    assert after[run_corpus.PROPOSED_COLUMN] == run_corpus.PROPOSAL
    assert after[run_corpus.DIRECTION_COLUMN] == "MIDDLE"


# -- mark_near_serves through _write_column --


def test_no_near_serve_and_no_proposal_column_leaves_the_corpus_file_untouched(paths) -> None:
    """Changed with _write_column: the column is added only when a clip is flagged."""
    row = clip_row("m/rally_0001")
    before = write_corpus_unix(paths.corpus, [row])
    assert run_corpus.mark_near_serves([(row, {"status": "ok"})]) == 0
    assert paths.corpus.read_bytes() == before
    assert read_corpus(paths.corpus)[0] == CLIP_COLUMNS


def test_an_empty_run_leaves_a_corpus_with_no_proposal_columns_untouched(paths) -> None:
    before = write_corpus_unix(paths.corpus, [clip_row("m/rally_0001")])
    assert run_corpus.mark_near_serves([]) == 0
    assert run_corpus.propose_directions([]) == 0
    assert paths.corpus.read_bytes() == before


# -- main --


def test_main_proposes_each_found_zone_and_says_how_many(paths, runs, capsys) -> None:
    write_corpus(
        paths.corpus,
        [clip_row("m/rally_0001"), clip_row("m/rally_0002"), clip_row("m/rally_0003")],
    )
    runs.answers["m/rally_0001"] = attack_summary("LEFT")
    runs.answers["m/rally_0003"] = attack_summary("RIGHT")
    assert run_main(paths) == 0
    directions = [row[run_corpus.DIRECTION_COLUMN] for row in read_corpus(paths.corpus)[1]]
    assert directions == ["LEFT", "", "RIGHT"]
    out = capsys.readouterr().out
    assert (
        f"proposed a set direction for 2 clip(s) in {paths.corpus}'s "
        f"{run_corpus.DIRECTION_COLUMN} column; copy it into set_direction to approve"
    ) in out


def test_main_with_no_attack_says_nothing_of_directions_and_adds_no_column(
    paths, runs, capsys
) -> None:
    before = write_corpus_unix(paths.corpus, [clip_row("m/rally_0001")])
    run_main(paths)
    assert paths.corpus.read_bytes() == before
    assert "set direction" not in capsys.readouterr().out


def test_main_adds_the_near_serve_column_before_the_direction_column(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001"), clip_row("m/rally_0002")])
    runs.answers["m/rally_0001"] = near_serve_summary()
    runs.answers["m/rally_0002"] = attack_summary("MIDDLE")
    run_main(paths)
    fields, rows = read_corpus(paths.corpus)
    assert fields == [*CLIP_COLUMNS, run_corpus.PROPOSED_COLUMN, run_corpus.DIRECTION_COLUMN]
    assert [(r[run_corpus.PROPOSED_COLUMN], r[run_corpus.DIRECTION_COLUMN]) for r in rows] == [
        (run_corpus.PROPOSAL, ""), ("", "MIDDLE"),
    ]


def test_main_clears_a_direction_when_the_rerun_clip_finds_no_attack(paths, runs) -> None:
    write_corpus_unix(paths.corpus, [direction_row("m/rally_0001", direction="LEFT")], WITH_DIRECTION)
    run_main(paths)
    assert corpus_row(paths.corpus, "m/rally_0001")[run_corpus.DIRECTION_COLUMN] == ""


def test_main_does_not_skip_a_clip_for_its_proposed_direction(paths, runs) -> None:
    write_corpus_unix(
        paths.corpus,
        [direction_row("m/rally_0001", direction="LEFT", set_direction="LEFT")],
        WITH_DIRECTION,
    )
    run_main(paths)
    assert run_ids(runs) == ["m/rally_0001"]


# -- FR-32 in the chain --------------------------------------------------------
# run_clip runs FR-32 after FR-31 on the dataset FR-31 wrote: it decodes only
# the frames FR-32 names, at the run's width limit, measures them through one
# pose model per run and confidence, writes the keypoints into the dataset file
# with the real apply_pose, and records posed_frames and an fr32 note.

SETTER_TRACK = 11
OTHER_TRACK = 4
POSE_FRAMES = (SET_FRAME - 1, SET_FRAME)


def body_points(offset: float) -> tuple[Any, ...]:
    from src.dataset.schema import KEYPOINT_NAMES, Keypoint

    return tuple(
        Keypoint(x=offset + number, y=offset + 2 * number, confidence=0.9)
        for number in range(len(KEYPOINT_NAMES))
    )


@pytest.fixture(name="pose_chain")
def pose_chain_fixture(full_chain, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """``full_chain`` with the setter and another player observed on ``POSE_FRAMES``.

    FR-10's ``apply_roles`` stand-in adds the observations, the other player's
    carrying keypoints as a stale earlier run would leave them. ``stills``
    returns a marker per frame, ``("frame", index)``, except for frames in
    ``state.undecodable``, and records each call in ``state.stills``.
    """
    import src.setter.identifier
    from src.dataset.schema import PlayerObservation, Point, Rect

    full_chain.undecodable = set()
    full_chain.stills = []

    def add_players(dataset: Any, result: Any) -> Any:
        observations = [
            PlayerObservation(
                frame_index=frame, track_id=track,
                bounding_box=Rect(x=10.0, y=20.0, width=30.0, height=90.0),
                court_position=Point(x=4.0, y=8.0),
                keypoints=None if track == SETTER_TRACK else body_points(500.0),
            )
            for frame in POSE_FRAMES
            for track in (SETTER_TRACK, OTHER_TRACK)
        ]
        return dataclasses.replace(dataset, observations=observations)

    def decode(clip_path: Path, frames: Any, max_width: int) -> list:
        full_chain.stills.append((clip_path, list(frames), max_width))
        return [("frame", index) for index in frames if index not in full_chain.undecodable]

    monkeypatch.setattr(src.setter.identifier, "apply_roles", add_players)
    monkeypatch.setattr(run_corpus, "stills", decode)
    return full_chain


def pose_result(*notes: str, frames: tuple[int, ...] = POSE_FRAMES) -> Any:
    from src.detect.pose import PoseResult

    return PoseResult(
        is_resolved=bool(frames), notes=tuple(notes), setter_track=SETTER_TRACK,
        window=POSE_FRAMES, poses={frame: body_points(frame) for frame in frames},
    )


def test_run_clip_runs_fr32_on_the_dataset_fr31_wrote(paths, pose_chain) -> None:
    run_full(paths, pose_chain, attack_result(True, "found"))
    assert pose_chain.order[-3:-1] == ["FR-31", "FR-32"]
    assert pose_chain.posed.attack_zone == "RIGHT"
    assert pose_chain.posed.set_contact == SET_FRAME


def test_run_clip_builds_fr32_with_the_run_s_config(paths, pose_chain) -> None:
    config = scan_config()
    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    pose_chain.attack = attack_result(True, "found")
    run_corpus.run_clip(row, config, "print", False)
    assert pose_chain.pose_built is config


def test_run_clip_decodes_only_the_frames_fr32_names_at_the_width_limit(paths, pose_chain) -> None:
    pose_chain.pose_needed = POSE_FRAMES
    pose_chain.pose = pose_result("measured")
    run_full(paths, pose_chain, attack_result(True, "found"))
    calls = [call for call in pose_chain.stills if set(call[1]) <= set(POSE_FRAMES)]
    assert sorted(frame for _, frames, _ in calls for frame in frames) == sorted(POSE_FRAMES)
    assert all(width == MAX_WIDTH for _, _, width in calls)
    [(_, images, _)] = pose_chain.pose_measures
    assert images == {index: ("frame", index) for index in POSE_FRAMES}


def test_run_clip_measures_through_the_pose_model_at_fr32_s_confidence(paths, pose_chain) -> None:
    pose_chain.pose_needed = POSE_FRAMES
    pose_chain.pose = pose_result("measured")
    run_full(paths, pose_chain, attack_result(True, "found"))
    assert pose_chain.pose_models == [POSE_CONFIDENCE]
    [(_, _, finder)] = pose_chain.pose_measures
    assert finder is POSE_FINDER


def test_run_clip_writes_the_setter_s_keypoints_into_the_dataset_file(paths, pose_chain) -> None:
    pose_chain.pose_needed = POSE_FRAMES
    pose_chain.pose = pose_result("measured")
    summary, dataset = run_full(paths, pose_chain, attack_result(True, "found"))
    setter = {o.frame_index: o.keypoints for o in dataset.observations if o.track_id == SETTER_TRACK}
    assert setter == {frame: body_points(frame) for frame in POSE_FRAMES}
    assert summary["posed_frames"] == len(POSE_FRAMES)


def test_run_clip_clears_another_player_s_stale_keypoints_when_fr32_runs(paths, pose_chain) -> None:
    pose_chain.pose_needed = POSE_FRAMES
    pose_chain.pose = pose_result("measured")
    _, dataset = run_full(paths, pose_chain, attack_result(True, "found"))
    others = [o.keypoints for o in dataset.observations if o.track_id == OTHER_TRACK]
    assert others and all(points is None for points in others)


def test_run_clip_records_fr32_s_first_note_cut_as_the_others(paths, pose_chain) -> None:
    pose_chain.pose_needed = POSE_FRAMES
    long_note = "y" * 1000
    pose_chain.pose = pose_result(long_note, "second")
    summary, _ = run_full(paths, pose_chain, attack_result(True, "z" * 1000))
    note = summary["notes"]["fr32"]
    assert note == long_note[: len(note)]
    assert len(note) < len(long_note)
    assert len(note) == len(summary["notes"]["fr31"]), "cut to the same length as FR-31's"


def test_run_clip_counts_only_the_frames_fr32_measured(paths, pose_chain) -> None:
    pose_chain.pose_needed = POSE_FRAMES
    pose_chain.pose = pose_result("one of two", frames=POSE_FRAMES[-1:])
    summary, _ = run_full(paths, pose_chain, attack_result(True, "found"))
    assert summary["posed_frames"] == 1
    assert summary["status"] == "ok"


NO_CONTACT_REASON = "no set contact: FR-30 has not run, found no setter contact or could not decide"


def unresolved_pose(*notes: str) -> Any:
    from src.detect.pose import PoseResult

    return PoseResult(is_resolved=False, notes=tuple(notes))


def test_with_no_frame_to_measure_no_pose_model_is_loaded_and_nothing_is_posed(
    paths, pose_chain
) -> None:
    """No set contact means FR-32 names no frame; loading a model for it would be wasted.

    FR-32 is still asked to measure, with no images and no finder, so its
    reason reaches the summary.
    """
    pose_chain.pose_needed = ()
    pose_chain.pose = unresolved_pose(NO_CONTACT_REASON)
    summary, dataset = run_full(paths, pose_chain, attack_result(True, "found"))
    assert pose_chain.pose_models == []
    [(_, images, finder)] = pose_chain.pose_measures
    assert (images, finder) == ({}, None)
    assert summary["posed_frames"] == 0
    assert summary["status"] == "ok"
    assert all(o.keypoints is None for o in dataset.observations)


def test_fr32_s_unresolved_reason_reaches_the_summary_when_nothing_is_needed(
    paths, pose_chain
) -> None:
    pose_chain.pose_needed = ()
    pose_chain.pose = unresolved_pose(NO_CONTACT_REASON, "second")
    summary, _ = run_full(paths, pose_chain, attack_result(True, "found"))
    assert summary["notes"]["fr32"] == NO_CONTACT_REASON


def test_the_real_fr32_s_reason_reaches_the_summary_with_no_set_contact(
    paths, pose_chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the real stage, not the stand-in: FR-30 found no contact here."""
    import src.detect.pose
    import src.setcontact.detector
    from src.detect.pose import (
        CONFIG_KEY_MIN_CONFIDENCE as POSE_KEY_MIN_CONFIDENCE,
        CONFIG_KEY_MIN_OVERLAP,
        CONFIG_KEY_WINDOW,
    )

    monkeypatch.setattr(src.detect.pose, "SetterPose", REAL_SETTER_POSE)
    monkeypatch.setattr(
        src.setcontact.detector, "apply_set_contact",
        lambda dataset, result: dataclasses.replace(dataset, set_contact=None, setter_touched=False),
    )
    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    pose_chain.attack = attack_result(True, "found")
    config = scan_config(**{
        CONFIG_KEY_WINDOW: 1.0, POSE_KEY_MIN_CONFIDENCE: 0.1, CONFIG_KEY_MIN_OVERLAP: 0.5,
    })
    summary = run_corpus.run_clip(row, config, "print", False)
    assert summary["notes"]["fr32"] == NO_CONTACT_REASON
    assert summary["posed_frames"] == 0
    assert pose_chain.pose_models == []


@pytest.mark.parametrize("failing", [1, len(POSE_FRAMES)], ids=["some", "all"])
def test_frames_that_do_not_decode_leave_the_pose_unresolved_with_a_note(
    paths, pose_chain, failing: int
) -> None:
    """Footage, not wiring: the clip finishes, nothing is measured and the note counts."""
    pose_chain.pose_needed = POSE_FRAMES
    pose_chain.undecodable = set(POSE_FRAMES[:failing])
    pose_chain.pose = pose_result("should not be used")
    summary, dataset = run_full(paths, pose_chain, attack_result(True, "found"))
    assert summary["status"] == "ok"
    assert summary["posed_frames"] == 0
    assert summary["notes"]["fr32"] == (
        f"{failing} of the {len(POSE_FRAMES)} frames FR-32 needs did not decode"
    )
    assert pose_chain.pose_measures == [], "measured on part of its window is a claim nobody checked"
    assert pose_chain.pose_models == []
    assert all(o.keypoints is None for o in dataset.observations), "stale keypoints are cleared"


def test_run_clip_does_not_run_fr32_when_the_near_team_serves(paths, pose_chain) -> None:
    from src.dataset.schema import CourtSide

    pose_chain.serve = serve_result(CourtSide.NEAR, False, NEAR_SERVE_REASON)
    summary, _ = run_full(paths, pose_chain, attack_result(True, "found"))
    assert "FR-32" not in pose_chain.order
    assert "posed_frames" not in summary


# -- the pose model is loaded once per run and confidence --


@pytest.fixture(name="pose_models")
def pose_models_fixture(yolo_module, monkeypatch: pytest.MonkeyPatch) -> list:
    """``YoloPose`` replaced by a recorder, and the tool's model cache emptied."""
    built: list = []

    class Recorded:
        def __init__(self, confidence: float, **kwargs: Any) -> None:
            built.append(confidence)
            self.confidence = confidence

    monkeypatch.setattr(yolo_module, "YoloPose", Recorded)
    monkeypatch.setattr(run_corpus, "_POSE_MODELS", {})
    return built


def test_the_pose_model_is_built_once_for_the_same_confidence(pose_models) -> None:
    first = run_corpus.pose_model(0.1)
    assert run_corpus.pose_model(0.1) is first
    assert pose_models == [0.1]


def test_another_confidence_gets_its_own_pose_model(pose_models) -> None:
    low = run_corpus.pose_model(0.1)
    high = run_corpus.pose_model(0.4)
    assert low is not high
    assert (low.confidence, high.confidence) == (0.1, 0.4)
    assert pose_models == [0.1, 0.4]


# -- the table --


def test_the_table_holds_the_posed_frames(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "ok", "fps": FPS, "posed_frames": 27}
    run_main(paths)
    [row] = table_rows(paths)
    assert row["posed_frames"] == "27"


def test_the_table_leaves_posed_frames_empty_for_a_clip_that_stopped_before_fr32(
    paths, runs
) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "no calibration: missing", "fps": FPS}
    run_main(paths)
    [row] = table_rows(paths)
    assert row["posed_frames"] == ""


# -- FR-33 in the chain --------------------------------------------------------
# run_clip runs FR-33 after FR-32 on the dataset FR-32 wrote, with the run's
# config and court, and records net_distance, lateral_position, shoulder_angle,
# shoulder_consistency and shoulder_frames in the summary and an fr33 note.
# The features go to the summary and the table, never into the dataset file.


def _real_feature_extractor() -> type:
    from src.features.extractor import FeatureExtractor

    return FeatureExtractor


REAL_FEATURE_EXTRACTOR = _real_feature_extractor()
"""FR-33's own class, kept before any fixture replaces it."""


def feature_result(**values: Any) -> Any:
    from src.features.extractor import FeatureResult

    fields = {"is_resolved": True, "notes": ("features measured",), "setter_track": SETTER_TRACK}
    fields.update(values)
    return FeatureResult(**fields)


def test_run_clip_runs_fr33_after_fr32_on_the_dataset_fr32_wrote(paths, pose_chain) -> None:
    pose_chain.pose_needed = POSE_FRAMES
    pose_chain.pose = pose_result("posed")
    run_full(paths, pose_chain, attack_result(True, "found"))
    assert pose_chain.order[-2:] == ["FR-32", "FR-33"]
    setter = [o for o in pose_chain.featured.observations if o.track_id == SETTER_TRACK]
    assert {o.frame_index: o.keypoints for o in setter} == {
        frame: body_points(frame) for frame in POSE_FRAMES
    }


def test_run_clip_builds_fr33_with_the_run_s_config_and_fr31_s_court(paths, full_chain) -> None:
    config = scan_config()
    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    full_chain.attack = attack_result(True, "found")
    run_corpus.run_clip(row, config, "print", False)
    built_config, court = full_chain.features_built
    assert built_config is config
    assert court is full_chain.attack_built[1]


def test_run_clip_records_the_features_rounded_in_the_summary(paths, full_chain) -> None:
    full_chain.features = feature_result(
        net_distance=1.23456, shoulder_angle=-12.3456, shoulder_consistency=0.98765,
        shoulder_frames=7, shoulder_cos2=0.1, shoulder_sin2=0.2,
    )
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert summary["status"] == "ok"
    assert (
        summary["net_distance"], summary["shoulder_angle"],
        summary["shoulder_consistency"], summary["shoulder_frames"],
    ) == (1.235, -12.35, 0.988, 7)
    assert summary["notes"]["fr33"] == "features measured"
    on_disk = json.loads((paths.derived / "m/rally_0001" / "summary.json").read_text())
    assert on_disk == summary


def test_run_clip_records_the_lateral_position_rounded_to_millimetres(paths, full_chain) -> None:
    full_chain.features = feature_result(net_distance=1.0, lateral_position=4.56789)
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert summary["lateral_position"] == 4.568
    on_disk = json.loads((paths.derived / "m/rally_0001" / "summary.json").read_text())
    assert on_disk["lateral_position"] == 4.568


def test_run_clip_keeps_a_negative_lateral_position(paths, full_chain) -> None:
    """Past the team's left sideline is negative; the runner does not clamp it."""
    full_chain.features = feature_result(net_distance=1.0, lateral_position=-0.4321)
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert summary["lateral_position"] == -0.432


def test_run_clip_records_an_unmeasured_lateral_position_as_none(paths, full_chain) -> None:
    full_chain.features = feature_result(is_resolved=False, notes=("no set contact",))
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert "lateral_position" in summary
    assert summary["lateral_position"] is None


def test_run_clip_records_unmeasured_features_as_empty(paths, full_chain) -> None:
    full_chain.features = feature_result(
        is_resolved=False, notes=("no set contact",), shoulder_frames=2,
    )
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert summary["status"] == "ok", "features not measured are a finding, not a failed clip"
    assert (
        summary["net_distance"], summary["shoulder_angle"],
        summary["shoulder_consistency"], summary["shoulder_frames"],
    ) == (None, None, None, 2)
    assert summary["notes"]["fr33"] == "no set contact"


def test_run_clip_records_a_consistency_even_when_no_angle_was_kept(paths, full_chain) -> None:
    full_chain.features = feature_result(shoulder_consistency=0.41234, shoulder_frames=3)
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert (summary["shoulder_angle"], summary["shoulder_consistency"]) == (None, 0.412)


def test_run_clip_records_an_empty_fr33_note_when_there_is_none(paths, full_chain) -> None:
    full_chain.features = feature_result(notes=())
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert summary["notes"]["fr33"] == ""


def test_run_clip_cuts_fr33_s_note_as_it_cuts_the_others(paths, full_chain) -> None:
    long_note = "f" * 1000
    full_chain.features = feature_result(notes=(long_note, "second"))
    summary, _ = run_full(paths, full_chain, attack_result(True, "z" * 1000))
    note = summary["notes"]["fr33"]
    assert note == long_note[: len(note)]
    assert len(note) < len(long_note)
    assert len(note) == len(summary["notes"]["fr31"]), "cut to the same length as FR-31's"


def test_the_features_are_not_written_into_the_dataset_file(paths, full_chain) -> None:
    full_chain.features = feature_result(notes=("none",), is_resolved=False)
    _, unmeasured = run_full(paths, full_chain, attack_result(True, "found"))
    full_chain.features = feature_result(
        net_distance=1.5, shoulder_angle=20.0, shoulder_consistency=0.9, shoulder_frames=8,
    )
    _, measured = run_full(paths, full_chain, attack_result(True, "found"))
    assert measured.to_dict() == unmeasured.to_dict()


def test_run_clip_does_not_run_fr33_when_the_near_team_serves(paths, full_chain) -> None:
    from src.dataset.schema import CourtSide

    full_chain.serve = serve_result(CourtSide.NEAR, False, NEAR_SERVE_REASON)
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert "FR-33" not in full_chain.order
    for key in (
        "net_distance", "lateral_position", "shoulder_angle", "shoulder_consistency",
        "shoulder_frames",
    ):
        assert key not in summary


def test_the_real_fr33_s_reason_reaches_the_summary_with_no_set_contact(
    paths, full_chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the real stage, not the stand-in, built from the run's config."""
    import src.features.extractor
    import src.setcontact.detector
    from src.features.extractor import (
        CONFIG_KEY_DISTANCE_END,
        CONFIG_KEY_DISTANCE_START,
        CONFIG_KEY_EARLY_START,
        CONFIG_KEY_MIN_CONFIDENCE as FEATURE_KEY_MIN_CONFIDENCE,
        CONFIG_KEY_MIN_CONSISTENCY,
        CONFIG_KEY_MIN_DISTANCE_FRAMES,
        CONFIG_KEY_MIN_SHOULDER_FRAMES,
        CONFIG_KEY_MIN_SPAN,
        CONFIG_KEY_SHOULDER_END,
        CONFIG_KEY_SHOULDER_WINDOW,
    )

    monkeypatch.setattr(src.features.extractor, "FeatureExtractor", REAL_FEATURE_EXTRACTOR)
    monkeypatch.setattr(
        src.setcontact.detector, "apply_set_contact",
        lambda dataset, result: dataclasses.replace(dataset, set_contact=None, setter_touched=False),
    )
    row = clip_row("m/rally_0001")
    write_raw(paths, row, raw_cache(row))
    full_chain.attack = attack_result(True, "found")
    config = scan_config(**{
        CONFIG_KEY_DISTANCE_START: 0.5, CONFIG_KEY_DISTANCE_END: 0.3,
        CONFIG_KEY_EARLY_START: 1.0, CONFIG_KEY_MIN_DISTANCE_FRAMES: 3, CONFIG_KEY_SHOULDER_END: 0.1,
        CONFIG_KEY_SHOULDER_WINDOW: 0.25, FEATURE_KEY_MIN_CONFIDENCE: 0.5,
        CONFIG_KEY_MIN_SPAN: 0.25, CONFIG_KEY_MIN_SHOULDER_FRAMES: 3,
        CONFIG_KEY_MIN_CONSISTENCY: 0.6,
    })
    summary = run_corpus.run_clip(row, config, "print", False)
    assert summary["notes"]["fr33"] == NO_CONTACT_REASON
    assert (summary["net_distance"], summary["shoulder_angle"], summary["shoulder_frames"]) == (
        None, None, 0,
    )
    assert summary["lateral_position"] is None
    assert summary["position_window"] is None


FEATURE_COLUMNS = [
    "net_distance", "lateral_position", "shoulder_angle", "shoulder_consistency", "shoulder_frames",
]
WINDOW_COLUMNS = ["position_window", "setter_named_by_ball"]
"""After the features, before the labels: which window the position came from,
and whether FR-30's ball named the setter."""


def test_the_table_holds_the_features(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {
        "status": "ok", "fps": FPS, "posed_frames": 27, "net_distance": 1.235,
        "lateral_position": 4.568, "shoulder_angle": -12.35, "shoulder_consistency": 0.988,
        "shoulder_frames": 7,
    }
    run_main(paths)
    [row] = table_rows(paths)
    assert [row[column] for column in FEATURE_COLUMNS] == ["1.235", "4.568", "-12.35", "0.988", "7"]


def test_the_lateral_position_column_follows_net_distance(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "ok", "fps": FPS}
    run_main(paths)
    with (paths.derived / "corpus_run.csv").open() as handle:
        header = next(csv.reader(handle))
    assert header.index("lateral_position") == header.index("net_distance") + 1
    assert header.count("lateral_position") == 1


def test_a_measured_distance_with_no_lateral_position_leaves_its_cell_empty(paths, runs) -> None:
    """A summary written before the column existed holds no lateral_position."""
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {
        "status": "ok", "fps": FPS, "net_distance": 1.235, "shoulder_angle": -12.35,
    }
    run_main(paths)
    [row] = table_rows(paths)
    assert (row["net_distance"], row["lateral_position"], row["shoulder_angle"]) == (
        "1.235", "", "-12.35",
    )


def test_the_feature_columns_follow_posed_frames_and_precede_the_labels(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "ok", "fps": FPS}
    run_main(paths)
    with (paths.derived / "corpus_run.csv").open() as handle:
        header = next(csv.reader(handle))
    start = header.index("posed_frames") + 1
    assert header[start : start + len(FEATURE_COLUMNS)] == FEATURE_COLUMNS
    after = start + len(FEATURE_COLUMNS)
    assert header[after : after + len(WINDOW_COLUMNS)] == WINDOW_COLUMNS
    assert header[after + len(WINDOW_COLUMNS)] == "label_set_time_s"


def test_the_table_leaves_the_features_empty_for_a_clip_that_stopped_before_fr33(
    paths, runs
) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "no calibration: missing", "fps": FPS}
    run_main(paths)
    [row] = table_rows(paths)
    assert [row[column] for column in FEATURE_COLUMNS] == [""] * len(FEATURE_COLUMNS)


# -- the position window and the ball-named setter -----------------------------


@pytest.mark.parametrize("window", ["regular", "early", None])
def test_run_clip_records_fr33_s_position_window(paths, full_chain, window) -> None:
    full_chain.features = feature_result(
        net_distance=None if window is None else 1.0, position_window=window,
    )
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert "position_window" in summary
    assert summary["position_window"] == window
    on_disk = json.loads((paths.derived / "m/rally_0001" / "summary.json").read_text())
    assert on_disk["position_window"] == window


def test_run_clip_does_not_record_a_position_window_when_fr33_does_not_run(
    paths, full_chain
) -> None:
    from src.dataset.schema import CourtSide

    full_chain.serve = serve_result(CourtSide.NEAR, False, NEAR_SERVE_REASON)
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert "position_window" not in summary


@pytest.mark.parametrize("window", ["regular", "early"])
def test_the_table_holds_the_position_window(paths, runs, window: str) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {
        "status": "ok", "fps": FPS, "net_distance": 1.235, "position_window": window,
    }
    run_main(paths)
    [row] = table_rows(paths)
    assert row["position_window"] == window


def test_the_table_leaves_the_position_window_empty_with_no_position(paths, runs) -> None:
    """A summary from before the column, or with no position: an empty cell."""
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {"status": "ok", "fps": FPS, "position_window": None}
    run_main(paths)
    [row] = table_rows(paths)
    assert row["position_window"] == ""


def test_the_table_marks_a_setter_named_by_the_ball(paths, runs) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {
        "status": "ok", "fps": FPS, "setter_track": NAMED_TRACK, "setter_touched": True,
        "setter_named_by_ball": True,
    }
    run_main(paths)
    [row] = table_rows(paths)
    assert row["setter_named_by_ball"] == "True"
    assert row["setter_track"] == str(NAMED_TRACK)


@pytest.mark.parametrize("touched", [True, False, None], ids=["set", "no-setter-contact", "unresolved"])
def test_the_table_says_false_when_fr30_ran_and_the_ball_named_nobody(
    paths, runs, touched
) -> None:
    """FR-30 ran (the summary holds setter_touched, whatever its value) and named
    nobody from the ball: False, not empty."""
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = {
        "status": "ok", "fps": FPS, "setter_track": 11, "setter_touched": touched,
    }
    run_main(paths)
    [row] = table_rows(paths)
    assert row["setter_named_by_ball"] == "False"


@pytest.mark.parametrize(
    "summary",
    [
        {"status": "no calibration: missing", "fps": FPS},
        {"status": "ok", "fps": FPS, "setter_track": 11, "serve_contact": 131},
    ],
    ids=["no-calibration", "stopped-before-fr30"],
)
def test_the_table_leaves_the_ball_named_cell_empty_when_fr30_did_not_run(
    paths, runs, summary
) -> None:
    write_corpus(paths.corpus, [clip_row("m/rally_0001")])
    runs.answers["m/rally_0001"] = summary
    run_main(paths)
    [row] = table_rows(paths)
    assert row["setter_named_by_ball"] == ""


def test_run_clip_records_setter_touched_so_the_table_can_tell_fr30_ran(paths, full_chain) -> None:
    """The table keys the cell on setter_touched being in the summary; the chain
    must put it there whenever FR-30 runs, even when it touched nothing."""
    full_chain.contact = types.SimpleNamespace(
        set_contact=None, setter_touched=False, notes=(FR30_NOTE,),
        setter_track=None, named_by_ball=False,
    )
    summary, _ = run_full(paths, full_chain, attack_result(True, "found"))
    assert "setter_touched" in summary
    assert summary["setter_touched"] is False
    assert "setter_named_by_ball" not in summary
