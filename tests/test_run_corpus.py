"""
Tests for ``tools/run_corpus.py``, the tool that runs the pipeline over the corpus.

What can be checked with no video, no YOLO and no OpenCV (NFR-R8) is the tool's
own logic, not the stages it composes: the cached detector FR-2 is handed, the
detection wrapper FR-5 reads, the config fingerprint, which clips ``main``
chooses and what it writes, and when ``run_clip`` skips work it has already done.

Every path the tool writes to is moved under ``tmp_path``. ``scan`` (cv2 and
YOLO), ``stills`` (cv2) and FR-4's class, the first stage after the cache, are
replaced by stand-ins that either return a value or raise ``Reached``, which is how a test proves a step was or was not taken.
``run_clip`` is replaced in the ``main`` tests, so no stage runs there at all.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import types
from pathlib import Path
from typing import Any, Optional

import pytest

from src.dataset.schema import Point, Rect
from src.detect.ball import CONFIG_KEY_MAX_SPEED, CONFIG_KEY_MIN_CONFIDENCE
from tools import run_corpus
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


def scan_config(**changes: object) -> StubConfig:
    return StubConfig({**SCAN_VALUES, **changes})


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
    config.write_text("ball:\n  min_confidence: 0.05\n")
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
        "width": 1280,
        "height": 720,
        "decoded_last": int(row["last_frame"]),
        "people": {},
        "balls": {},
    }
    raw.update(changes)
    return raw


@pytest.fixture(name="stages")
def stages_fixture(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Replace ``scan`` and ``stills`` so neither cv2 nor YOLO is touched.

    ``scan`` raises ``Reached("scan")`` unless ``state.scan_result`` is set.
    The chain after the cache starts by building FR-4, so FR-4's class is
    replaced by one raising ``Reached("chain")``, and ``stills`` raises the
    same: either way a test sees the run got past the cache and no further.
    """
    state = types.SimpleNamespace(scans=[], scan_result=None)

    def fake_scan(clip_path: Path, first: int, last: int, config: Any) -> dict:
        state.scans.append((clip_path, first, last, config))
        if state.scan_result is None:
            raise Reached("scan")
        return dict(state.scan_result)

    def fake_stills(clip_path: Path, frames: Any) -> list:
        raise Reached("chain")

    class StoppingCourtDetector:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise Reached("chain")

    import src.court.detector

    monkeypatch.setattr(run_corpus, "scan", fake_scan)
    monkeypatch.setattr(run_corpus, "stills", fake_stills)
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


# -- 8. finish ---------------------------------------------------------------


def test_finish_writes_the_summary_it_returns_with_its_run_time(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    summary = run_corpus.finish({"clip_id": "m/rally_0001", "status": "ok"}, path, started=0.0)
    assert json.loads(path.read_text()) == summary
    assert summary["status"] == "ok"
    assert summary["seconds"] > 0
