"""Tests for the dataset schema, reader and writer.
 
These run with no video, no model weights and no other pipeline stage
(NFR-R8). Every fixture is built by hand in this file.
"""
 
from __future__ import annotations
 
import json
import re
from pathlib import Path
 
import pytest
 
from src.dataset.io import (
    MalformedDatasetError,
    UnsupportedSchemaVersionError,
    describe,
    read_dataset,
    write_dataset,
)
from src.dataset.schema import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    CameraModel,
    CourtLineSegment,
    Calibration,
    ClipMetadata,
    CourtSide,
    Dataset,
    Frame,
    Player,
    PlayerObservation,
    PlayerRole,
    Point,
    Rect,
    Size,
    Team,
)

FIXTURE_DATA = Path(__file__).resolve().parent / "fixtures" / "data"
 
 
def build_dataset() -> Dataset:
    """Build a small but complete dataset covering every record type."""
    return Dataset(
        clip=ClipMetadata(
            id="match01_rally0007",
            source_file="match01.mp4",
            duration=12.0,
            frame_rate=60.0,
            resolution=Size(width=2898, height=1870),
        ),
        calibration=Calibration(
            transform=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            court_lines=[
                CourtLineSegment(
                    line="NEAR_BASELINE", start=Point(0.0, 0.0), end=Point(100.0, 0.0)
                )
            ],
            confidence=0.82,
            camera_model=CameraModel(a=12.0, b=-340.0, c=4.5, max_residual=1.08),
            missing_lines=["FAR_ATTACK_LINE"],
        ),
        frames=[
            Frame(index=0, timestamp=0.0, ball_position=Point(12.5, 40.0)),
            Frame(index=1, timestamp=1 / 60, ball_position=None),
        ],
        observations=[
            PlayerObservation(
                frame_index=0,
                track_id=3,
                bounding_box=Rect(x=100.0, y=200.0, width=40.0, height=90.0),
                court_position=Point(4.5, 6.0),
            ),
            PlayerObservation(
                frame_index=1,
                track_id=3,
                bounding_box=Rect(x=104.0, y=202.0, width=40.0, height=90.0),
                court_position=Point(4.6, 6.1),
            ),
            PlayerObservation(
                frame_index=0,
                track_id=7,
                bounding_box=Rect(x=800.0, y=210.0, width=38.0, height=88.0),
                court_position=Point(3.0, 12.5),
            ),
        ],
        players=[
            Player(track_id=3, team=CourtSide.NEAR, role=PlayerRole.SETTER),
            Player(track_id=7, team=CourtSide.FAR, role=PlayerRole.OTHER),
            Player(track_id=9, team=None, role=None),
        ],
        teams=[
            Team(side=CourtSide.NEAR, is_analysed=True),
            Team(side=CourtSide.FAR, is_analysed=False),
        ],
    )
 
 
def test_round_trip_preserves_every_field(tmp_path: Path) -> None:
    """Writing a dataset and reading it back returns an equal dataset."""
    original = build_dataset()
    path = write_dataset(original, tmp_path / "clip.json")
 
    restored = read_dataset(path)
 
    assert restored == original
 
 
def test_written_file_declares_current_schema_version(tmp_path: Path) -> None:
    """The version field is present on disk and matches the module constant."""
    path = write_dataset(build_dataset(), tmp_path / "clip.json")
 
    raw = json.loads(path.read_text(encoding="utf-8"))
 
    assert raw["schemaVersion"] == SCHEMA_VERSION
 
 
def test_nullable_fields_survive_the_round_trip(tmp_path: Path) -> None:
    """Absent ball positions, teams and roles come back as None, not as defaults."""
    path = write_dataset(build_dataset(), tmp_path / "clip.json")
 
    restored = read_dataset(path)
 
    assert restored.frames[1].ball_position is None
    unassigned = next(
        player for player in restored.players if player.track_id == 9
    )
    assert unassigned.team is None
    assert unassigned.role is None
 
 
def test_reader_refuses_an_unknown_schema_version(tmp_path: Path) -> None:
    """A file from a future schema is refused rather than misread."""
    path = tmp_path / "future.json"
    payload = build_dataset().to_dict()
    payload["schemaVersion"] = "9.9.9"
    path.write_text(json.dumps(payload), encoding="utf-8")
 
    with pytest.raises(UnsupportedSchemaVersionError) as error:
        read_dataset(path)
 
    assert "9.9.9" in str(error.value)
 
 
def test_reader_refuses_a_file_with_no_version(tmp_path: Path) -> None:
    """A file without a version field is malformed, not assumed to be current."""
    path = tmp_path / "unversioned.json"
    payload = build_dataset().to_dict()
    del payload["schemaVersion"]
    path.write_text(json.dumps(payload), encoding="utf-8")
 
    with pytest.raises(MalformedDatasetError):
        read_dataset(path)
 
 
def test_reader_rejects_invalid_json(tmp_path: Path) -> None:
    """A file that is not JSON raises a dataset error, not a JSON error."""
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
 
    with pytest.raises(MalformedDatasetError):
        read_dataset(path)
 
 
def test_reader_rejects_a_file_missing_a_required_field(tmp_path: Path) -> None:
    """A file with the right version but the wrong shape is refused."""
    path = tmp_path / "incomplete.json"
    payload = build_dataset().to_dict()
    del payload["clip"]["frameRate"]
    path.write_text(json.dumps(payload), encoding="utf-8")
 
    with pytest.raises(MalformedDatasetError):
        read_dataset(path)
 
 
def test_writer_creates_missing_directories(tmp_path: Path) -> None:
    """Writing into a path whose parent does not exist creates the parent."""
    path = write_dataset(build_dataset(), tmp_path / "nested" / "deeper" / "clip.json")
 
    assert path.exists()
 
 
def test_analysed_team_returns_the_flagged_team() -> None:
    """Exactly one team is flagged and it is the one returned."""
    dataset = build_dataset()
 
    analysed = dataset.analysed_team()
 
    assert analysed is not None
    assert analysed.side is CourtSide.NEAR
 
 
def test_analysed_team_returns_none_when_nothing_is_flagged() -> None:
    """A dataset with no analysed team reports None rather than guessing."""
    dataset = build_dataset()
    dataset.teams = [
        Team(side=CourtSide.NEAR, is_analysed=False),
        Team(side=CourtSide.FAR, is_analysed=False),
    ]
 
    assert dataset.analysed_team() is None
 
 
def test_observations_for_track_filters_and_orders() -> None:
    """Observations come back for one track only, in frame order."""
    dataset = build_dataset()
 
    observations = dataset.observations_for_track(3)
 
    assert [item.frame_index for item in observations] == [0, 1]
    assert all(item.track_id == 3 for item in observations)
 
 
def test_describe_summarises_without_reading_the_file_again() -> None:
    """The summary counts records and reports the analysed side."""
    summary = describe(build_dataset())
 
    assert summary["frames"] == 2
    assert summary["observations"] == 3
    assert summary["players"] == 3
    assert summary["analysedSide"] == "NEAR"
    assert summary["framesWithBall"] == 1
 
# -- error messages -----------------------------------------------------------
# Regression: the schema-version message was built in DatasetError.__init__, so
# every malformed-file error claimed the file declared a bad version. The three
# MalformedDatasetError tests above assert the type only, which is why the bug
# passed them.


def test_malformed_error_reports_its_own_message():
    assert str(MalformedDatasetError("file is not valid JSON")) == (
        "file is not valid JSON"
    )


def test_malformed_error_does_not_mention_schema_versions():
    assert "schema version" not in str(MalformedDatasetError("missing field 'clip'"))


def test_unsupported_version_error_names_the_version_and_the_supported_set():
    message = str(UnsupportedSchemaVersionError("9.9.9"))
    assert "9.9.9" in message
    assert "0.2.0" in message


def test_unsupported_version_error_keeps_the_found_version():
    assert UnsupportedSchemaVersionError("9.9.9").found == "9.9.9"


def test_the_two_dataset_errors_do_not_share_a_message():
    assert str(MalformedDatasetError("x")) != str(UnsupportedSchemaVersionError("x"))


# -- schema 0.3.0 -------------------------------------------------------------
# Two optional additions: Dataset.serve_contact (JSON serveContact) and a
# PlayerObservation.track_id that may be None. The bump is the first
# backward-compatible one, so 0.2.0 must still read.

PREVIOUS_VERSION = "0.2.0"
"""The version 0.3.0 claims to read unchanged. Named, not derived: the claim is
about this specific version, and deriving it from the supported set would make
the test agree with whatever the set says."""

DROPPED_VERSION = "0.1.0"
"""Dropped at the 0.2.0 bump because ``courtLines`` changed shape."""


def as_previous_version(dataset: Dataset) -> dict:
    """The dataset as a 0.2.0 writer would have put it on disk: no serveContact."""
    payload = dataset.to_dict()
    payload["schemaVersion"] = PREVIOUS_VERSION
    del payload["serveContact"]
    return payload


def write_payload(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def untracked(frame: int) -> PlayerObservation:
    return PlayerObservation(
        frame_index=frame,
        track_id=None,
        bounding_box=Rect(x=500.0, y=300.0, width=40.0, height=90.0),
        court_position=Point(2.0, 14.0),
    )


def test_the_current_version_is_one_the_reader_supports() -> None:
    assert SCHEMA_VERSION in SUPPORTED_SCHEMA_VERSIONS


def test_the_previous_version_is_still_supported() -> None:
    assert PREVIOUS_VERSION in SUPPORTED_SCHEMA_VERSIONS
    assert PREVIOUS_VERSION != SCHEMA_VERSION


def test_the_dropped_version_is_still_refused_by_name(tmp_path: Path) -> None:
    payload = build_dataset().to_dict()
    payload["schemaVersion"] = DROPPED_VERSION
    path = write_payload(tmp_path / "old.json", payload)
    with pytest.raises(UnsupportedSchemaVersionError, match=re.escape(DROPPED_VERSION)):
        read_dataset(path)


def test_the_version_error_lists_both_supported_versions() -> None:
    message = str(UnsupportedSchemaVersionError("9.9.9"))
    assert PREVIOUS_VERSION in message
    assert SCHEMA_VERSION in message


def test_a_previous_version_file_reads_with_no_serve_contact_and_every_track_set(
    tmp_path: Path,
) -> None:
    path = write_payload(tmp_path / "old.json", as_previous_version(build_dataset()))
    restored = read_dataset(path)
    assert restored.serve_contact is None
    assert all(o.track_id is not None for o in restored.observations)
    assert restored.observations == build_dataset().observations


@pytest.mark.parametrize("slot", range(1, 7))
def test_a_committed_previous_version_fixture_file_still_reads(
    tmp_path: Path, slot: int
) -> None:
    """The fixture files as they were committed, rewritten to 0.2.0 on disk.

    The working-copy fixtures were regenerated at 0.3.0, so the 0.2.0 shape is
    reproduced from them by removing the one key 0.2.0 did not have.
    """
    source = FIXTURE_DATA / f"serve_receive_5_1_setter_slot_{slot}.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["schemaVersion"] = PREVIOUS_VERSION
    payload.pop("serveContact", None)
    restored = read_dataset(write_payload(tmp_path / "old.json", payload))
    assert restored.serve_contact is None
    assert restored.observations
    assert all(o.track_id is not None for o in restored.observations)


def test_a_previous_version_file_written_back_is_a_current_version_file(
    tmp_path: Path,
) -> None:
    path = write_payload(tmp_path / "old.json", as_previous_version(build_dataset()))
    rewritten = write_dataset(read_dataset(path), tmp_path / "new.json")
    raw = json.loads(rewritten.read_text(encoding="utf-8"))
    assert raw["schemaVersion"] == SCHEMA_VERSION


def test_the_serve_contact_survives_the_round_trip(tmp_path: Path) -> None:
    dataset = build_dataset()
    dataset.serve_contact = 1
    restored = read_dataset(write_dataset(dataset, tmp_path / "clip.json"))
    assert restored.serve_contact == 1
    assert restored == dataset


def test_the_serve_contact_is_written_as_serve_contact_in_camel_case(tmp_path: Path) -> None:
    dataset = build_dataset()
    dataset.serve_contact = 1
    raw = json.loads(write_dataset(dataset, tmp_path / "clip.json").read_text(encoding="utf-8"))
    assert raw["serveContact"] == 1
    assert "serve_contact" not in raw


def test_an_unset_serve_contact_is_written_as_null_not_left_out(tmp_path: Path) -> None:
    """``None`` means FR-29 has not run or could not decide; the key still says so."""
    raw = json.loads(write_dataset(build_dataset(), tmp_path / "clip.json").read_text(encoding="utf-8"))
    assert "serveContact" in raw
    assert raw["serveContact"] is None
    assert read_dataset(tmp_path / "clip.json").serve_contact is None


def test_a_new_dataset_has_no_serve_contact_until_the_stage_runs() -> None:
    assert build_dataset().serve_contact is None


def test_an_untracked_observation_survives_the_round_trip(tmp_path: Path) -> None:
    dataset = build_dataset()
    dataset.observations.append(untracked(0))
    path = write_dataset(dataset, tmp_path / "clip.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["observations"][-1]["trackId"] is None
    restored = read_dataset(path)
    assert restored.observations[-1].track_id is None
    assert restored == dataset


def test_reading_keeps_the_version_the_file_declared(tmp_path: Path) -> None:
    path = write_payload(tmp_path / "old.json", as_previous_version(build_dataset()))
    assert read_dataset(path).schema_version == PREVIOUS_VERSION


def test_a_dataset_from_any_version_is_written_as_the_current_one(tmp_path: Path) -> None:
    """The shape written is always the current one, so the label must be too."""
    dataset = build_dataset()
    dataset.schema_version = PREVIOUS_VERSION
    raw = json.loads(write_dataset(dataset, tmp_path / "clip.json").read_text(encoding="utf-8"))
    assert raw["schemaVersion"] == SCHEMA_VERSION
    assert "serveContact" in raw


@pytest.mark.parametrize("version", (PREVIOUS_VERSION, SCHEMA_VERSION))
def test_an_observation_with_no_track_id_key_is_malformed(tmp_path: Path, version: str) -> None:
    """Missing is not the same as untracked: only an explicit null means FR-5 has not run."""
    payload = build_dataset().to_dict()
    payload["schemaVersion"] = version
    del payload["observations"][0]["trackId"]
    path = write_payload(tmp_path / "clip.json", payload)
    with pytest.raises(MalformedDatasetError, match="trackId"):
        read_dataset(path)


def test_a_null_track_id_reads_as_untracked(tmp_path: Path) -> None:
    payload = build_dataset().to_dict()
    payload["observations"][0]["trackId"] = None
    restored = read_dataset(write_payload(tmp_path / "clip.json", payload))
    assert restored.observations[0].track_id is None
    assert restored.observations[1].track_id is not None


def test_describe_reports_the_serve_contact() -> None:
    dataset = build_dataset()
    assert describe(dataset)["serveContact"] is None
    dataset.serve_contact = 1
    assert describe(dataset)["serveContact"] == 1


# -- schema 0.4.0 -------------------------------------------------------------
# Two optional additions: Dataset.set_contact (JSON setContact, a frame index or
# null) and Dataset.setter_touched (JSON setterTouched, true, false or null).
# Backward compatible, so 0.2.0 and 0.3.0 must still read, with both absent.

CURRENT_VERSION = "0.4.0"
"""Named, not read from SCHEMA_VERSION: the test is that the bump happened."""

READ_VERSIONS = ("0.2.0", "0.3.0", "0.4.0")
"""Every version 0.4.0 claims to read."""

OLDER_VERSIONS = ("0.2.0", "0.3.0")


def as_older_version(dataset: Dataset, version: str) -> dict:
    """The dataset as a writer of ``version`` put it on disk: no set fields."""
    payload = dataset.to_dict()
    payload["schemaVersion"] = version
    del payload["setContact"]
    del payload["setterTouched"]
    if version == PREVIOUS_VERSION:
        del payload["serveContact"]
    return payload


def test_the_current_schema_version_is_0_4_0() -> None:
    assert SCHEMA_VERSION == CURRENT_VERSION


def test_exactly_the_three_read_versions_are_supported() -> None:
    assert SUPPORTED_SCHEMA_VERSIONS == frozenset(READ_VERSIONS)


def test_the_version_error_lists_all_three_supported_versions() -> None:
    message = str(UnsupportedSchemaVersionError("9.9.9"))
    for version in READ_VERSIONS:
        assert version in message


@pytest.mark.parametrize("version", OLDER_VERSIONS)
def test_an_older_file_reads_with_no_set_contact_and_no_verdict(
    tmp_path: Path, version: str
) -> None:
    path = write_payload(tmp_path / "old.json", as_older_version(build_dataset(), version))
    restored = read_dataset(path)
    assert restored.set_contact is None
    assert restored.setter_touched is None
    assert restored.schema_version == version


@pytest.mark.parametrize("version", OLDER_VERSIONS)
def test_an_older_file_written_back_is_a_0_4_0_file_with_both_keys(
    tmp_path: Path, version: str
) -> None:
    path = write_payload(tmp_path / "old.json", as_older_version(build_dataset(), version))
    raw = json.loads(
        write_dataset(read_dataset(path), tmp_path / "new.json").read_text(encoding="utf-8")
    )
    assert raw["schemaVersion"] == CURRENT_VERSION
    assert raw["setContact"] is None
    assert raw["setterTouched"] is None


@pytest.mark.parametrize("slot", range(1, 7))
def test_a_committed_fixture_file_reads_as_0_3_0_without_the_set_keys(
    tmp_path: Path, slot: int
) -> None:
    source = FIXTURE_DATA / f"serve_receive_5_1_setter_slot_{slot}.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["schemaVersion"] = "0.3.0"
    payload.pop("setContact", None)
    payload.pop("setterTouched", None)
    restored = read_dataset(write_payload(tmp_path / "old.json", payload))
    assert restored.set_contact is None
    assert restored.setter_touched is None
    assert restored.observations


def test_a_new_dataset_has_no_set_contact_and_no_verdict_until_the_stage_runs() -> None:
    dataset = build_dataset()
    assert dataset.set_contact is None
    assert dataset.setter_touched is None


@pytest.mark.parametrize(
    "contact, touched",
    [(1, True), (None, False), (None, None)],
    ids=["touched", "not-touched", "not-run"],
)
def test_set_contact_and_setter_touched_survive_the_round_trip(
    tmp_path: Path, contact, touched
) -> None:
    dataset = build_dataset()
    dataset.set_contact = contact
    dataset.setter_touched = touched
    restored = read_dataset(write_dataset(dataset, tmp_path / "clip.json"))
    assert restored.set_contact == contact
    assert restored.setter_touched is touched
    assert restored == dataset


def test_the_set_fields_are_written_in_camel_case(tmp_path: Path) -> None:
    dataset = build_dataset()
    dataset.set_contact = 1
    dataset.setter_touched = True
    raw = json.loads(write_dataset(dataset, tmp_path / "clip.json").read_text(encoding="utf-8"))
    assert raw["setContact"] == 1
    assert raw["setterTouched"] is True
    assert "set_contact" not in raw
    assert "setter_touched" not in raw


def test_unset_set_fields_are_written_as_null_not_left_out(tmp_path: Path) -> None:
    raw = json.loads(write_dataset(build_dataset(), tmp_path / "clip.json").read_text(encoding="utf-8"))
    assert "setContact" in raw and raw["setContact"] is None
    assert "setterTouched" in raw and raw["setterTouched"] is None


def test_false_is_kept_apart_from_null(tmp_path: Path) -> None:
    """``False`` means checked and not his; ``None`` means not run. Neither may become the other."""
    dataset = build_dataset()
    dataset.setter_touched = False
    raw = json.loads(write_dataset(dataset, tmp_path / "clip.json").read_text(encoding="utf-8"))
    assert raw["setterTouched"] is False
    assert read_dataset(tmp_path / "clip.json").setter_touched is False


@pytest.mark.parametrize("bad", ["false", "true", "", 0, 1, 0.0], ids=repr)
def test_setter_touched_that_is_not_a_json_boolean_is_malformed(
    tmp_path: Path, bad: object
) -> None:
    """``bool("false")`` is True, so a string read as a flag would flip the verdict."""
    payload = build_dataset().to_dict()
    payload["setterTouched"] = bad
    path = write_payload(tmp_path / "clip.json", payload)
    with pytest.raises(MalformedDatasetError, match="setterTouched must be true, false or null"):
        read_dataset(path)


def test_describe_reports_the_set_contact_and_the_verdict() -> None:
    dataset = build_dataset()
    summary = describe(dataset)
    assert summary["setContact"] is None
    assert summary["setterTouched"] is None
    dataset.set_contact = 1
    dataset.setter_touched = True
    summary = describe(dataset)
    assert summary["setContact"] == 1
    assert summary["setterTouched"] is True


def test_describe_reports_false_as_false() -> None:
    dataset = build_dataset()
    dataset.setter_touched = False
    assert describe(dataset)["setterTouched"] is False
