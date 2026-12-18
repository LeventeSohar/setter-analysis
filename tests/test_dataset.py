"""Tests for the dataset schema, reader and writer.
 
These run with no video, no model weights and no other pipeline stage
(NFR-R8). Every fixture is built by hand in this file.
"""
 
from __future__ import annotations
 
import dataclasses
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
    KEYPOINT_NAMES,
    Keypoint,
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

SET_VERSION = "0.4.0"
"""The version that added the set fields. Superseded as the written version by
0.5.0 (below), and still read."""

OLDER_VERSIONS = ("0.2.0", "0.3.0")


def as_older_version(dataset: Dataset, version: str) -> dict:
    """The dataset as a writer of ``version`` put it on disk: no set fields."""
    payload = dataset.to_dict()
    payload["schemaVersion"] = version
    del payload["setContact"]
    del payload["setterTouched"]
    for key in ATTACK_KEYS:
        del payload[key]
    if version == PREVIOUS_VERSION:
        del payload["serveContact"]
    return payload


def test_the_set_version_is_still_read_but_no_longer_written() -> None:
    assert SET_VERSION in SUPPORTED_SCHEMA_VERSIONS
    assert SCHEMA_VERSION != SET_VERSION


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
def test_an_older_file_written_back_is_a_current_file_with_both_set_keys(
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


# -- schema 0.5.0 -------------------------------------------------------------
# Three optional additions, all FR-31's: Dataset.attack_contact (attackContact,
# a frame index or null), Dataset.attack_track (attackTrack, a track id or
# null) and Dataset.attack_zone (attackZone, a plain string or null; a value
# that is not a string is malformed). Backward compatible: 0.2.0, 0.3.0 and
# 0.4.0 still read, with all three absent. Superseded as the written version by
# 0.6.0 (below), and still read.

ATTACK_VERSION = "0.5.0"
"""The version that added the attack fields."""

ATTACK_KEYS = ("attackContact", "attackTrack", "attackZone")
"""The JSON keys 0.5.0 added."""

PRE_ATTACK_VERSIONS = ("0.2.0", "0.3.0", "0.4.0")


def as_pre_attack_version(dataset: Dataset, version: str) -> dict:
    """The dataset as a writer of ``version`` put it on disk: no attack keys."""
    if version == SET_VERSION:
        payload = dataset.to_dict()
        payload["schemaVersion"] = version
        for key in ATTACK_KEYS:
            del payload[key]
        return payload
    return as_older_version(dataset, version)


def attacked(contact=1, track=3, zone="LEFT") -> Dataset:
    dataset = build_dataset()
    dataset.attack_contact = contact
    dataset.attack_track = track
    dataset.attack_zone = zone
    return dataset


def test_the_attack_version_is_still_read_but_no_longer_written() -> None:
    assert ATTACK_VERSION in SUPPORTED_SCHEMA_VERSIONS
    assert SCHEMA_VERSION != ATTACK_VERSION


@pytest.mark.parametrize("version", PRE_ATTACK_VERSIONS)
def test_a_pre_attack_file_reads_with_no_attack_and_keeps_its_version(
    tmp_path: Path, version: str
) -> None:
    path = write_payload(tmp_path / "old.json", as_pre_attack_version(build_dataset(), version))
    restored = read_dataset(path)
    assert restored.attack_contact is None
    assert restored.attack_track is None
    assert restored.attack_zone is None
    assert restored.schema_version == version


def test_a_0_4_0_file_keeps_its_set_fields_when_read(tmp_path: Path) -> None:
    dataset = build_dataset()
    dataset.set_contact = 1
    dataset.setter_touched = True
    restored = read_dataset(
        write_payload(tmp_path / "old.json", as_pre_attack_version(dataset, SET_VERSION))
    )
    assert restored.set_contact == 1
    assert restored.setter_touched is True


@pytest.mark.parametrize("version", PRE_ATTACK_VERSIONS)
def test_a_pre_attack_file_written_back_is_current_with_the_three_attack_keys_null(
    tmp_path: Path, version: str
) -> None:
    path = write_payload(tmp_path / "old.json", as_pre_attack_version(build_dataset(), version))
    raw = json.loads(
        write_dataset(read_dataset(path), tmp_path / "new.json").read_text(encoding="utf-8")
    )
    assert raw["schemaVersion"] == CURRENT_VERSION
    for key in ATTACK_KEYS:
        assert key in raw and raw[key] is None


@pytest.mark.parametrize("slot", range(1, 7))
def test_a_committed_fixture_file_reads_as_0_4_0_without_the_attack_keys(
    tmp_path: Path, slot: int
) -> None:
    source = FIXTURE_DATA / f"serve_receive_5_1_setter_slot_{slot}.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["schemaVersion"] = SET_VERSION
    for key in ATTACK_KEYS:
        payload.pop(key, None)
    restored = read_dataset(write_payload(tmp_path / "old.json", payload))
    assert restored.attack_zone is None
    assert restored.observations


def test_a_new_dataset_has_no_attack_until_the_stage_runs() -> None:
    dataset = build_dataset()
    assert dataset.attack_contact is None
    assert dataset.attack_track is None
    assert dataset.attack_zone is None


@pytest.mark.parametrize("zone", ["LEFT", "MIDDLE", "RIGHT"])
def test_the_attack_survives_the_round_trip(tmp_path: Path, zone: str) -> None:
    dataset = attacked(zone=zone)
    restored = read_dataset(write_dataset(dataset, tmp_path / "clip.json"))
    assert restored.attack_contact == 1
    assert restored.attack_track == 3
    assert restored.attack_zone == zone
    assert restored == dataset


def test_the_attack_fields_are_written_in_camel_case(tmp_path: Path) -> None:
    raw = json.loads(
        write_dataset(attacked(contact=1, track=3, zone="RIGHT"), tmp_path / "clip.json")
        .read_text(encoding="utf-8")
    )
    assert raw["attackContact"] == 1
    assert raw["attackTrack"] == 3
    assert raw["attackZone"] == "RIGHT"
    for snake in ("attack_contact", "attack_track", "attack_zone"):
        assert snake not in raw


def test_unset_attack_fields_are_written_as_null_not_left_out(tmp_path: Path) -> None:
    raw = json.loads(
        write_dataset(build_dataset(), tmp_path / "clip.json").read_text(encoding="utf-8")
    )
    for key in ATTACK_KEYS:
        assert key in raw and raw[key] is None


@pytest.mark.parametrize("bad", [1, 0, True, 1.5, ["LEFT"], {"zone": "LEFT"}], ids=repr)
def test_an_attack_zone_that_is_not_a_json_string_is_malformed(
    tmp_path: Path, bad: object
) -> None:
    payload = attacked().to_dict()
    payload["attackZone"] = bad
    path = write_payload(tmp_path / "clip.json", payload)
    with pytest.raises(MalformedDatasetError, match="attackZone must be a string or null"):
        read_dataset(path)


def test_the_malformed_attack_zone_message_names_the_value(tmp_path: Path) -> None:
    payload = attacked().to_dict()
    payload["attackZone"] = 7
    path = write_payload(tmp_path / "clip.json", payload)
    with pytest.raises(MalformedDatasetError, match=r"got 7\b"):
        read_dataset(path)


def test_describe_reports_the_attack_contact_and_zone() -> None:
    summary = describe(build_dataset())
    assert summary["attackContact"] is None
    assert summary["attackZone"] is None
    summary = describe(attacked(contact=1, zone="MIDDLE"))
    assert summary["attackContact"] == 1
    assert summary["attackZone"] == "MIDDLE"


# -- schema 0.6.0 -------------------------------------------------------------
# One optional addition, FR-32's: PlayerObservation.keypoints, 17 Keypoint
# records in image pixels in the order of KEYPOINT_NAMES, or None. Written only
# when set (no null on every observation), and a list of any other length is
# malformed. Backward compatible: 0.2.0 to 0.5.0 still read, with no keypoints.

CURRENT_VERSION = "0.6.0"
"""Named, not read from SCHEMA_VERSION: the test is that the bump happened."""

READ_VERSIONS = ("0.2.0", "0.3.0", "0.4.0", "0.5.0", "0.6.0")
"""Every version 0.6.0 claims to read."""

COCO_KEYPOINT_ORDER = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
"""The COCO person-keypoint order, from the COCO dataset's own category record
(``person_keypoints_*.json``), which YOLO pose models emit. Stated here from
the outside, not imported: the claim is that the schema uses this order."""


def body(offset: float = 0.0) -> tuple[Keypoint, ...]:
    """Seventeen distinct keypoints, so an order change or a dropped point shows."""
    return tuple(
        Keypoint(x=100.0 + number + offset, y=200.0 + 2 * number, confidence=0.5 + number / 100)
        for number in range(len(COCO_KEYPOINT_ORDER))
    )


def posed() -> Dataset:
    """The test dataset with keypoints on track 3's frame-0 observation only."""
    dataset = build_dataset()
    first = dataset.observations[0]
    dataset.observations[0] = PlayerObservation(
        frame_index=first.frame_index,
        track_id=first.track_id,
        bounding_box=first.bounding_box,
        court_position=first.court_position,
        keypoints=body(),
    )
    return dataset


def test_the_current_schema_version_is_0_6_0() -> None:
    assert SCHEMA_VERSION == CURRENT_VERSION


def test_exactly_the_five_read_versions_are_supported() -> None:
    assert SUPPORTED_SCHEMA_VERSIONS == frozenset(READ_VERSIONS)


def test_the_version_error_lists_all_five_supported_versions() -> None:
    message = str(UnsupportedSchemaVersionError("9.9.9"))
    for version in READ_VERSIONS:
        assert version in message


def test_the_keypoint_names_are_coco_s_seventeen_in_coco_s_order() -> None:
    assert KEYPOINT_NAMES == COCO_KEYPOINT_ORDER


def test_the_package_exports_the_keypoint_vocabulary() -> None:
    import src.dataset as package

    assert package.Keypoint is Keypoint
    assert package.KEYPOINT_NAMES is KEYPOINT_NAMES
    assert {"Keypoint", "KEYPOINT_NAMES"} <= set(package.__all__)


def test_a_keypoint_is_a_value_and_cannot_be_changed() -> None:
    point = Keypoint(x=1.0, y=2.0, confidence=0.3)
    assert point == Keypoint(x=1.0, y=2.0, confidence=0.3)
    with pytest.raises(AttributeError):
        point.x = 5.0  # type: ignore[misc]


def test_an_observation_has_no_keypoints_until_the_stage_runs() -> None:
    assert all(observation.keypoints is None for observation in build_dataset().observations)


def test_keypoints_survive_the_round_trip_in_order(tmp_path: Path) -> None:
    dataset = posed()
    restored = read_dataset(write_dataset(dataset, tmp_path / "clip.json"))
    assert restored.observations[0].keypoints == body()
    assert restored.observations[1].keypoints is None
    assert restored == dataset


def test_keypoints_are_written_as_x_y_confidence_records(tmp_path: Path) -> None:
    raw = json.loads(write_dataset(posed(), tmp_path / "clip.json").read_text(encoding="utf-8"))
    written = raw["observations"][0]["keypoints"]
    assert written == [
        {"x": point.x, "y": point.y, "confidence": point.confidence} for point in body()
    ]


def test_keypoints_are_left_out_of_an_unmeasured_observation_not_written_as_null(
    tmp_path: Path,
) -> None:
    """Unlike every other optional field: a null on thousands of observations swamps the file."""
    raw = json.loads(write_dataset(posed(), tmp_path / "clip.json").read_text(encoding="utf-8"))
    assert "keypoints" in raw["observations"][0]
    assert "keypoints" not in raw["observations"][1]
    assert "keypoints" not in raw["observations"][2]


def test_an_explicit_null_keypoints_reads_as_unmeasured(tmp_path: Path) -> None:
    payload = build_dataset().to_dict()
    payload["observations"][0]["keypoints"] = None
    restored = read_dataset(write_payload(tmp_path / "clip.json", payload))
    assert restored.observations[0].keypoints is None


@pytest.mark.parametrize(
    "length", [0, 1, len(COCO_KEYPOINT_ORDER) - 1, len(COCO_KEYPOINT_ORDER) + 1]
)
def test_keypoints_of_any_other_length_are_malformed(tmp_path: Path, length: int) -> None:
    payload = posed().to_dict()
    payload["observations"][0]["keypoints"] = [
        {"x": 1.0, "y": 2.0, "confidence": 0.5} for _ in range(length)
    ]
    path = write_payload(tmp_path / "clip.json", payload)
    with pytest.raises(
        MalformedDatasetError, match=f"keypoints must be a list of {len(COCO_KEYPOINT_ORDER)} points"
    ):
        read_dataset(path)


@pytest.mark.parametrize("bad", ["nose", {"nose": {"x": 1}}, 17], ids=repr)
def test_keypoints_that_are_not_a_list_are_malformed(tmp_path: Path, bad: object) -> None:
    payload = posed().to_dict()
    payload["observations"][0]["keypoints"] = bad
    path = write_payload(tmp_path / "clip.json", payload)
    with pytest.raises(
        MalformedDatasetError, match=f"keypoints must be a list of {len(COCO_KEYPOINT_ORDER)} points"
    ):
        read_dataset(path)


def test_a_keypoint_missing_its_confidence_is_malformed(tmp_path: Path) -> None:
    payload = posed().to_dict()
    del payload["observations"][0]["keypoints"][4]["confidence"]
    path = write_payload(tmp_path / "clip.json", payload)
    with pytest.raises(MalformedDatasetError, match="confidence"):
        read_dataset(path)


def test_a_0_5_0_file_still_reads_with_no_keypoints_and_keeps_its_version(
    tmp_path: Path,
) -> None:
    payload = build_dataset().to_dict()
    payload["schemaVersion"] = ATTACK_VERSION
    restored = read_dataset(write_payload(tmp_path / "old.json", payload))
    assert restored.schema_version == ATTACK_VERSION
    assert restored.observations
    assert all(observation.keypoints is None for observation in restored.observations)


def test_a_0_5_0_file_written_back_is_a_0_6_0_file(tmp_path: Path) -> None:
    payload = build_dataset().to_dict()
    payload["schemaVersion"] = ATTACK_VERSION
    restored = read_dataset(write_payload(tmp_path / "old.json", payload))
    raw = json.loads(write_dataset(restored, tmp_path / "new.json").read_text(encoding="utf-8"))
    assert raw["schemaVersion"] == CURRENT_VERSION


@pytest.mark.parametrize("name", ["rotation_5_1", "serve_receive_5_1"])
@pytest.mark.parametrize("slot", range(1, 7))
def test_every_committed_fixture_file_is_0_6_0_with_no_keypoints(name: str, slot: int) -> None:
    restored = read_dataset(FIXTURE_DATA / f"{name}_setter_slot_{slot}.json")
    assert restored.schema_version == CURRENT_VERSION
    assert all(observation.keypoints is None for observation in restored.observations)


def test_describe_counts_the_posed_observations() -> None:
    assert describe(build_dataset())["posedObservations"] == 0
    assert describe(posed())["posedObservations"] == 1


@pytest.mark.parametrize(
    "length", [0, 1, len(COCO_KEYPOINT_ORDER) - 1, len(COCO_KEYPOINT_ORDER) + 1]
)
def test_the_writer_refuses_keypoints_of_any_other_length_and_writes_nothing(
    tmp_path: Path, length: int
) -> None:
    """A file the reader would refuse is never written."""
    dataset = posed()
    dataset.observations[0] = dataclasses.replace(
        dataset.observations[0], keypoints=body()[:length] if length <= len(body()) else body() + body()[:1]
    )
    target = tmp_path / "clip.json"
    with pytest.raises(
        ValueError, match=rf"keypoints must be {len(COCO_KEYPOINT_ORDER)} points, got {length};"
    ):
        write_dataset(dataset, target)
    assert not target.exists()
