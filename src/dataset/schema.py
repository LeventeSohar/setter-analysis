"""
Records written to and read from the dataset file.

One dataset describes exactly one rally clip. The clip-level pipeline writes it
once and the contact-level pipeline reads it once; the two never import each
other, so this file is the entire contract between them.

Naming: Python attributes are ``snake_case`` and JSON keys are ``camelCase``.
The conversion happens in ``to_dict`` and ``from_dict`` and nowhere else.

SCHEMA 0.6.0, bumped 2026-12-16
-------------------------------
One optional addition, FR-32's, the setter's body around the set, by the
developer's go-ahead to build it without a further approval; 0.2.0-0.5.0 files
read unchanged:

- ``PlayerObservation.keypoints``: the player's body as 17 ``Keypoint``
  records in image pixels, each with its own confidence, in the order of
  ``KEYPOINT_NAMES`` (the COCO order pose models use). ``None`` when not
  measured. Written only when present, unlike every other optional field: a
  dataset holds thousands of observations and a null on each would swamp the
  file. A list of any other length is malformed.

SCHEMA 0.5.0, bumped 2026-12-15
-------------------------------
Three optional additions, approved by the developer, so 0.2.0, 0.3.0 and 0.4.0
files read unchanged. All three are FR-31's, the attack after the set:

- ``Dataset.attack_contact``: the frame index where the ball reaches the
  attacker's hands. ``None`` when FR-31 has not run or found no attack.
- ``Dataset.attack_track``: the attacker's track id, ``None`` likewise.
- ``Dataset.attack_zone``: ``"LEFT"``, ``"MIDDLE"`` or ``"RIGHT"`` from the
  attacking team's view, a plain string as a court line's label is: the
  ``AttackZone`` enum lives in ``src.courtmodel``, which imports this module.
  ``None`` likewise. A value that is not a string is malformed.

SCHEMA 0.4.0, bumped 2026-12-14
-------------------------------
Two optional additions, approved by the developer, so 0.2.0 and 0.3.0 files
read unchanged:

- ``Dataset.set_contact``: the frame index of the setter's contact, as FR-30
  reads it off FR-3's ball path. ``None`` when FR-30 has not run, could not
  decide, or found that the setter did not touch the ball.
- ``Dataset.setter_touched``: whether the setter touched the second ball.
  ``True`` with a ``set_contact``; ``False`` when every touch was checked
  against a visible setter and none was his; ``None`` when FR-30 has not run
  or could not decide. Without it a null ``set_contact`` could not tell "no
  setter contact" from "not run".

``frames[].ballPosition`` is the ball's centre in image pixels (FR-3),
documented in 0.3.0 before anything wrote it; unchanged here.

SCHEMA 0.3.0, bumped 2026-12-12
-------------------------------
Two additions, both optional, so every 0.2.0 file reads unchanged and 0.2.0
stays in ``SUPPORTED_SCHEMA_VERSIONS`` — the first backward-compatible bump.

- ``Dataset.serve_contact``: the frame index of serve contact, as FR-29 finds it
  from the server's jump. ``None`` until FR-29 has run, or when it could not
  decide. Stored because FR-10 times the setter's run from it and must not
  import the stage that found it.
- ``PlayerObservation.track_id`` may be ``None``, meaning FR-5 has not run, as
  ``team`` and ``role`` already work. This is what lets FR-2's untracked
  detections be written as observations; nothing writes them yet.

A 0.2.0 file read by this code has ``serve_contact`` None and every
``track_id`` set; written back, it is a 0.3.0 file: ``to_dict`` always writes
``SCHEMA_VERSION``, because the shape it writes is the current one.
``Dataset.schema_version`` keeps the version the file was read as.

``trackId`` must be present in both versions; 0.3.0 allows it to be null. A
file with the key missing is malformed, not untracked.

SCHEMA 0.2.0, bumped 2026-12-07
-------------------------------
Four changes, taken together so the version moves once:

- ``Dataset.calibration`` is now optional. It was mandatory, which meant no stage
  could write a dataset file at all until FR-6/7 existed, while the schema's own
  convention everywhere else is that ``None`` means "this stage has not run".
  Optional restores the convention and lets the pipeline write after every stage.
- ``Calibration.court_lines`` is a list of labelled ``CourtLineSegment`` records
  rather than bare point pairs. FR-4 produces a labelled map, so the flat list
  lost which line was which.
- ``Calibration`` carries the ``CameraModel`` FR-4 fitted, and the names of lines
  the model could place but did not see. A line that was inferred must never be
  mistaken for one that was detected, so the two are stored apart.
- ``PlayerRole`` holds all six court roles, and ``Player`` carries the ``slot``
  FR-9 assigned. The rotation is the setter's slot, so it is derived by
  ``Dataset.rotation`` rather than stored a second time.

0.1.0 is deliberately NOT in ``SUPPORTED_SCHEMA_VERSIONS``. The reader cannot
genuinely handle it — ``courtLines`` changed shape, so a 0.1.0 file would parse
into the wrong thing rather than fail — and nothing holds a 0.1.0 file worth
reading: ``calibration`` was mandatory, so no stage ever wrote one, and the only
0.1.0 files that existed were fixtures regenerated by builders in this repo.

A line label is a plain string here, not a ``CourtLine``. ``src.courtmodel``
imports this module, so this module cannot import it back, and NFR-R5 puts the
seven line names in ``CourtModel`` regardless. The stage that reads the file
turns the string into a ``CourtLine``; the schema only carries it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

SCHEMA_VERSION = "0.6.0"
"""Version written into every dataset file produced by this code"""

SUPPORTED_SCHEMA_VERSIONS = frozenset({"0.2.0", "0.3.0", "0.4.0", "0.5.0", "0.6.0"})
"""Versions this reader can genuinely parse. Adding one is always deliberate."""


class PlayerRole(str, Enum):
    """A player's role in the 5-1 system, as FR-10 derives it.

    The five court roles follow from the rotation offset and the fixed lineup
    order, so they arrive together or not at all. ``OTHER`` means the stage ran
    and placed this track outside the six on court — a substitute, or a coach a
    tracker picked up. ``UNKNOWN`` means it ran and could not decide. ``None``
    on ``Player.role`` means it has not run.
    """

    SETTER = "SETTER"
    OUTSIDE = "OUTSIDE"
    MIDDLE = "MIDDLE"
    OPPOSITE = "OPPOSITE"
    LIBERO = "LIBERO"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


class CourtSide(str, Enum):
    """Which half of the court, relative to the fixed camera.

    NEAR and FAR rather than HOME and AWAY, because the teams swap ends and the
    camera does not.
    """

    NEAR = "NEAR"
    FAR = "FAR"


@dataclass(frozen=True)
class Size:
    """A pixel size, used for the clip's resolution."""

    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {"width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Size":
        """Build a record from a plain dictionary."""
        return cls(width=int(data["width"]), height=int(data["height"]))


@dataclass(frozen=True)
class Point:
    """A two-dimensional point, in pixels or in court metres.

    The unit is implied by the field holding it, never by the point itself.
    """

    x: float
    y: float

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {"x": self.x, "y": self.y}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Point":
        """Build a record from a plain dictionary."""
        return cls(x=float(data["x"]), y=float(data["y"]))


KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
"""The body points of ``PlayerObservation.keypoints``, in order (COCO's).
Left and right are the player's own, as the pose model reads them."""


@dataclass(frozen=True)
class Keypoint:
    """One body point in image pixels, with the pose model's confidence in it."""

    x: float
    y: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {"x": self.x, "y": self.y, "confidence": self.confidence}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Keypoint":
        """Build a record from a plain dictionary."""
        return cls(x=float(data["x"]), y=float(data["y"]), confidence=float(data["confidence"]))


@dataclass(frozen=True)
class Rect:
    """An axis-aligned rectangle in image coordinates."""

    x: float
    y: float
    width: float
    height: float

    def to_dict(self) -> dict[str, Any]:
        """Build the record as a plain dictionary."""
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Rect":
        """Build a record from a plain dictionary."""
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            width=float(data["width"]),
            height=float(data["height"]),
        )


@dataclass(frozen=True)
class ClipMetadata:
    """Identity and source properties of one rally clip."""

    id: str
    source_file: str
    duration: float
    frame_rate: float
    resolution: Size

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {
            "id": self.id,
            "sourceFile": self.source_file,
            "duration": self.duration,
            "frameRate": self.frame_rate,
            "resolution": self.resolution.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClipMetadata":
        """Build a record from a plain dictionary."""
        return cls(
            id=str(data["id"]),
            source_file=str(data["sourceFile"]),
            duration=float(data["duration"]),
            frame_rate=float(data["frameRate"]),
            resolution=Size.from_dict(data["resolution"]),
        )


@dataclass(frozen=True)
class CourtLineSegment:
    """One detected court line, named by the role it plays on the court.

    ``line`` is the line's name as a string — ``"NEAR_BASELINE"`` and so on. It
    is not a ``CourtLine``, because ``src.courtmodel`` imports this module and
    cannot be imported back, and because the seven line names are sport geometry
    and belong to ``CourtModel`` (NFR-R5). A stage reading this file resolves the
    string; an unrecognised one is that stage's problem to report, not this
    record's to reject.

    ``start`` and ``end`` are the two furthest endpoints of the reassembled
    line, in image coordinates. FR-6/7 intersects these for the court corners,
    so a segment stopping short of a corner moves the intersection.
    """

    line: str
    start: Point
    end: Point

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {
            "line": self.line,
            "start": self.start.to_dict(),
            "end": self.end.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CourtLineSegment":
        """Build a record from a plain dictionary."""
        return cls(
            line=str(data["line"]),
            start=Point.from_dict(data["start"]),
            end=Point.from_dict(data["end"]),
        )


@dataclass(frozen=True)
class CameraModel:
    """The perspective model FR-4 fitted to the court's cross lines.

    ``image_y = a + b / (c + distance)``, which holds for any pinhole camera
    looking along a plane. Stored so that a calibration can be re-measured and
    questioned without the source video, and so that ``max_residual`` travels
    with the lines it was computed from — a labelling is only as trustworthy as
    the fit that accepted it.
    """

    a: float
    b: float
    c: float
    max_residual: float

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {"a": self.a, "b": self.b, "c": self.c, "maxResidual": self.max_residual}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraModel":
        """Build a record from a plain dictionary."""
        return cls(
            a=float(data["a"]),
            b=float(data["b"]),
            c=float(data["c"]),
            max_residual=float(data["maxResidual"]),
        )


@dataclass(frozen=True)
class Calibration:
    """The image-to-court transform computed once for a clip.

    ``transform`` is a 3x3 matrix as three rows of three floats, kept as plain
    lists so the schema stays free of numpy and so two calibrations compare with
    ``==`` in a test.

    ``court_lines`` holds the lines that were **detected**. ``missing_lines``
    names the lines the camera model could place but which were never seen, as
    plain strings. They are kept apart on purpose: inference must never be
    mistaken for detection, and a stage that used a predicted line has to be
    able to say so.
    """

    transform: list[list[float]]
    court_lines: list[CourtLineSegment] = field(default_factory=list)
    confidence: float = 0.0
    camera_model: Optional[CameraModel] = None
    missing_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {
            "transform": [list(row) for row in self.transform],
            "courtLines": [line.to_dict() for line in self.court_lines],
            "confidence": self.confidence,
            "cameraModel": (
                None if self.camera_model is None else self.camera_model.to_dict()
            ),
            "missingLines": list(self.missing_lines),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibration":
        """Build a record from a plain dictionary."""
        raw_model = data.get("cameraModel")
        return cls(
            transform=[[float(value) for value in row] for row in data["transform"]],
            court_lines=[
                CourtLineSegment.from_dict(line) for line in data["courtLines"]
            ],
            confidence=float(data["confidence"]),
            camera_model=None if raw_model is None else CameraModel.from_dict(raw_model),
            missing_lines=[str(name) for name in data.get("missingLines", [])],
        )


@dataclass(frozen=True)
class Frame:
    """One sampled frame of the clip.

    ``ball_position`` is the centre of the ball's box in **image pixels**, not
    court metres: the ball is in the air, off the plane the calibration maps
    (FR-3; documented in 0.3.0 on 2026-12-14, before anything wrote the field).
    ``None`` when no ball was placed in this frame, which is expected on a
    meaningful share of frames and is not an error.
    """

    index: int
    timestamp: float
    ball_position: Optional[Point] = None

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "ballPosition": (
                None if self.ball_position is None else self.ball_position.to_dict()
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Frame":
        """Build a record from a plain dictionary."""
        raw_ball = data.get("ballPosition")
        return cls(
            index=int(data["index"]),
            timestamp=float(data["timestamp"]),
            ball_position=None if raw_ball is None else Point.from_dict(raw_ball),
        )


@dataclass(frozen=True)
class PlayerObservation:
    """One player seen in one frame.

    ``court_position`` is stored rather than derived on read so that the file is
    self-describing: the contact-level pipeline can work entirely in court
    metres without re-implementing the projection. Every comparison between
    players is made on these values and never on ``bounding_box``, because two
    players the same distance apart are tens of pixels apart near the camera and
    a few pixels apart at the far baseline.
    """

    frame_index: int
    track_id: Optional[int]
    bounding_box: Rect
    court_position: Point
    keypoints: Optional[tuple[Keypoint, ...]] = None

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary; ``keypoints`` only when set.

        Raises ``ValueError`` on keypoints of any length but ``KEYPOINT_NAMES``'s,
        which the reader would refuse: a file is never written that cannot be read.
        """
        record: dict[str, Any] = {
            "frameIndex": self.frame_index,
            "trackId": self.track_id,
            "boundingBox": self.bounding_box.to_dict(),
            "courtPosition": self.court_position.to_dict(),
        }
        if self.keypoints is not None:
            if len(self.keypoints) != len(KEYPOINT_NAMES):
                raise ValueError(
                    f"keypoints must be {len(KEYPOINT_NAMES)} points, got {len(self.keypoints)}; "
                    f"the reader would refuse the file"
                )
            record["keypoints"] = [point.to_dict() for point in self.keypoints]
        return record

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlayerObservation":
        """Build a record from a plain dictionary; absent or null ``keypoints`` is None."""
        raw_keypoints = data.get("keypoints")
        keypoints = None
        if raw_keypoints is not None:
            if not isinstance(raw_keypoints, list) or len(raw_keypoints) != len(KEYPOINT_NAMES):
                raise ValueError(
                    f"keypoints must be a list of {len(KEYPOINT_NAMES)} points, got {raw_keypoints!r}"
                )
            keypoints = tuple(Keypoint.from_dict(point) for point in raw_keypoints)
        return cls(
            frame_index=int(data["frameIndex"]),
            track_id=None if data["trackId"] is None else int(data["trackId"]),
            bounding_box=Rect.from_dict(data["boundingBox"]),
            court_position=Point.from_dict(data["courtPosition"]),
            keypoints=keypoints,
        )


@dataclass(frozen=True)
class Player:
    """A track identity held for the duration of one clip.

    Every field is ``None`` until the stage that fills it has run: ``team`` until
    team separation, ``slot`` until the rotation classifier, ``role`` until the
    setter identifier. ``slot`` is the rotation slot 1-6 the track held at serve
    contact, which is where the overlap rule applies.
    """

    track_id: int
    team: Optional[CourtSide] = None
    slot: Optional[int] = None
    role: Optional[PlayerRole] = None

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {
            "trackId": self.track_id,
            "team": None if self.team is None else self.team.value,
            "slot": self.slot,
            "role": None if self.role is None else self.role.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Player":
        """Build a record from a plain dictionary."""
        raw_team = data.get("team")
        raw_slot = data.get("slot")
        raw_role = data.get("role")
        return cls(
            track_id=int(data["trackId"]),
            team=None if raw_team is None else CourtSide(raw_team),
            slot=None if raw_slot is None else int(raw_slot),
            role=None if raw_role is None else PlayerRole(raw_role),
        )


@dataclass(frozen=True)
class Team:
    """One of the two teams on court."""

    side: CourtSide
    is_analysed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return {"side": self.side.value, "isAnalysed": self.is_analysed}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Team":
        """Build a record from a plain dictionary."""
        return cls(side=CourtSide(data["side"]), is_analysed=bool(data["isAnalysed"]))


@dataclass
class Dataset:
    """The complete contents of one dataset file.

    One dataset describes exactly one rally clip. ``calibration`` is ``None``
    until FR-6/7 has run, which is the same convention every other unfilled
    field follows, and is what lets the pipeline write a partial dataset after
    each stage rather than holding everything in memory until the end.
    """

    clip: ClipMetadata
    calibration: Optional[Calibration] = None
    frames: list[Frame] = field(default_factory=list)
    observations: list[PlayerObservation] = field(default_factory=list)
    players: list[Player] = field(default_factory=list)
    teams: list[Team] = field(default_factory=list)
    serve_contact: Optional[int] = None
    set_contact: Optional[int] = None
    setter_touched: Optional[bool] = None
    attack_contact: Optional[int] = None
    attack_track: Optional[int] = None
    attack_zone: Optional[str] = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return the whole dataset as a plain dictionary."""
        return {
            "schemaVersion": SCHEMA_VERSION,
            "clip": self.clip.to_dict(),
            "calibration": (
                None if self.calibration is None else self.calibration.to_dict()
            ),
            "frames": [frame.to_dict() for frame in self.frames],
            "observations": [
                observation.to_dict() for observation in self.observations
            ],
            "players": [player.to_dict() for player in self.players],
            "teams": [team.to_dict() for team in self.teams],
            "serveContact": self.serve_contact,
            "setContact": self.set_contact,
            "setterTouched": self.setter_touched,
            "attackContact": self.attack_contact,
            "attackTrack": self.attack_track,
            "attackZone": self.attack_zone,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Dataset":
        """Build a dataset from a plain dictionary.

        This does not check the schema version; that is the reader's job, and it
        must happen before this method is reached.
        """
        raw_calibration = data.get("calibration")
        return cls(
            schema_version=str(data["schemaVersion"]),
            clip=ClipMetadata.from_dict(data["clip"]),
            calibration=(
                None
                if raw_calibration is None
                else Calibration.from_dict(raw_calibration)
            ),
            frames=[Frame.from_dict(item) for item in data["frames"]],
            observations=[
                PlayerObservation.from_dict(item) for item in data["observations"]
            ],
            players=[Player.from_dict(item) for item in data["players"]],
            teams=[Team.from_dict(item) for item in data["teams"]],
            serve_contact=(
                None if data.get("serveContact") is None else int(data["serveContact"])
            ),
            set_contact=(
                None if data.get("setContact") is None else int(data["setContact"])
            ),
            setter_touched=_optional_bool(data.get("setterTouched"), "setterTouched"),
            attack_contact=(
                None if data.get("attackContact") is None else int(data["attackContact"])
            ),
            attack_track=(
                None if data.get("attackTrack") is None else int(data["attackTrack"])
            ),
            attack_zone=_optional_str(data.get("attackZone"), "attackZone"),
        )

    def analysed_team(self) -> Optional[Team]:
        """Return the team marked as analysed, or None if none is marked."""
        for team in self.teams:
            if team.is_analysed:
                return team
        return None

    def observations_for_track(self, track_id: int) -> list[PlayerObservation]:
        """Return every observation belonging to one track, in frame order."""
        matching = [
            observation
            for observation in self.observations
            if observation.track_id == track_id
        ]
        return sorted(matching, key=lambda observation: observation.frame_index)

    def rotation(self) -> Optional[int]:
        """Return the rotation: the slot the setter stood in at serve contact.

        Derived rather than stored. A rotational state in 5-1 is one integer, and
        that integer is the setter's slot, so storing it beside the setter's slot
        would be two places to disagree.

        ``None`` when no track is marked ``SETTER`` or when that track has no
        slot, which are the two ways the rotation is genuinely not yet known.
        """
        for player in self.players:
            if player.role is PlayerRole.SETTER:
                return player.slot
        return None

    def players_by_slot(self) -> dict[int, Player]:
        """Return the players that hold a slot, keyed by slot.

        Tracks with no slot are left out rather than given a placeholder. A
        complete assignment has six entries; anything less means the rotation
        classifier reported a partial result, which it is allowed to do.
        """
        return {
            player.slot: player for player in self.players if player.slot is not None
        }


def _optional_bool(value: Any, key: str) -> Optional[bool]:
    """Return a JSON true, false or null as a bool or None; anything else is malformed.

    ``bool("false")`` is True, so a string must never be read as a flag.
    """
    if value is None or isinstance(value, bool):
        return value
    raise ValueError(f"{key} must be true, false or null, got {value!r}")


def _optional_str(value: Any, key: str) -> Optional[str]:
    """Return a JSON string or null as a str or None; anything else is malformed."""
    if value is None or isinstance(value, str):
        return value
    raise ValueError(f"{key} must be a string or null, got {value!r}")
