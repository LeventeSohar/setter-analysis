"""
Analyse one rally clip: the attack zone the set goes to, with a confidence (FR-21).

A rally clip goes in, a predicted zone (LEFT, MIDDLE or RIGHT) with a confidence
comes out (CONTEXT.md section 1). Built 2026-12-19 by the developer's choices:

- **The chain** is the corpus runner's (``tools/run_corpus.run_clip``): FR-4,
  FR-6/7, FR-2, FR-5, FR-8, FR-3, FR-29, FR-10, FR-30, FR-31, FR-32 and FR-33
  on the clip, its outputs under ``data/derived/single/<file stem>/``. It lives
  in ``tools/`` as the corpus runner does: composing stages is FR-21's job, and
  a component under ``src/`` may not import another stage (NFR-R6).
- **The model** is FR-34's ``position`` set (the setter's net distance and
  lateral position, from FR-33), fitted on all the reviewed sets in
  ``corpus/reviewed_features.csv``. Its accuracy is the held-out one: 40 of 90
  leave one match out, against 39 for always MIDDLE (CONTEXT.md section 7).
- **The confidence** is the smallest of its parts (CONTEXT.md section 6): the
  confidences of the stages in ``CONFIDENCE_PARTS`` as the clip's summary
  records them (FR-6/7, FR-8, FR-29, FR-10), and the model's held-out
  precision for the zone it predicts (of the reviewed sets the evaluation gave
  that zone, the share that went there). FR-5's is left out: it is the worst
  match margin over every track of the rally, not the setter's, and was 0.000
  on all 39 corpus clips with a setter position (measured 2026-12-19), so it
  would make every confidence zero. FR-4's only gates FR-6/7 (section 6), and
  FR-30, FR-31 and FR-33 compute none.

No zone is given, and the exit code is 2, when the chain stops before the
setter's position: the summary's status, or no serve, no setter, no setter
contact or an undecided contact, or no position. Exit 1 for an unreadable
clip, config or table, a missing OpenCV, or a stage that fails. A summary
cached before the stage confidences were recorded lacks some parts; the chain
is then rerun rather than the confidence computed from fewer parts. Run from
the repository's root: the chain's data and default config paths are relative
to it.

    python -m tools.analyse_rally path/to/rally.mp4 [--first N] [--last N]
        [--config path] [--output summary.json] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = ROOT / "corpus" / "reviewed_features.csv"
FEATURE_SET = "position"
CLIP_GROUP = "single"
CONFIDENCE_PARTS = ("fr67_confidence", "fr8_confidence", "fr29_confidence", "fr10_confidence")
DIRECTIONS = ("LEFT", "MIDDLE", "RIGHT")


class ChainError(Exception):
    """A stage of the chain failed on the clip; the message names the clip."""


def checksum(path: Path) -> str:
    """Return the file's SHA-256, as ``corpus/clips.csv`` records a clip's."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stopped(summary: dict[str, Any]) -> Optional[str]:
    """Return why the chain gives no setter position, or None when it gives one."""
    if summary.get("status") != "ok":
        return f"the chain stopped: {summary.get('status') or 'no status recorded'}"
    if summary.get("serve_contact") is None:
        return "no serve contact found (FR-29)"
    if summary.get("setter_track") is None:
        return "no setter named (FR-10)"
    if summary.get("setter_touched") is False:
        return "the setter did not touch the ball (FR-30): no set to predict"
    if summary.get("set_contact") is None:
        return "the set contact is undecided (FR-30)"
    if summary.get("net_distance") is None or summary.get("lateral_position") is None:
        return "no setter position before the set (FR-33)"
    return None


def precision(confusion: Sequence[Sequence[int]], zone: str) -> float:
    """Return the share of rows predicted ``zone`` that were ``zone`` (0.0 when none was)."""
    column = DIRECTIONS.index(zone)
    predicted = sum(row[column] for row in confusion)
    return confusion[column][column] / predicted if predicted else 0.0


def predict(summary: dict[str, Any], config: Any) -> dict[str, Any]:
    """Return the zone, its confidence and the parts, from a clip's summary."""
    from src.classify.classifier import DirectionClassifier, FeatureRow
    from src.classify.cli import read_rows

    rows = read_rows(REVIEWED)
    classifier = DirectionClassifier(config)
    model = classifier.fit(rows, FEATURE_SET)
    evaluation = classifier.evaluate(rows, FEATURE_SET)
    zone = model.predict(
        FeatureRow(
            clip_id=summary["clip_id"], match_id="", direction="",
            net_distance=summary["net_distance"], shoulder_angle=None,
            lateral_position=summary["lateral_position"],
        )
    )
    parts = {key: summary.get(key) for key in CONFIDENCE_PARTS}
    parts["model_precision"] = round(precision(evaluation.pooled.confusion, zone), 3)
    known = [v for v in parts.values() if v is not None]
    return {
        "zone": zone,
        "confidence": min(known),
        "confidenceParts": parts,
        "model": {
            "featureSet": FEATURE_SET,
            "heldOut": f"{evaluation.pooled.correct}/{evaluation.pooled.total} leave one match out",
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Analyse one clip; 0 with a zone, 2 without one, 1 when an input is unusable."""
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config
    from src.classify.classifier import ClassifyError

    parser = argparse.ArgumentParser(prog="python -m tools.analyse_rally")
    parser.add_argument("clip", type=Path)
    parser.add_argument("--first", type=int, default=0, help="first rally frame (default 0)")
    parser.add_argument("--last", type=int, default=None, help="last rally frame (default the clip's last)")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="rerun the chain even when cached")
    arguments = parser.parse_args(argv)

    from tools import run_corpus

    clip = arguments.clip.resolve()
    config_path = DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config
    try:
        if not clip.is_file():
            raise FileNotFoundError(f"no clip at {clip}")
        config = load_config(config_path)
        last = arguments.last if arguments.last is not None else frame_count(clip) - 1
        if arguments.first < 0 or last < arguments.first:
            raise ValueError(f"the frame range {arguments.first}..{last} is empty")
        row = {
            "clip_id": f"{CLIP_GROUP}/{clip.stem}",
            "file": str(clip),
            "sha256": checksum(clip),
            "first_frame": str(arguments.first),
            "last_frame": str(last),
        }
        config_print = run_corpus.fingerprint(config_path)
        try:
            summary = run_corpus.run_clip(row, config, config_print, arguments.force)
            if any(key not in summary for key in CONFIDENCE_PARTS) and stopped(summary) is None:
                summary = run_corpus.run_clip(row, config, config_print, True)
        except Exception as error:  # a stage's failure is reported, not a traceback
            raise ChainError(f"the chain failed on {clip}: {error!r}") from error
        reason = stopped(summary)
        result: dict[str, Any] = {
            "clip": str(clip),
            "frames": [arguments.first, last],
            "setContact": summary.get("set_contact"),
            "setterPosition": {
                "netDistance": summary.get("net_distance"),
                "lateralPosition": summary.get("lateral_position"),
            },
        }
        if reason is None:
            result.update(predict(summary, config))
        else:
            result.update({"zone": None, "confidence": None, "reason": reason})
    except (OSError, ValueError, ConfigError, ClassifyError, ChainError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2)
    print(text)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    return 0 if result["zone"] is not None else 2


def frame_count(clip: Path) -> int:
    """Return the clip's frame count from its header (the chain stops at the last decoded)."""
    try:
        import cv2  # heavy; only a run on footage needs it
    except ImportError as error:
        raise OSError(
            "OpenCV is needed to read the clip's frame count: install opencv-python, "
            "or give --last"
        ) from error

    capture = cv2.VideoCapture(str(clip))
    try:
        if not capture.isOpened():
            raise OSError(f"cannot open {clip}")
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()


if __name__ == "__main__":
    raise SystemExit(main())
