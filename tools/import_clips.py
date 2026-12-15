"""
Import cut rally clips from an inbox folder into the corpus.

    python -m tools.import_clips data/inbox/japan_oman --match jpn-oma-asia2026

For each ``.mp4`` in the folder: the rally number is read from the filename
(``..._rally_0011.mp4``); the file's SHA-256 is computed; a clip already in
``corpus/clips.csv`` with the same checksum is skipped, and one with the same
clip id but a different checksum stops the import, since it would mean two
different files claiming one rally. Otherwise the rally's frames inside the clip
are found from the cuts — a frame whose mean absolute difference from the
previous one exceeds ``--cut-threshold`` starts a new shot, and the longest shot
is the rally (measured on the six USA - Brazil clips: 3.0 between ordinary
frames, 19.5-22.4 at a cut) — the file is moved to
``data/matches/<match>/clips/rally_<NNNN>.mp4``, and a row is appended to
``corpus/clips.csv`` with the labels left empty for the developer.

This is a tool, not a stage: it decodes video itself with OpenCV, imports no
stage, and writes only the corpus files and the moved footage. Nothing is
deleted; the inbox file is moved, never copied and removed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

CORPUS = Path("corpus/clips.csv")
DATA = Path("data")
RALLY = re.compile(r"rally_(\d+)\.mp4$")


def sha256(path: Path) -> str:
    """Return a file's SHA-256 as hex."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rally_frames(path: Path, threshold: float) -> tuple[int, int, int, list[int]]:
    """Return the rally's first and last frame, the frame count and the cut frames."""
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    previous = None
    cuts: list[int] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if previous is not None and float(np.abs(grey - previous).mean()) > threshold:
            cuts.append(index)
        previous = grey
        index += 1
    capture.release()
    bounds = [0] + cuts + [index]
    shots = [(bounds[i], bounds[i + 1] - 1) for i in range(len(bounds) - 1)]
    first, last = max(shots, key=lambda shot: shot[1] - shot[0])
    return first, last, index, cuts


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Import every clip in one inbox folder; 0 on success, 1 on a conflict."""
    parser = argparse.ArgumentParser(prog="python -m tools.import_clips")
    parser.add_argument("folder", type=Path, help="inbox folder of cut clips")
    parser.add_argument("--match", required=True, help="match id, e.g. jpn-oma-asia2026")
    parser.add_argument("--cut-threshold", type=float, default=12.0)
    arguments = parser.parse_args(argv)

    rows = list(csv.DictReader(CORPUS.open()))
    fields = list(rows[0].keys()) if rows else []
    by_id = {row["clip_id"]: row for row in rows}
    by_hash = {row["sha256"]: row for row in rows}

    files = sorted(arguments.folder.glob("*.mp4"))
    added = skipped = 0
    for path in files:
        match = RALLY.search(path.name)
        if match is None:
            print(f"error: no rally number in {path.name!r}", file=sys.stderr)
            return 1
        rally = int(match.group(1))
        clip_id = f"{arguments.match}/rally_{rally:04d}"
        digest = sha256(path)
        if digest in by_hash:
            skipped += 1
            continue
        if clip_id in by_id:
            print(
                f"error: {clip_id} is already in the corpus with a different file; "
                f"{path.name} not imported",
                file=sys.stderr,
            )
            return 1
        first, last, count, cuts = rally_frames(path, arguments.cut_threshold)
        target = DATA / "matches" / arguments.match / "clips" / f"rally_{rally:04d}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        row = {field: "" for field in fields}
        row.update(
            clip_id=clip_id,
            match_id=arguments.match,
            rally=str(rally),
            file=str(target.relative_to(DATA)),
            sha256=digest,
            first_frame=str(first),
            last_frame=str(last),
            notes=f"imported; {count} frames, cuts at {cuts}" if cuts else f"imported; {count} frames, no cut",
        )
        rows.append(row)
        by_id[clip_id] = row
        by_hash[digest] = row
        added += 1
        print(f"{clip_id}: frames {first}-{last} of {count}", flush=True)

    rows.sort(key=lambda row: (row["match_id"], int(row["rally"])))
    with CORPUS.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"imported {added}, skipped {skipped} already in the corpus, of {len(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
