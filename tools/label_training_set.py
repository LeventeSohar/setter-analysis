"""
Build the page the developer labels the training matches' unlabelled set directions on.

Writes ``data/derived/training_labelling/index.html`` (gitignored, beside the
footage it plays), the held-out page's layout (``tools/label_test_set.py``)
over another set of rallies, downloading ``training_labels.csv``, which belongs
in ``corpus/``. Decided by the developer 2026-12-20: the training matches'
rallies with no approved direction, labelled locally so no footage leaves the
machine.

A rally is on the page when it is from a training match (not the held-out
match), its ``set_direction`` in ``corpus/clips.csv`` is empty, its ``usable``
is not "no", and the corpus run did not flag it as the analysed team serving.
A clip the run has no row for (the import's ``CHECK:`` clips, whose cuts are
in doubt) is on the page too, played from its first frame rather than from
its rally start, since that start may be wrong.

The page shows no pipeline output: no proposed direction, no set contact, no
setter, so the labels do not lean on what FR-31 proposed. The USA matches come
first (closest to the held-out match, by the developer's focus 2026-12-20),
then Japan - Oman, each in rally order.

The labels are those of the held-out page, from the near, receiving team's
side: ``LEFT``, ``MIDDLE``, ``RIGHT``, ``NO_SET``, ``OTHER_SETTER`` and
``EXCLUDE`` (with a note; a near serve, a cut, can't tell). Nothing is written
to ``corpus/clips.csv``.

    python -m tools.label_training_set
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from tools.label_test_set import CLIPS, NEAR_SERVE, ROOT, RUN, LabellingError, _read, page

OUT = ROOT / "data" / "derived" / "training_labelling"
HELD_OUT = "jpn-usa-vnl2026"
MATCH_ORDER = ("usa-bra-vnl2026", "usa-bul-vnl2026", "jpn-oma-asia2026")
TITLE = "Training set labels"
HEADING = "Training matches: set directions to label"
INTRO = (
    "Label the zone the near (receiving) team's setter's first set goes to, from that "
    "team's side (image left is LEFT). A rally marked 'whole clip' was never run: its "
    "cuts are in doubt, so it plays from the start; exclude it if it is a near serve."
)
STORAGE_KEY = "training-set-labels"
DOWNLOAD = "training_labels.csv"


def select_rallies(
    run: Sequence[dict[str, str]], clips: Sequence[dict[str, str]], held_out: str = HELD_OUT
) -> list[dict[str, Any]]:
    """Return the training rallies to label, USA matches first, each match in rally order.

    Each item holds the clip id, the footage path relative to ``OUT``, the
    rally's first and last frame and, for a clip the run has no row for,
    ``start`` 0 and ``whole_clip`` true. A clip listed twice in either file
    and a short row are refused, and so are rally frames that are not whole
    numbers on a selected rally (a rally left off is not checked).
    """
    statuses: dict[str, str] = {}
    for row in run:
        clip, status = row.get("clip_id"), row.get("status")
        if clip is None or status is None:
            raise LabellingError(f"{RUN} has a short row: {row}")
        if clip in statuses:
            raise LabellingError(f"{RUN} lists {clip} twice")
        statuses[clip] = status
    items = []
    seen = set()
    for entry in clips:
        clip = entry.get("clip_id")
        if clip is None or entry.get("file") is None or entry.get("set_direction") is None:
            raise LabellingError(f"{CLIPS} has a short row: {entry}")
        if clip in seen:
            raise LabellingError(f"{CLIPS} lists {clip} twice")
        seen.add(clip)
        if clip.startswith(held_out + "/") or entry["set_direction"].strip():
            continue
        if (entry.get("usable") or "").strip().lower() == "no":
            continue
        status = statuses.get(clip)
        if status is not None and status.startswith(NEAR_SERVE):
            continue
        try:
            first, last = int(entry["first_frame"]), int(entry["last_frame"])
        except (TypeError, ValueError) as error:
            raise LabellingError(f"{CLIPS}: {clip} has no whole-number rally frames") from error
        item: dict[str, Any] = {
            "clip_id": clip,
            "video": os.path.relpath(ROOT / "data" / entry["file"].removeprefix("data/"), OUT),
            "first_frame": first,
            "last_frame": last,
        }
        if status is None:
            item.update(start=0.0, whole_clip=True)
        items.append(item)
    return sorted(items, key=_order)


def _order(item: dict[str, Any]) -> tuple[int, str]:
    """Sort key: the match's place in ``MATCH_ORDER`` (others after), then the clip id."""
    match = item["clip_id"].split("/")[0]
    rank = MATCH_ORDER.index(match) if match in MATCH_ORDER else len(MATCH_ORDER)
    return (rank, item["clip_id"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Write the page; 0 when written, 1 when an input is unusable."""
    try:
        run = _read(RUN, ("clip_id", "status"))
        clips = _read(CLIPS, ("clip_id", "file", "first_frame", "last_frame", "set_direction", "usable"))
        items = select_rallies(run, clips)
    except LabellingError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    text = page(items, title=TITLE, heading=HEADING, intro=INTRO, storage_key=STORAGE_KEY, download=DOWNLOAD)
    (OUT / "index.html").write_text(text, encoding="utf-8")
    whole = sum(1 for item in items if item.get("whole_clip"))
    print(f"wrote {OUT / 'index.html'}: {len(items)} rallies ({whole} played as the whole clip)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
