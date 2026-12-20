"""
Build the page the developer labels the held-out Japan - USA set directions on.

Writes ``data/derived/test_labelling/index.html`` (gitignored, beside the
footage it plays), a self-contained page that plays each rally straight from
``data/matches/`` and downloads the labels as ``test_labels.csv``, which belongs
in ``corpus/``. Decided by the developer 2026-12-20: every rally of the held-out
match (CONTEXT.md section 6) that the corpus run did not flag as the analysed
team serving, 118 of 213, labelled locally so no footage leaves the machine.

The page shows no pipeline output: no proposed direction, no set contact, no
setter. Its only use of the run is the near-serve flag that chooses the
rallies, since a USA serve has no USA set to label; a rally flagged wrongly is
missing from the page, and one not flagged that is a USA serve is excluded by
the developer on it. The rallies appear in rally order.

Each rally takes one label:

- ``LEFT``, ``MIDDLE`` or ``RIGHT``: the zone the setter's first set goes to,
  seen from USA, the near team, whose left is the image's left.
- ``NO_SET``: the setter does not set (an ace, a service error, a pass that
  goes over or out).
- ``OTHER_SETTER``: a player other than the setter sets; the rally is
  discarded (decided by the developer 2026-12-16).
- ``EXCLUDE``: anything else that makes the rally unusable (USA serves, a cut,
  can't tell), with a note.

The scoring is fixed before any label exists (CONTEXT.md section 6): the model
in force when the labels are frozen is run once; end to end, every LEFT, MIDDLE
or RIGHT rally counts, a rally the pipeline does not carry to a prediction a
miss; and the model alone, on the rallies it reaches.

    python -m tools.label_test_set
"""

from __future__ import annotations

import csv
import html
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
RUN = DERIVED / "corpus_run.csv"
CLIPS = ROOT / "corpus" / "clips.csv"
OUT = DERIVED / "test_labelling"
MATCH = "jpn-usa-vnl2026"
NEAR_SERVE = "analysed team serves"
LABELS = ("LEFT", "MIDDLE", "RIGHT", "NO_SET", "OTHER_SETTER", "EXCLUDE")


class LabellingError(Exception):
    """An input file is missing or malformed; the message names it."""


def select_rallies(
    run: Sequence[dict[str, str]], clips: dict[str, dict[str, str]], match: str = MATCH
) -> list[dict[str, Any]]:
    """Return the match's rallies the run did not flag as near serves, in rally order.

    Each item holds the clip id, the footage path relative to ``OUT`` and the
    rally's first and last frame from ``corpus/clips.csv``. A run row whose
    clip is not in ``clips.csv``, a selected clip listed twice (a flagged
    or other-match row is not checked), and a short row are refused.
    """
    items = []
    seen = set()
    for row in run:
        clip, status = row.get("clip_id"), row.get("status")
        if clip is None or status is None:
            raise LabellingError(f"{RUN} has a short row: {row}")
        if not clip.startswith(match + "/") or status.startswith(NEAR_SERVE):
            continue
        if clip in seen:
            raise LabellingError(f"{RUN} lists {clip} twice")
        seen.add(clip)
        if clip not in clips:
            raise LabellingError(f"{clip} is in the run but not in {CLIPS}")
        entry = clips[clip]
        if entry.get("file") is None:
            raise LabellingError(f"{CLIPS} has a short row for {clip}")
        try:
            first, last = int(entry["first_frame"]), int(entry["last_frame"])
        except (TypeError, ValueError) as error:
            raise LabellingError(f"{CLIPS}: {clip} has no whole-number rally frames") from error
        items.append({
            "clip_id": clip,
            "video": os.path.relpath(ROOT / "data" / entry["file"].removeprefix("data/"), OUT),
            "first_frame": first,
            "last_frame": last,
        })
    return sorted(items, key=lambda item: item["clip_id"])


TITLE = "Test set labels"
HEADING = "Japan - USA: set directions (held-out test set)"
INTRO = "Label the zone USA's setter's first set goes to, from USA's side (image left is LEFT)."
STORAGE_KEY = "test-set-labels-jpn-usa"
DOWNLOAD = "test_labels.csv"


def page(
    items: Sequence[dict[str, Any]],
    fps: float = 30.0,
    *,
    title: str = TITLE,
    heading: str = HEADING,
    intro: str = INTRO,
    storage_key: str = STORAGE_KEY,
    download: str = DOWNLOAD,
) -> str:
    """Return the labelling page for ``items`` as one HTML document.

    The keyword arguments let another set of rallies use the same page
    (``tools/label_training_set.py``); the defaults give the held-out page.
    An item's ``start`` in seconds, when given, overrides its first frame.
    """
    data = json.dumps([{**item, "start": item.get("start", item["first_frame"] / fps)} for item in items])
    buttons = "".join(
        f'<button data-label="{label}"><kbd>{key}</kbd> {html.escape(label.replace("_", " ").lower())}</button>'
        for key, label in zip("123456", LABELS)
    )
    text = (PAGE.replace("@TITLE@", html.escape(title, quote=False)).replace("@HEADING@", html.escape(heading, quote=False))
            .replace("@INTRO@", html.escape(intro, quote=False)).replace("@KEY@", json.dumps(storage_key))
            .replace("@FILE@", json.dumps(download)).replace("@FILENAME@", html.escape(download, quote=False)))
    return text.replace("@DATA@", data).replace("@BUTTONS@", buttons).replace("@COUNT@", str(len(items)))


def _read(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """Return a CSV's rows; raise ``LabellingError`` naming it when unusable."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in columns if c not in (reader.fieldnames or [])]
            if missing:
                raise LabellingError(f"{path} lacks the column(s) {', '.join(missing)}")
            return list(reader)
    except OSError as error:
        raise LabellingError(f"{path} cannot be read: {error}") from error


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Write the page; 0 when written, 1 when an input is unusable."""
    try:
        run = _read(RUN, ("clip_id", "status"))
        clips = {r["clip_id"]: r for r in _read(CLIPS, ("clip_id", "file", "first_frame", "last_frame"))}
        items = select_rallies(run, clips)
    except LabellingError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(page(items), encoding="utf-8")
    print(f"wrote {OUT / 'index.html'}: {len(items)} rallies")
    return 0


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
:root { --bg: #fafafa; --fg: #1b1b1b; --muted: #666; --line: #ddd; --accent: #1d4ed8; --done: #15803d; }
@media (prefers-color-scheme: dark) { :root { --bg: #161616; --fg: #eee; --muted: #999; --line: #333; --accent: #60a5fa; --done: #4ade80; } }
body { background: var(--bg); color: var(--fg); font: 15px/1.4 system-ui, sans-serif; margin: 0 auto; max-width: 1320px; padding: 16px; }
video { width: 100%; max-height: 72vh; background: #000; }
.bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 10px 0; }
button { font: inherit; padding: 8px 12px; border: 1px solid var(--line); background: transparent; color: var(--fg); border-radius: 6px; cursor: pointer; }
button.on { border-color: var(--accent); outline: 2px solid var(--accent); }
kbd { color: var(--muted); }
input[type=text] { font: inherit; padding: 7px; flex: 1; min-width: 200px; background: transparent; color: var(--fg); border: 1px solid var(--line); border-radius: 6px; }
.muted { color: var(--muted); }
#progress b { color: var(--done); }
</style></head><body>
<h1 style="font-size:20px;margin:0 0 4px">@HEADING@</h1>
<p class="muted" style="margin:0 0 10px">@COUNT@ rallies. @INTRO@ Keys 1-6 label, n / p next / previous, space play or pause, r replay. Labels are kept in this browser until downloaded.</p>
<div class="bar"><span id="title"></span><span id="progress" class="muted"></span></div>
<video id="v" controls muted playsinline></video>
<div class="bar">@BUTTONS@</div>
<div class="bar"><input id="note" type="text" placeholder="note (needed for exclude)">
<label class="muted">speed <select id="speed"><option>0.5</option><option>0.75</option><option selected>1</option><option>1.5</option></select></label></div>
<div class="bar"><button id="prev">previous</button><button id="next">next</button><button id="first">first unlabelled</button><button id="save">download @FILENAME@</button></div>
<script>
const ITEMS = @DATA@;
const KEY = @KEY@;
let labels = {}, i = 0;
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
function store() { try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {} }
const v = document.getElementById("v"), note = document.getElementById("note");
function show(k) {
  i = Math.max(0, Math.min(ITEMS.length - 1, k));
  const it = ITEMS[i], l = labels[it.clip_id] || {};
  v.src = it.video; v.playbackRate = +document.getElementById("speed").value;
  v.addEventListener("loadedmetadata", () => { v.currentTime = it.start; v.play(); }, { once: true });
  document.getElementById("title").textContent = `${i + 1} / ${ITEMS.length}  ${it.clip_id}${it.whole_clip ? " (whole clip)" : ""}`;
  note.value = l.note || "";
  document.querySelectorAll("[data-label]").forEach(b => b.classList.toggle("on", b.dataset.label === l.label));
  const n = ITEMS.filter(x => labels[x.clip_id] && labels[x.clip_id].label).length;
  document.getElementById("progress").innerHTML = `<b>${n}</b> of ${ITEMS.length} labelled`;
}
function label(name) {
  const it = ITEMS[i];
  if (name === "EXCLUDE" && !note.value.trim()) { note.focus(); note.placeholder = "say why, then press exclude again"; return; }
  labels[it.clip_id] = { label: name, note: note.value.trim() }; store(); show(i + 1);
}
document.querySelectorAll("[data-label]").forEach(b => b.onclick = () => label(b.dataset.label));
note.onchange = () => { const it = ITEMS[i]; if (labels[it.clip_id]) { labels[it.clip_id].note = note.value.trim(); store(); } };
document.getElementById("speed").onchange = e => { v.playbackRate = +e.target.value; };
document.getElementById("prev").onclick = () => show(i - 1);
document.getElementById("next").onclick = () => show(i + 1);
document.getElementById("first").onclick = () => { const k = ITEMS.findIndex(x => !(labels[x.clip_id] && labels[x.clip_id].label)); show(k < 0 ? i : k); };
document.getElementById("save").onclick = () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const rows = ["clip_id,label,note"].concat(ITEMS.filter(x => labels[x.clip_id]).map(x => [x.clip_id, labels[x.clip_id].label, q(labels[x.clip_id].note || "")].join(",")));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], { type: "text/csv" }));
  a.download = @FILE@; a.click();
};
document.addEventListener("keydown", e => {
  if (e.target === note) return;
  const k = "123456".indexOf(e.key);
  if (k >= 0) label(document.querySelectorAll("[data-label]")[k].dataset.label);
  else if (e.key === "n") show(i + 1); else if (e.key === "p") show(i - 1);
  else if (e.key === "r") { v.currentTime = ITEMS[i].start; v.play(); }
  else if (e.key === " ") { e.preventDefault(); v.paused ? v.play() : v.pause(); }
});
show(0);
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
