"""
Build the hand-labelling set for the keypoint and contact-timing evaluation.

Writes ``data/derived/labelling/`` (gitignored, since it holds footage): the
crops, and ``index.html``, a self-contained page the developer opens in a
browser to label them. The labels download as two CSV files that belong in
``corpus/``: ``keypoint_labels.csv`` and ``contact_labels.csv``. Decided by the
developer 2026-12-19: 60 keypoint frames and the contact marking, labelled
locally so no footage leaves the machine.

Keypoint frames
---------------
FR-32 measures the setter's keypoints only on clips the pipeline carries to a
set contact, so the frames come from USA - Brazil and USA - Bulgaria; Japan -
Oman has none. Each such clip offers two candidates where FR-32 left keypoints:
the set contact frame and ``APPROACH_OFFSET`` frames before it (0.5 s, the
setter usually on the ground). ``KEYPOINT_FRAMES`` are drawn with
``SEED``, half from each match and within a match half of each kind as far as
the candidates allow. Each crop is the setter's FR-5 box widened by
``CROP_MARGIN`` box heights on every side, the box itself outlined thinly so
the labeller knows whom to label (FR-5's box, not FR-32's keypoints, so it
hints at no joint), scaled to ``DISPLAY_HEIGHT`` px; the
manifest keeps the crop's origin and scale, so a click maps back to the full
frame at the analysis size (1280 px wide).

Contact clips
-------------
The reviewed sets (``corpus/reviewed_features.csv``) on which FR-30 also found
a contact: there both an automatic and a reviewed frame exist, and the
developer's mark is a third, independent of the ball detections both share.
Each clip shows ``WINDOW_FRAMES`` consecutive frames. The window's start is
drawn with ``SEED``, uniformly among the starts that hold the reviewed frame
and, when they are within ``WINDOW_FRAMES`` minus 3 frames of each other,
FR-30's too, neither on the window's first or last frame; so neither answer
has a fixed place in the window. A window is moved to start at frame 0 when it
would start before it, and a clip whose frames run out early keeps the frames
it has; a clip left with none is not written. The crop is a square of ``CONTACT_SQUARE`` box
heights around the setter's FR-5 box at the reviewed frame (the observation
nearest it), raised by ``CONTACT_RAISE`` box heights so the ball above his head
is in it, scaled to ``DISPLAY_HEIGHT`` px.

The scoring rules are fixed before any label exists (CONTEXT.md section 6):
a keypoint is correct within 20% of the setter's torso length (shoulder
midpoint to hip midpoint, from the labels); contact is scored as frames from
the developer's mark.

    python -m tools.labelling
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
MATCHES = ROOT / "data" / "matches"
REVIEWED = ROOT / "corpus" / "reviewed_features.csv"
RUN = DERIVED / "corpus_run.csv"
OUT = DERIVED / "labelling"

SEED = 20261219
KEYPOINT_FRAMES = 60
APPROACH_OFFSET = 15
CROP_MARGIN = 0.25
DISPLAY_HEIGHT = 480
WINDOW_FRAMES = 31
CONTACT_SQUARE = 1.8
CONTACT_RAISE = 0.35
MAX_WIDTH = 1280
OUTLINE_COLOUR = (0, 220, 255)
JOINTS = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
)


def keypoint_candidates() -> list[dict[str, Any]]:
    """Return every (clip, frame) where FR-32 left the setter's keypoints, at contact or 0.5 s before."""
    found = []
    for path in sorted(DERIVED.glob("usa-*/rally_*/dataset.json")):
        data = json.loads(path.read_text())
        contact = data.get("setContact")
        setters = [p["trackId"] for p in data["players"] if p.get("role") == "SETTER"]
        if contact is None or len(setters) != 1:
            continue
        boxes = {
            o["frameIndex"]: o["boundingBox"]
            for o in data["observations"]
            if o["trackId"] == setters[0] and o.get("keypoints")
        }
        clip = f"{path.parent.parent.name}/{path.parent.name}"
        for kind, frame in (("contact", contact), ("approach", contact - APPROACH_OFFSET)):
            if frame in boxes:
                found.append({"clip": clip, "frame": frame, "kind": kind, "box": boxes[frame]})
    return found


def choose_keypoint_frames(candidates: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Draw ``KEYPOINT_FRAMES``: half per match, within a match half per kind where possible."""
    matches = sorted({c["clip"].split("/")[0] for c in candidates})
    if not matches:
        return []
    chosen: list[dict[str, Any]] = []
    per_match = KEYPOINT_FRAMES // len(matches)
    for match in matches:
        pool = [c for c in candidates if c["clip"].startswith(match + "/")]
        by_kind = {k: [c for c in pool if c["kind"] == k] for k in ("contact", "approach")}
        for group in by_kind.values():
            rng.shuffle(group)
        take: list[dict[str, Any]] = []
        for kind in ("contact", "approach"):
            take += by_kind[kind][: per_match // 2]
        rest = [c for c in pool if c not in take]
        rng.shuffle(rest)
        take += rest[: per_match - len(take)]
        chosen += take
    return sorted(chosen, key=lambda c: (c["clip"], c["frame"]))


def contact_clips(rng: random.Random) -> list[dict[str, Any]]:
    """Return the reviewed sets FR-30 also found, each with its frame window and setter box."""
    with RUN.open(newline="") as handle:
        run = {r["clip_id"]: r for r in csv.DictReader(handle)}
    with REVIEWED.open(newline="") as handle:
        reviewed = list(csv.DictReader(handle))
    clips = []
    for row in reviewed:
        found = run.get(row["clip_id"])
        if not found or found["setter_touched"] != "True" or not row["contact_frame"]:
            continue
        review, automatic = int(row["contact_frame"]), int(found["set_contact"])
        low, high = min(review, automatic), max(review, automatic)
        if high - low > WINDOW_FRAMES - 3:
            low = high = review
        start = max(0, rng.randint(high - (WINDOW_FRAMES - 1) + 1, low - 1))
        box = setter_box(row["clip_id"], review)
        if box is None:
            continue
        clips.append({"clip": row["clip_id"], "start": start, "box": box})
    return clips


def setter_box(clip: str, frame: int) -> Optional[dict[str, float]]:
    """Return FR-10's setter's FR-5 box nearest a frame, or None (also without a dataset file)."""
    path = DERIVED / clip / "dataset.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    setters = [p["trackId"] for p in data["players"] if p.get("role") == "SETTER"]
    if len(setters) != 1:
        return None
    boxes = {o["frameIndex"]: o["boundingBox"] for o in data["observations"] if o["trackId"] == setters[0]}
    if not boxes:
        return None
    return boxes[min(boxes, key=lambda f: (abs(f - frame), f))]


def main() -> int:
    """Write the crops and the page; 0 when written."""
    import cv2  # heavy; only the writer needs it

    rng = random.Random(SEED)
    keypoint_items = choose_keypoint_frames(keypoint_candidates(), rng)
    contact_items = contact_clips(rng)
    images = OUT / "images"
    images.mkdir(parents=True, exist_ok=True)
    wanted: dict[str, set[int]] = {}
    for item in keypoint_items:
        wanted.setdefault(item["clip"], set()).add(item["frame"])
    for item in contact_items:
        wanted.setdefault(item["clip"], set()).update(range(item["start"], item["start"] + WINDOW_FRAMES))
    frames: dict[tuple[str, int], Any] = {}
    for clip, indices in sorted(wanted.items()):
        match, rally = clip.split("/")
        capture = cv2.VideoCapture(str(MATCHES / match / "clips" / f"{rally}.mp4"))
        index = 0
        last = max(indices)
        while index <= last:
            ok, image = capture.read()
            if not ok:
                break
            if index in indices:
                if image.shape[1] > MAX_WIDTH:
                    height = round(image.shape[0] * MAX_WIDTH / image.shape[1])
                    image = cv2.resize(image, (MAX_WIDTH, height), interpolation=cv2.INTER_AREA)
                frames[(clip, index)] = image
            index += 1
        capture.release()

    def crop(
        image: Any, x0: float, y0: float, x1: float, y1: float, name: str,
        outline: Optional[dict[str, float]] = None,
    ) -> dict[str, float]:
        if outline is not None:
            image = image.copy()
            cv2.rectangle(
                image,
                (round(outline["x"]), round(outline["y"])),
                (round(outline["x"] + outline["width"]), round(outline["y"] + outline["height"])),
                OUTLINE_COLOUR, 1,
            )
        height, width = image.shape[:2]
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(width, int(x1)), min(height, int(y1))
        part = image[y0:y1, x0:x1]
        scale = DISPLAY_HEIGHT / part.shape[0]
        part = cv2.resize(part, (round(part.shape[1] * scale), DISPLAY_HEIGHT), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(images / name), part, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return {"x0": x0, "y0": y0, "scale": scale}

    manifest: dict[str, list[dict[str, Any]]] = {"keypoints": [], "contacts": []}
    for number, item in enumerate(keypoint_items, start=1):
        image = frames.get((item["clip"], item["frame"]))
        if image is None:
            continue
        b, m = item["box"], CROP_MARGIN * item["box"]["height"]
        name = f"k{number:02d}.jpg"
        place = crop(
            image, b["x"] - m, b["y"] - m, b["x"] + b["width"] + m, b["y"] + b["height"] + m, name,
            outline=b,
        )
        manifest["keypoints"].append(
            {"id": f"k{number:02d}", "clip": item["clip"], "frame": item["frame"], "kind": item["kind"],
             "image": f"images/{name}", **place}
        )
    for number, item in enumerate(contact_items, start=1):
        b = item["box"]
        side = CONTACT_SQUARE * b["height"]
        cx, cy = b["x"] + b["width"] / 2, b["y"] + (0.5 - CONTACT_RAISE) * b["height"]
        entry = {"id": f"c{number:02d}", "clip": item["clip"], "start": item["start"], "images": []}
        for offset in range(WINDOW_FRAMES):
            image = frames.get((item["clip"], item["start"] + offset))
            if image is None:
                break
            name = f"c{number:02d}_{offset:02d}.jpg"
            crop(image, cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2, name)
            entry["images"].append(f"images/{name}")
        if entry["images"]:
            manifest["contacts"].append(entry)
    page = PAGE.replace("__MANIFEST__", json.dumps(manifest)).replace("__JOINTS__", json.dumps(JOINTS))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(
        f"wrote {len(manifest['keypoints'])} keypoint frames and {len(manifest['contacts'])} "
        f"contact clips to {OUT.relative_to(ROOT)}/index.html"
    )
    return 0


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Setter labelling</title>
<style>
:root { --bg:#f6f6f4; --fg:#1d1d1b; --muted:#6b6b66; --line:#d8d8d2; --accent:#1f6feb; --mark:#e5484d; --ok:#2f9e44; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ececea; --muted:#a3a39c; --line:#3a3a36; --accent:#58a6ff; --mark:#ff6b6b; --ok:#69db7c; } }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.45 system-ui, sans-serif; }
header { display:flex; gap:12px; align-items:center; padding:12px 16px; border-bottom:1px solid var(--line); flex-wrap:wrap; }
header h1 { font-size:17px; margin:0 12px 0 0; }
button { font:inherit; padding:6px 12px; border:1px solid var(--line); background:transparent; color:var(--fg); border-radius:6px; cursor:pointer; }
button.on { border-color:var(--accent); color:var(--accent); }
main { padding:16px; display:flex; gap:24px; flex-wrap:wrap; }
.stage { position:relative; display:inline-block; }
.stage img { display:block; max-width:min(92vw, 900px); height:auto; cursor:crosshair; user-select:none; }
.dot { position:absolute; width:12px; height:12px; margin:-6px 0 0 -6px; border-radius:50%; background:var(--mark); border:2px solid #fff; pointer-events:none; }
.dot span { position:absolute; left:14px; top:-4px; font-size:11px; color:#fff; text-shadow:0 0 3px #000; white-space:nowrap; }
.side { min-width:240px; max-width:360px; }
.side li.now { font-weight:600; color:var(--accent); }
.side li.done { color:var(--muted); }
.muted { color:var(--muted); }
.row { display:flex; gap:8px; flex-wrap:wrap; margin:10px 0; }
</style></head><body>
<header><h1>Setter labelling</h1>
<button id="tk">Keypoints</button><button id="tc">Contact</button>
<span id="progress" class="muted"></span>
<span style="flex:1"></span>
<button id="dlk">Download keypoint_labels.csv</button><button id="dlc">Download contact_labels.csv</button>
</header>
<main><div class="stage" id="stage"><img id="img" alt=""></div><div class="side" id="side"></div></main>
<script>
const M = __MANIFEST__, JOINTS = __JOINTS__;
const KEY = "setter-labelling-v1";
let S = { mode: "keypoints", k: 0, c: 0, frame: 0, kp: {}, ct: {} };
try { const saved = JSON.parse(localStorage.getItem(KEY) || "null"); if (saved) S = Object.assign(S, saved); } catch (e) {}
function save() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {} }
const img = document.getElementById("img"), stage = document.getElementById("stage"), side = document.getElementById("side");
function label(j) { return j.replace("_", " "); }
function render() {
  document.getElementById("tk").className = S.mode === "keypoints" ? "on" : "";
  document.getElementById("tc").className = S.mode === "contacts" ? "on" : "";
  stage.querySelectorAll(".dot").forEach(d => d.remove());
  const kd = M.keypoints.filter(i => (S.kp[i.id] || []).length === JOINTS.length).length;
  const cd = M.contacts.filter(i => S.ct[i.id]).length;
  document.getElementById("progress").textContent = `keypoints ${kd}/${M.keypoints.length} · contact ${cd}/${M.contacts.length}`;
  if (S.mode === "keypoints") {
    const it = M.keypoints[S.k], marks = S.kp[it.id] || [];
    img.src = it.image;
    img.onload = () => {
      const r = img.clientWidth / img.naturalWidth;
      marks.forEach((m, n) => { if (m.visible) { const d = document.createElement("div"); d.className = "dot";
        d.style.left = (m.x - it.x0) * it.scale * r + "px"; d.style.top = (m.y - it.y0) * it.scale * r + "px";
        d.innerHTML = "<span>" + label(JOINTS[n]) + "</span>"; stage.appendChild(d); } });
    };
    side.innerHTML = `<p><b>${it.id}</b> · ${S.k + 1} of ${M.keypoints.length}<br><span class="muted">${it.clip} · frame ${it.frame}</span></p>
      <p class="muted">Label the player in the thin yellow box. Click each joint in order, at its centre. Left and right are the player's own (seen from behind, his left is on the image's left). Press N or the button when a joint is hidden.</p>
      <ol>${JOINTS.map((j, n) => `<li class="${n === marks.length ? "now" : n < marks.length ? "done" : ""}">${label(j)}${n < marks.length && !marks[n].visible ? " · not visible" : ""}</li>`).join("")}</ol>
      <div class="row"><button id="nv">Not visible (N)</button><button id="undo">Undo (Z)</button></div>
      <div class="row"><button id="prev">Previous (←)</button><button id="next">Next (→)</button></div>`;
    document.getElementById("nv").onclick = () => mark(null);
    document.getElementById("undo").onclick = undo;
    document.getElementById("prev").onclick = () => move(-1);
    document.getElementById("next").onclick = () => move(1);
  } else {
    const it = M.contacts[S.c], chosen = S.ct[it.id];
    S.frame = Math.max(0, Math.min(it.images.length - 1, S.frame));
    img.src = it.images[S.frame]; img.onload = null;
    side.innerHTML = `<p><b>${it.id}</b> · ${S.c + 1} of ${M.contacts.length}<br><span class="muted">${it.clip}</span></p>
      <p style="font-size:22px">frame ${it.start + S.frame}</p>
      <p class="muted">The setter is near the middle of the picture. Step with ← and →. Press Enter on the first frame where the ball touches the setter's hands; "Can't tell" if the ball or his hands are hidden.</p>
      <div class="row"><button id="back">← frame</button><button id="fwd">frame →</button></div>
      <div class="row"><button id="pick">This is the first contact (Enter)</button><button id="cant">Can't tell</button></div>
      <p>${chosen ? (chosen.frame === "" ? "marked: can't tell" : "marked: frame " + chosen.frame) : '<span class="muted">not marked yet</span>'}</p>
      <div class="row"><button id="prev">Previous clip</button><button id="next">Next clip</button></div>`;
    document.getElementById("back").onclick = () => step(-1);
    document.getElementById("fwd").onclick = () => step(1);
    document.getElementById("pick").onclick = () => choose(String(it.start + S.frame));
    document.getElementById("cant").onclick = () => choose("");
    document.getElementById("prev").onclick = () => move(-1);
    document.getElementById("next").onclick = () => move(1);
  }
  save();
}
function mark(ev) {
  const it = M.keypoints[S.k], marks = S.kp[it.id] = S.kp[it.id] || [];
  if (marks.length >= JOINTS.length) return;
  if (ev) {
    const r = img.getBoundingClientRect(), k = img.naturalWidth / img.clientWidth;
    marks.push({ x: it.x0 + (ev.clientX - r.left) * k / it.scale, y: it.y0 + (ev.clientY - r.top) * k / it.scale, visible: true });
  } else marks.push({ x: "", y: "", visible: false });
  render();
}
function undo() { const it = M.keypoints[S.k]; (S.kp[it.id] || []).pop(); render(); }
function step(d) { S.frame += d; render(); }
function choose(v) { S.ct[M.contacts[S.c].id] = { frame: v }; render(); }
function move(d) {
  if (S.mode === "keypoints") S.k = Math.max(0, Math.min(M.keypoints.length - 1, S.k + d));
  else { S.c = Math.max(0, Math.min(M.contacts.length - 1, S.c + d)); S.frame = 0; }
  render();
}
img.addEventListener("click", ev => { if (S.mode === "keypoints") mark(ev); });
document.getElementById("tk").onclick = () => { S.mode = "keypoints"; render(); };
document.getElementById("tc").onclick = () => { S.mode = "contacts"; render(); };
document.addEventListener("keydown", ev => {
  if (S.mode === "keypoints") {
    if (ev.key === "n" || ev.key === "N") mark(null);
    else if (ev.key === "z" || ev.key === "Z" || ev.key === "Backspace") undo();
    else if (ev.key === "ArrowRight") move(1); else if (ev.key === "ArrowLeft") move(-1);
  } else {
    if (ev.key === "ArrowRight") step(1); else if (ev.key === "ArrowLeft") step(-1);
    else if (ev.key === "Enter") choose(String(M.contacts[S.c].start + S.frame));
  }
});
function download(name, rows) {
  const text = rows.map(r => r.map(v => /[",\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : v).join(",")).join("\n") + "\n";
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" })); a.download = name; a.click();
}
document.getElementById("dlk").onclick = () => {
  const rows = [["item", "clip_id", "frame", "kind", "joint", "visible", "x", "y"]];
  M.keypoints.forEach(it => (S.kp[it.id] || []).forEach((m, n) => rows.push([it.id, it.clip, it.frame, it.kind, JOINTS[n], m.visible ? 1 : 0,
    m.visible ? m.x.toFixed(1) : "", m.visible ? m.y.toFixed(1) : ""])));
  download("keypoint_labels.csv", rows);
};
document.getElementById("dlc").onclick = () => {
  const rows = [["item", "clip_id", "contact_frame"]];
  M.contacts.forEach(it => { if (S.ct[it.id]) rows.push([it.id, it.clip, S.ct[it.id].frame]); });
  download("contact_labels.csv", rows);
};
render();
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
