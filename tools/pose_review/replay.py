"""Silent half-speed replay with both pose estimates held at contact."""

import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .render import FAINT, GOLD, MINT, NAVY, WHITE, label, panel


def replay(results, cfg, data, out):
    """Render one clip per reviewed rally and concatenate in rotation order."""
    files = []
    for r, img in results:
        review = r.get("direction_review")
        if not review:
            continue
        rot, f = r["rotation"], r["frame"]
        match, rally = r["clip"].split("/")
        cap = cv2.VideoCapture(str(data / "matches" / match / "clips" / f"{rally}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps:
            cap.release()
            raise ValueError(f"Unable to read {rally}")
        canvas = Image.new("RGB", (1600, 720), NAVY)
        d = ImageDraw.Draw(canvas)
        label(d, (24, 24), f"R{rot}    /    Rally {rally[-4:]}", 32, MINT, True)
        label(
            d,
            (452, 30),
            "APPROVED SET" if review.get("status") == "approved" else "PROPOSED SET",
            22,
            FAINT,
            True,
        )
        label(d, (664, 22), review["zone"], 36, GOLD, True)
        label(d, (1010, 29), f"Setter at contact    /    Frame {f}", 25, WHITE, True)
        for key, x, name in [
            ("yolo", 1010, "YOLOv8m-pose"),
            ("mediapipe", 1308, "MediaPipe Heavy"),
        ]:
            label(d, (x, 118), name, 23, WHITE, True)
            canvas.paste(
                panel(r, img, key, cfg["min_score"]).resize((272, 408)), (x, 161)
            )
        label(d, (1010, 600), "Solid joints meet the score cutoff.", 21, FAINT)
        label(d, (1010, 640), "Hollow joints fall below it.", 21, FAINT)
        label(
            d,
            (24, 649),
            "0.5x replay     /     Attack zone from the USA side facing the net",
            23,
            WHITE,
        )
        base = np.array(canvas)
        path = out / f"rotation_{rot}.mp4"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x720",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        end = review["attack_view"] + round(fps * 0.4)
        try:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for i in range(end + 1):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Missing frame {i} of {rally}")
                    if i < f - round(fps):
                        continue
                    a = base.copy()
                    a[84:624, 24:984] = cv2.resize(
                        frame, (960, 540), interpolation=cv2.INTER_AREA
                    )[:, :, ::-1]
                    tag = (
                        "SET CONTACT"
                        if i == f
                        else "ATTACK"
                        if i == review["attack_view"]
                        else ""
                    )
                    if tag:
                        cv2.rectangle(a, (24, 84), (983, 623), (255, 203, 72), 4)
                        cv2.putText(
                            a,
                            tag,
                            (745, 672),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.84,
                            (255, 203, 72),
                            2,
                            cv2.LINE_AA,
                        )
                    proc.stdin.write(a.tobytes() * (round(fps * 0.8) if tag else 2))
            if proc.returncode:
                raise RuntimeError(f"ffmpeg failed on {rally}")
        finally:
            cap.release()
        files.append(path.name)
    if files:
        listing = out / "replays.txt"
        listing.write_text("".join(f"file '{name}'\n" for name in files))
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out / "set-directions.mp4"),
            ],
            check=True,
        )
