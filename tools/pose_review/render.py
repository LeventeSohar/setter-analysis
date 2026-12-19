"""Draw the two observations on identical windows of the original RGB frame."""

from math import cos, radians, sin

from PIL import Image, ImageDraw, ImageFont

NAVY = "#0c2032"
MINT = "#64f3c1"
WHITE = "#f6fafc"
BLUE = "#4edbff"
GOLD = "#ffcb48"
FAINT = "#a6bece"
YOLO = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]
MP = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
]
for i in [0, 1]:
    MP.extend(
        (a + i, b + i)
        for a, b in [
            (11, 13),
            (13, 15),
            (15, 17),
            (15, 19),
            (15, 21),
            (17, 19),
            (23, 25),
            (25, 27),
            (27, 29),
            (29, 31),
            (27, 31),
        ]
    )


def label(d, xy, string, size, color=WHITE, bold=False):
    """Use macOS Arial with a portable fallback."""
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial"
            + (" Bold" if bold else "")
            + ".ttf",
            size,
        )
    except OSError:
        font = ImageFont.load_default(size=size)
    d.text(xy, string, font=font, fill=color, anchor="lt")


def panel(r, img, key, threshold):
    """Use image coordinates directly. Hide unreliable edges and mark uncertain joints."""
    x, y, w, h = r["crop"]
    side = round(max(h, w * 1.5) / 1.5)
    ox, oy = round(x + w / 2 - side / 2), round(y + h / 2 - side * 0.75)
    im = (
        Image.fromarray(img[:, :, ::-1])
        .crop((ox, oy, ox + side, oy + side * 1.5))
        .resize((400, 600))
    )
    d = ImageDraw.Draw(im)
    pts = [((u - ox) * 400 / side, (v - oy) * 400 / side, s) for u, v, s in r[key]]
    if not pts:
        label(d, (20, 20), "Pose unresolved", 22, GOLD, True)
        return im
    is_mp = key == "mediapipe"
    for a, b in MP if is_mp else YOLO:
        if min(pts[a][2], pts[b][2]) < threshold:
            continue
        coords = [pts[a][:2], pts[b][:2]]
        color = (
            GOLD
            if (a, b) in ([(11, 12), (23, 24)] if is_mp else [(5, 6), (11, 12)])
            else BLUE
        )
        d.line(coords, NAVY, width=8)
        d.line(coords, color, width=4)
    for i, (u, v, s) in enumerate(pts):
        radius = 4 if i < (11 if is_mp else 5) else 6
        if s < threshold:
            d.circle((u, v), radius, outline="#b8bfca", width=2)
        else:
            d.circle((u, v), radius, fill=MINT, outline=NAVY, width=2)
    if r["ball"]:
        ball = r["ball"]
        d.circle(
            ((ball["x"] - ox) * 400 / side, (ball["y"] - oy) * 400 / side),
            15 * 400 / side,
            outline="#ff852e",
            width=4,
        )
    return im


def render(results, cfg, out):
    """Write a separate comparison per rotation and a two-column contact sheet."""
    sheet = Image.new("RGB", (1800, 194 + (len(results) + 1) // 2 * 888), NAVY)
    d = ImageDraw.Draw(sheet)
    label(d, (36, 29), "Set direction review", 48, WHITE, True)
    label(
        d,
        (36, 98),
        "ATTACK ZONE   /   USA FACING THE NET",
        19,
        MINT,
        True,
    )
    label(
        d,
        (798, 34),
        "Solid joints meet the score cutoff. Hollow joints fall below it.",
        24,
    )
    label(
        d,
        (798, 76),
        "Orange ring = ball     /     Yellow = shoulders and hips",
        22,
        FAINT,
    )
    label(
        d,
        (798, 113),
        "Yaw estimates body facing. 0° points to the net. Negative turns left.",
        21,
        FAINT,
    )
    for idx, (r, img) in enumerate(results):
        tile = Image.new("RGB", (856, 864), "#173348")
        t = ImageDraw.Draw(tile)
        label(t, (20, 19), f"R{r['rotation']}", 37, MINT, True)
        label(
            t,
            (100, 25),
            f"Rally {r['clip'][-4:]}    /    Frame {r['frame']}    /    {r['seconds']:.2f} s",
            23,
            WHITE,
            True,
        )
        yaw = r["facing"]["yaw_deg"]
        if yaw is not None:
            angle = radians(yaw)
            t.circle((652, 35), 24, outline=FAINT, width=2)
            t.line(
                [(652, 35), (652 + 21 * sin(angle), 35 - 21 * cos(angle))],
                MINT,
                width=5,
            )
            t.circle((652 + 21 * sin(angle), 35 - 21 * cos(angle)), 4, fill=MINT)
            label(t, (692, 25), f"Yaw {yaw:+.0f}°", 22, MINT, True)
        for key, x, title in [
            ("yolo", 20, "YOLOv8m-pose"),
            ("mediapipe", 436, "MediaPipe Heavy"),
        ]:
            label(t, (x, 77), title, 21, WHITE, True)
            n = sum(s >= cfg["min_score"] for _, _, s in r[key])
            label(t, (x + 320, 77), f"{n} / {len(r[key])}", 20, FAINT)
            tile.paste(panel(r, img, key, cfg["min_score"]), (x, 110))
        review = r.get("direction_review", {})
        t.rectangle((20, 724, 836, 774), fill=NAVY)
        label(
            t,
            (36, 740),
            "APPROVED SET" if review.get("status") == "approved" else "PROPOSED SET",
            19,
            FAINT,
            True,
        )
        label(t, (228, 735), review.get("zone", "UNREVIEWED"), 28, GOLD, True)
        if review:
            label(
                t,
                (550, 740),
                f"Attack view   /   Frame {review['attack_view']}",
                18,
                WHITE,
            )
        label(t, (20, 790), r["note"], 17, WHITE)
        label(
            t,
            (20, 830),
            f"Cutoff {cfg['min_score']}   /   YOLO confidence and MediaPipe visibility differ.   /   Experimental yaw",
            17,
            FAINT,
        )
        tile.save(out / f"rotation_{r['rotation']}.png")
        sheet.paste(tile, (32 + idx % 2 * 880, 170 + idx // 2 * 888))
    sheet.save(out / "comparison.png")
