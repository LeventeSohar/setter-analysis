# `src/court` — court line detection (FR-4)

Takes several frames from one clip and returns the court's painted lines, each
labelled with the `CourtLine` it is, plus the camera model it fitted.
`CourtCalibration` (FR-6/7) intersects the four corner lines for the court
corners and from those the homography.

## Input

Frames from one clip, and the frame size. The caller chooses which frames —
sampling policy belongs to the runner (FR-21), not here.

## Output

A `CourtDetection`:

| Field | Meaning |
|---|---|
| `lines` | `CourtLine` to the segment representing it; absent means not identified |
| `support` | per line, the fraction of frames it appeared in |
| `model` | the fitted camera, or None; `predicted_y` places lines it never saw |
| `rejected` | every segment that was not called a court line |
| `confidence` | the smallest of coverage, weakest support, and fit agreement |
| `is_resolved` | all four corner lines found, which is what FR-6/7 needs |
| `notes` | why anything was rejected or missing |

## Why it works this way

**There is no homography yet.** Candidates cannot be checked against where a
court line "should be" in the image, because that mapping is what FR-6/7 is
still to compute. What is available is projective structure: the five cross
lines sit at distances `CourtModel` declares, and a pinhole camera maps
distance to image row as `y = a + b / (c + distance)`. Four lines determine
that model; the rest either agree or do not.

**The net impersonates the far baseline.** Its lower edge hangs about 1.4 m
above the floor at the centre line's depth, and from a camera behind the
baseline it projects within 17 px of the far baseline — measured on
rally_0001. It is longer, straighter and never occluded, so every
length-and-angle test prefers it to the real line. Only the camera model
rejects it: taken as the far baseline it costs 3.9 px of residual where the
true line costs 0.5 px, and against a model fitted without it, 17 px.

**The camera is static, so frames are free evidence.** Players move; the far
baseline is occluded in some frames and clear in others, while the net edge is
identical in all of them. A line appearing in most frames is structure; one
appearing in a few is a limb. This is the settled "detect the court once per
clip" decision finally being used.

## How a line is reassembled

A Hough transform returns a painted line as fragments, differently in every
frame. Two details here were each a bug first:

- **Cross lines group by image row; side lines group by `rho`.** The midpoints
  of fragments of a steep line are spread along it, so they never group — the
  reference clip's left sideline had midpoints spread over 93 px against a
  14 px tolerance. `rho`, the perpendicular distance from the origin, is the
  same for every piece of one line. But for a near-horizontal line `rho` is a
  small angle multiplied by a large x, so it moves several pixels for a tilt
  invisible to the eye; there the row is steadier.
- **A fragment joins a group by its distance to the group's centre, not to the
  last member added.** Chained to the last member, 2149 fragments a few pixels
  apart walked one group across four court lines and the net.

Length is then checked on the reassembled extent, never on a fragment. Filtered
per fragment, the sidelines of a drawn test court were discarded at 124–176 px
against a 192 px minimum while the real lines were 466 px long.

## Config keys

Classification: `court.min_line_length_fraction`, `court.max_cross_angle_degrees`,
`court.min_side_angle_degrees`, `court.merge_tolerance_pixels`,
`court.min_frame_support`, `court.max_fit_residual_pixels`.

The OpenCV detector reads its own five: `court.canny_low`, `court.canny_high`,
`court.hough_threshold`, `court.hough_min_length_pixels`,
`court.hough_max_gap_pixels`.

All are **starting values tuned against one clip**, not validated thresholds.
`max_fit_residual_pixels` is the one that matters: at 2.5 px it accepts the real
court at 1.08 px and rejects the net edge at 3.9 px, which is a narrower margin
than it looks.

## The seam

`CourtDetector` holds no detection code. It talks to a `LineDetector`:

```python
class LineDetector(Protocol):
    def detect(self, image: Any) -> tuple[LineSegment, ...]: ...
```

`hough.py` holds the one OpenCV implementation and is the only module here that
imports `cv2` (NFR-R2). `classify` takes already-detected segments, so the whole
classification — the part the thesis argues about — is tested with no image, no
OpenCV and no numpy (NFR-R8). `perspective.py` is pure Python for the same
reason.

## Reports, does not raise

A clip with no recognisable court is what this stage exists to notice, so it
returns a detection with `is_resolved=False` and notes. Only bad wiring raises:
a zero frame size, or a missing OpenCV when no detector was supplied. Same split
as FR-1 and FR-9.

A line the model can place but did not see is reported in `missing`, never in
`lines`. `predicted_y` is inference; FR-6/7 may use it as a correspondence
provided it records that it did.

## CLI

```
python -m src.court FRAME [FRAME ...] [--config FILE] [--output FILE]
```

Takes stills, not a clip: composing `RallyClip` with this stage is the runner's
job, and importing it here would be an import between stages (NFR-R6). Extract
frames first.

Exit codes: `0` all four corner lines found, `1` a frame or the config could not
be read, `2` read but no court resolved.

## Measured on the reference clip, 2026-11-25

21 frames of rally_0001, sampled evenly:

| | |
|---|---|
| lines identified | 7 of 7 |
| camera model residual | 1.08 px |
| frame support | 100% on every line |
| confidence | 0.569, capped by the fit |
| rejected as off the floor plane | the net's lower edge at y=321, 17 px from the far baseline; five more at 20–91 px |

With the far baseline withheld, the model places it at y=342.6; detected, it is
at y=338.