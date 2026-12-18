src/detect — PlayerDetector (FR-2)

Finds the people standing on the court in each frame and places their feet in court metres.

Why this is not just "run YOLO"

Running the model is the easy part. The work is deciding which of the twenty-odd people in a broadcast frame are on the court, and confidence cannot answer that. Measured on the reference clip: a spectator scores 0.60, a court player scores 0.38. No threshold separates them. A larger model does not help either — yolov8n through yolov8l all find nine to eleven people on the court, and differ only in how much of the crowd they find. Raising the inference resolution to 1280 found fewer players, not more.

What separates them is where they are standing. Project a box's bottom-centre point through FR-6/7's transform and keep what lands on the court. On the reference clip that turns 24 detected people into 10, and the six on the near side are exactly the six players of the analysed team.

So this stage needs a calibration, which is the reverse of the dependency the stage order suggests.

Input

Images, and the 3x3 image-to-court transform as plain data — the dataset schema's own vocabulary, so no stage is imported (NFR-R6). Optionally the frame indices the images came from, because sampled stills are not frames 0, 1, 2 of the clip they were cut from.

A Detector is injected, or the YOLO seam is imported lazily. The Protocol has one method, people(image) -> [(Rect, confidence)], so tests inject a stub and need no model, no weights and no network.

Output

A DetectionResult: the Detections kept, each with its frame index, image box, confidence and court position — plus counts of everything discarded, by reason, and notes.

The counts are not decoration. A frame where the crowd was kept and a frame where the players were dropped both produce "ten detections", and only the reasons tell them apart.

What it deliberately does not do

It does not assign teams or sides. Splitting near from far is one comparison against net_y, but team membership is FR-8's and it is not only geometry: ball retrievers and referees walk onto the court, and on the reference clip one frame yields seven people on the near side. Only jersey colour tells those from players.

It does not track. A detection belongs to one frame and has no identity; FR-5 joins them.

Continuations

Behind the far baseline an advertising board can hide a person's legs. On rally_0011 the server stands in front of it until he jumps; airborne, his box ends at the board's top edge, projecting 29 m out among seated spectators whose boxes end on the same row. One frame cannot tell them apart; a track can, because he was kept a moment earlier. So a box dropped for lying past the far margin, whose bottom edge sits on the occluding edge and which lies within the court's width, is returned in continuations, never in detections. FR-5 may use one only to extend a track it already has. Its court position is the board's edge, not a foot.

The edge is found per call: the bottom row on which far-side boxes past the margin pile up in the most frames, ties going to the densest row. Row 176-177 on rally_0011 (every detected server box from frame 133 to 147 is a continuation, his raised hand at 139), row 209 on rally_0001, in 97-100% of frames on both.

The ball (FR-3, ball.py, 2026-12-14)

The ball is found by its own stage in this component, because it uses the same YOLO seam (yolo.py, balls()) and no stage may import another. Deferred until then because YOLO's sports ball class found zero to one ball per still at FR-2's confidence; asked for that class at ball.min_confidence (0.05) on consecutive frames it finds the ball in 49-98% of the frames after serve contact on the six rotation clips, as a smooth arc among noise (a static object found frame after frame; faint hits near the floor). BallTracker joins candidates into paths: a path takes a candidate within ball.max_speed_pixels_per_second, cheapest pair first (one ball, the rest noise); it closes after ball.max_gap_seconds unseen, never filling a gap; it is kept with ball.min_track_points points spanning ball.min_track_travel_pixels. Before that, given the frame's person boxes (the composition root passes FR-2's, at detector.confidence), a candidate is dropped when the body in front of it, the box holding it that reaches lowest in the image, holds it within ball.feet_band_box_heights of its bottom: YOLO's ball class finds shoes, USA - Bulgaria's neon ones in a median 24% of a clip's positions (2026-12-16). Only the body in front, because the ball above the setter's head can sit at a far player's feet behind him. Where two kept paths overlap in time, the lower one's runs reaching into the overlap are cut when every point is within ball.feet_band_box_heights of a box's bottom, above or below: where ball and shoe cannot be told apart the higher is the ball (2026-12-16, rally_0072). Each frame's position is the longest kept path's point there; a frame inside a better path's span where that path has no point stays empty, rather than take a lesser path's point (2026-12-16: on USA - Bulgaria's rally_0152 a shoe path's point at the floor filled a gap in the ball's flight at the set, and FR-30 read no setter contact). Positions are image pixels: the ball is off the plane the calibration maps, and frames[].ballPosition is documented so in schema 0.3.0.

python -m src.detect frames... --dataset d.json --ball --first-index N [--write out.json] runs it; exit 0 when the ball is placed in any frame, 2 when in none.

On the six clips, contact to 4 s after: coverage 24-79%; the path's lowest point between a fall and a rise sits at the set on rotation_2 (194), rotation_5 (198) and rotation_6 (213). The set contact itself is read off the paths by a later stage.

The setter's body before the set (FR-32, pose.py, 2026-12-16)

Lives here for the reason FR-3 does: it uses this component's YOLO seam (yolo.py, YoloPose, a pose model, yolov8m-pose.pt). It reads FR-10's setter and FR-30's set contact from a dataset and measures the setter's 17 keypoints (COCO order, image pixels, each with its confidence) on every frame from pose.window_seconds before the contact up to and including it, writing them on his observations (schema 0.6.0, observations[].keypoints). The setter's pose is the one whose box overlaps his observed box by at least pose.min_box_overlap, by intersection over union, when no other pose's does; two over it is a setter overlapping another player and leaves the frame unmeasured. Measured on the 18 USA - Brazil sets over the second before each: a pose for all 499 frames with a setter box, the best overlap 0.64-0.99, the runner-up at most 0.60 (p99 0.48); the weakest of his shoulder, elbow and wrist points 0.54 or more in 95% of frames. On rally_0031 the written keypoints sit on #11 from his approach to the ball at his hands, checked by eye. It computes no feature and no direction.

python -m src.detect frames... --dataset d.json --pose --first-index N [--write out.json] runs it; the frames are consecutive and must cover the window. Exit 0 when any frame was measured, 2 when none was.

Config
Key	Meaning
detector.confidence	below this a box is not considered. 0.2 — low on purpose, see above
detector.min_box_height_pixels	150. The camera is low, so a player's height in pixels barely changes with depth (185-297 px right across the court) while background people measure 55-166 px
detector.court_margin_metres	2.0. How far outside the court feet may land and still count
detector.far_margin_metres	8.0. The same, behind the far baseline only, where a jump-server's feet project several metres back
detector.occluder_row_tolerance_pixels	5.0. How close a box's bottom edge must be to the occluding edge to be a continuation; rally_0011's pile-up spans about +-4.8 px
detector.min_occluder_frame_fraction	0.5. How many of the frames must have a box ending on a row for it to be an occluding edge; measured 0.97-1.00

ball.min_confidence	0.05. Ball boxes at or above it are candidates (FR-3)
ball.max_speed_pixels_per_second	1800. Fastest a path may move; the ball's arcs move 150-1050 px/s
ball.max_gap_seconds	0.17. A path unseen for longer is closed
ball.min_track_points	6. Fewest points in a kept path
ball.min_track_travel_pixels	60. Least span of a kept path; a static object moves 0-2 px
ball.feet_band_box_heights	0.1. A candidate this near the bottom of the body in front is a shoe; a run of path points this near any box's bottom, above or below, under another path is shoes

pose.window_seconds	1.0. The setter is measured this long before the set contact, through it (FR-32)
pose.min_confidence	0.1. The pose model's people at or above it are considered
pose.min_box_overlap	0.5. The setter's pose overlaps his box this much and no other pose does

All are starting values from one to six clips. min_box_height_pixels is resolution-dependent and would be wrong at 1080p; see CONTEXT.md section 12.

Detection quality, measured

Across twenty stills of the reference clip, with the filter above:

	
People detected per frame	18-27
Kept as on-court	7-13
Exactly six on the near side	11 of 20 frames
Frames 0 to 176 (serve and serve receive)	six, every frame
Frames 198 onward (rally)	4 to 7

This matters more than the average. "Six players or nothing" is a settled decision, and the stage that needs six — FR-9's serve-receive window — reads exactly the frames where six are there. Detection degrades mid-rally when players jump and overlap, and that is FR-5's problem to bridge.

The one frame yielding seven is a ball retriever walking on.

A player in the air has no court position

The court position is the box's bottom-centre projected onto the floor plane, and a jumping player's box bottom is not on the floor. On frame 132 of the reference clip the server is mid jump-serve and his feet project metres from where he took off, so he falls outside the margin and is dropped — correctly here, since he is behind the far baseline anyway, but for the wrong reason.

This is a floor homography, so there is no way to recover the take-off point from one box: height above the floor and distance along it are the same direction in the image. It matters for a spiker and a jump-setter, and it does not matter for the two windows section 13 depends on — serve receive, where everyone is standing, and the setter's approach, which is run not jumped. FR-5 should treat a sudden jump in court position as a jump in the air rather than movement.

CLI
python -m src.detect data/derived/<match>/rally_<NNNN>/stills/*.png --dataset clip.json

The transform comes from a dataset file rather than from FR-6/7 directly, because no CLI may import another stage — and because the dataset file is how stages are meant to communicate. Exit 0 when people were found on the court, 2 when the frames were read and nobody was, 1 when a file or the config would not load.

Files
File	Holds
detector.py	PlayerDetector, Detection, DetectionResult, the Detector Protocol
yolo.py	YoloDetector and YoloPose — the only module here importing ultralytics
ball.py	BallTracker, FR-3
pose.py	SetterPose, PoseResult, apply_pose, FR-32
cli.py	main and describe; the composition root
__init__.py	the stage and its vocabulary, never the model
The weights are a reproducibility hole

ultralytics downloads yolov8m.pt (~50 MB) from GitHub on first use and caches it outside the repository. It is not in git, not versioned by anything this project controls, and the detections depend on it entirely. For a thesis that is a result nobody can reproduce from the repository alone.

YoloDetector.describe() reports the resolved path and its size so a run can say what it used. Pinning the ultralytics version in requirements.txt and recording the file's checksum is the rest of the fix, and it is not done.