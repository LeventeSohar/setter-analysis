# Setter movement in the second before contact

These six USA–Brazil sets have user-confirmed attack zones. The sample contains four RIGHT, one LEFT and one MIDDLE. Each rotation occurs once. Treat the results as exploratory within this match. The six rallies are the experimental units. Consecutive frames are correlated.

## Results

The earliest 10 frames (1.00–0.70 seconds before contact) produced the clearest separation in projected elbow angle. Smaller angles represent a more bent arm. The medians in degrees were R4 LEFT 79, R2 RIGHT 102, R6 RIGHT 103, R3 RIGHT 107, R1 RIGHT 109 and R5 MIDDLE 152. Both pose estimators separately preserved this order by class. Using score cutoffs of 0.4, 0.5 and 0.7 with inter-model elbow tolerances of 10, 20 and 30 degrees kept LEFT at 78–80, RIGHT at 99–111 and MIDDLE at 150–152 degrees. This checks sensitivity to filters on the same clips. It cannot establish performance on unseen sets.

Early wrist height was highest relative to the shoulders in the LEFT clip. The MIDDLE wrist height overlapped RIGHT. The MIDDLE wrist midpoint was just 6 px to the left of the shoulder midpoint compared with 14–23 px for RIGHT and 24 px for LEFT. Projected shoulder width narrowed earlier in LEFT (32 to 18 px across the first two windows). Shoulder midpoint travel across the image varied in both directions within RIGHT. At 400–233 ms before contact the R1 and R6 shoulder centres were 85 and 70 px left of their early values, while R2 and R3 were 19 and 95 px right. Test the timing of shoulder narrowing and wrist lift after allowing for the approach and incoming pass.

Near contact the arms overlap and detections sometimes follow a blocker. In the last 200 ms only 17 of 36 frame-level elbow estimates survived, with zero for R4. Gaps are missing evidence. Angle, height or velocity comparisons at release are unreliable here. Even agreement can reflect shared pose errors. An earlier approach posture might identify the rotation, pass location or running direction instead of the planned set.

## Reproduce

From setter-pose run `.venv/bin/python -m tools.motion --extract` to remeasure the videos and generate the charts, or omit --extract to reuse pose-results/motion/joints.json. Requires the reviewed contact measurements in pose-results, the project's local video and model files, and Matplotlib. The extraction regions are specific to these six clips. The analysis uses 30 fps, zero-based frames contact−30 through contact−1. No contact or later image enters the pose measurements. The contact anchors were established retrospectively and the crop paths use manually reviewed approximate shoulder centres every three frames, including a contact endpoint. This is offline analysis, not a causal live benchmark.

YOLOv8m-pose and MediaPipe Heavy independently select an upright torso within 27 px of each expected centre on a 152 by 335 crop. MediaPipe retries with a flipped crop if needed. No pose is filled across gaps. The two models use the same video and crop. They are complementary checks, not independent samples.

## Reading the files

- joints.json holds each model's original-frame x, y and score in left/right pairs for shoulders, elbows, wrists and hips. Missing poses are null. The mp score is visibility. The YOLO score is keypoint confidence.
- frames.csv contains both models and their accepted means. Offset is in frames, divided by 30 for seconds. Both shoulders must score at least 0.5. Use available arms with all relevant joints at or above 0.5, averaging across them. wn and en count valid wrists and elbows. A single visible arm can bias a midpoint. elbow is the shoulder–elbow–wrist included angle. shoulder is the hip–shoulder–elbow included angle. These are projected 2D angles in degrees. sx is shoulder midpoint x and sy is negative image y. span is absolute horizontal shoulder separation. wx and wy are wrist offsets from the shoulder midpoint, ex and ey are elbow offsets, wspan and espan are absolute horizontal separations. lean is shoulder midpoint x minus hip midpoint x. Positive is right or up. Distances are pixels at 1280 by 720, specific to this view.
- Combined measurements require shoulder centres within 12 px and feature differences within 15 px or 20 degrees. All limits are exploratory. Each feature is filtered separately. Blank cells did not qualify.
- windows.csv gives medians and valid frame counts for four inclusive ranges, −30 through −21, −20 through −13, −12 through −7 and −6 through −1. Suppress medians with fewer than three observations. sensitivity.csv varies the score and elbow tolerance for the first window.

## Validation design

Freeze the candidate windows before collecting additional examples. Compare early elbow angle alone, then add wrist offsets and shoulder width change. Normalize distances using a reliable pre-cutoff torso scale for other cameras. Compare against a majority choice and an approach-only model with setter position, speed and available pass information. Gather multiple directions for each rotation. Hold out entire matches, report per-class recall, macro F1 and measurement coverage, and keep each rally in one split. Exclude reviewed outcomes, outgoing ball flight and post-cutoff crops from predictors.
