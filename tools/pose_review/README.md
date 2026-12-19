# Setter contact review

From the repository root on this Mac run

    .venv/bin/python -m tools.pose_review
    .venv/bin/python -m pytest -q

This local experiment uses the existing dataset, YOLO adapter and the matching 720p frames. It does not write back to the pipeline. Outputs go to pose-results. Use --config, --data or --out for another location. See cases.json for reviewed rotation, rally number, frame (zero based), track and annotation. R1 uses rally 0042 at frame 226. R4 uses rally 0034 at frame 233. Track 16 is missing at contact so a manually reviewed box tightens track 31 around the setter. The manual_box field records this override. Both clips were supplied as replacements for this review only. The project copy includes the local data, model files and Python 3.12 environment. For a fresh clone use requirements-pose.txt in a clean environment and restore ignored footage, processed datasets and weights. MediaPipe Heavy comes from https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task with SHA256 64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b.

## Selection and limitations

Both models see the same crop. A unique YOLO person must overlap the track box. R3 uses a manually narrowed crop to separate the blocker. #11 is visible approaching in frames 212–222. R5 contact was visually moved from 194 to 198. All six rotations use the sampled ball reversal nearest visible hand contact. Timing is limited by 30 fps. This is a retrospective, manually reviewed set of examples.

Reject inverted MediaPipe torsos and select the upright candidate closest to YOLO shoulders and hips. Retry a horizontally flipped crop when necessary, reversing landmark IDs and horizontal coordinates on return. This happened for R5. The comparison is conditional on YOLO selection. It cannot establish independent model accuracy. The near arm can hide the far arm and the libero can obscure legs. Hollow dots are uncertain estimates. The 0.5 cutoff is provisional.

measurements.json stores COCO 17 and MediaPipe 33 in native index order as [full-frame x px, y px, confidence or visibility]. world contains MediaPipe hip-relative XYZ in model metres. crop is [x,y,width,height]. torso_gap is mean corresponding torso-point distance divided by box height. The orange circle uses the detected ball centre and a fixed display radius.

Recover camera axes from the inverse floor homography using square pixels, a centred principal point and equal norms of the first two columns. Check normalized orthogonality before orthogonalizing. Equal norms avoids dividing by the almost zero vanishing component of the baseline. Rotate the cross product of anatomical right-to-left and hips-to-shoulders into court coordinates. Normal components point right, toward the net and up. Yaw is atan2(right, toward net). This assumes the monocular world axes align with the optical camera frame. It is an exploratory facing estimate with possible 180-degree reversal, not a measured ground truth or attack label. Do not feed outgoing flight or attack metadata into predictors.

## Set direction review

Run `.venv/bin/python -m tools.pose_review --replays` with FFmpeg on PATH. The gold label identifies the user-approved attack zone from the near team's perspective. It was assigned by inspecting outgoing ball flight and the hitter in the source footage. The attack_view frame is a visual reference near the hit. Yaw measures the setter's facing direction separately. The replay has no audio and pauses at contact and attack. Skeletons stay fixed at the set frame. The direction_reviews in cases.json are tied to both clip ID and set frame. The six directions were approved by the developer and recorded in corpus/clips.csv. Exclude them from prediction inputs. Generating replays does not edit the corpus.
