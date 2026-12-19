src/features — FeatureExtractor (FR-33)

The setter's two features before the set: how far he stands from the net, and which way his shoulder line points on the court. They are the only predictors, by the developer's decision of 2026-12-19, following the net-shoulders study of the 90 reviewed sets (pose-results/net-shoulders-90), whose windows and gates this stage keeps. The 90 reviewed sets, with the study's own measurements, are the thesis's evaluation set; this stage is the automatic version, measured on what the pipeline reaches.

Input

A dataset file with FR-10's SETTER, FR-30's setContact, FR-32's observations[].keypoints and a calibration, as tools/run_corpus.py writes it.

Net distance

The median of the setter's court position in metres short of the net over his observations from features.distance_window_start_seconds to features.distance_window_end_seconds before the contact (frames -17 to -10 at 30 fps): an approach position before the jump. Negative past the net.

Lateral position

The median, over the same observations, of the setter's distance from his own team's left sideline (CourtModel.distance_from_team_left): the study's court_x, added 2026-12-19 after it scored 43 of the 90 reviewed sets with the net distance, the only measure above always-MIDDLE's 39.

Shoulder orientation, from 2D keypoints

Two points at the same height projected through the floor homography land on a line parallel to the one joining them, so the shoulder line's direction on the court needs only FR-32's 2D shoulders and the transform. Per frame from 0.35 to 0.1 s before the contact, both shoulders at features.min_keypoint_confidence or more are projected and the frame counts when they are features.min_shoulder_span_metres apart. The angles are doubled, averaged and halved (a line has no arrow, and the pose model's left and right do not matter); kept with features.min_shoulder_frames frames and a consistency of features.min_shoulder_consistency. 0 degrees is parallel to the net, +-90 pointing at it.

Measured against the study's MediaPipe 3D angles over the same frames of the 90 reviewed sets (2026-12-19): frame-to-frame jitter 6.4 degrees median here, 5.2 for MediaPipe. A median 15-17 degrees apart where MediaPipe reads the line 30 degrees or more from the net; 29 degrees where it reads under 30, this stage reading 40 against 15. That is the shoulders not being level: the camera magnifies a height difference about six times into depth, which swamps a line with little depth of its own. Not corrected. Neither method has 3D ground truth.

Config
Key	Meaning
features.distance_window_start_seconds	0.567. Start of the distance window before the contact (frame -17, the study's)
features.distance_window_end_seconds	0.333. Its end (frame -10)
features.min_distance_frames	3. Observations needed (the study's)
features.shoulder_end_seconds	0.1. The orientation window ends this long before the contact (the study's 100 ms cutoff)
features.shoulder_window_seconds	0.25. Its length: frames -10 to -3, eight frames (the study's)
features.min_keypoint_confidence	0.5. Both shoulders at least this confident (the study's visibility gate; 99% of the study's YOLO pairs score 0.73 or more)
features.min_shoulder_span_metres	0.25. Shoulders projected at least this far apart: under it the two methods differ by 35-38 degrees, over it by about 20
features.min_shoulder_frames	3. Usable frames needed (the study's)
features.min_shoulder_consistency	0.6. Mean doubled-angle vector length needed (the study's)

What it deliberately does not do

It finds no setter (FR-10), contact (FR-30) or keypoints (FR-32), predicts no direction, uses no MediaPipe, and writes nothing to the dataset; the corpus runner writes the features to data/derived/corpus_run.csv.

CLI
python -m src.features data/derived/<match>/rally_<NNNN>/dataset.json [--config path] [--output summary.json]

Exit 0 when either feature was measured, 2 when neither, 1 when the file or config would not load or the dataset has no analysed team.

Files
File	Holds
extractor.py	FeatureExtractor, FeatureResult, FeatureError, ConfigLike
cli.py	main and describe; the composition root
__init__.py	the stage and its vocabulary
