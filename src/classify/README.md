src/classify — DirectionClassifier (FR-34)

Scores how well the setter's net distance and shoulder orientation predict the set direction (LEFT, MIDDLE, RIGHT), holding out one match at a time. The evaluation set is the 90 reviewed sets in corpus/reviewed_features.csv, by the developer's decision of 2026-12-19, written from the net-shoulders study's results by python -m tools.export_reviewed.

The model

The net-shoulders study's, reproduced exactly: class-balanced ridge regression on one-hot targets, penalty classify.ridge_penalty (10), intercept unpenalised; each training fold fills a missing input with its median (0 when it has none) and centres and scales by its own mean and standard deviation; the largest output is the prediction. On the 90, at the study's 100 ms cutoff, every one of the 360 predictions of its four models and every pooled and per-match score match pose-results/net-shoulders-90/results (checked 2026-12-19).

Feature sets

majority (no input), distance, orientation (the doubled angle's cosine and sine), both, position (net distance and the setter's lateral position, the flight-90 study's court-only model; added 2026-12-19), position_orientation (those and the angle), and both_missing, which adds 1 where the angle is missing: FR-33's span gate drops frames where one shoulder hides the other, half of them a line 60-90 degrees from the net, so a missing angle carries information.

Results on the 90 (2026-12-19)

Feature set	Correct	Balanced accuracy	Macro F1
majority	39/90	0.333	0.202
distance	38/90	0.367	0.323
orientation	33/90	0.416	0.318
both	38/90	0.405	0.404
both_missing	38/90	0.412	0.410
position	43/90	0.446	0.393
position_orientation	37/90	0.403	0.401

Only position beats the majority's raw count, by four rows, and it gets 2 of the 30 RIGHT sets right. 20 of the 90 rows have no lateral position (no calibration, or too few footpoints) and take the training fold's median, so its score leans partly on that fill. With 90 rows a 95% interval on an accuracy is about +-10 points.

What it deliberately does not do

It measures no feature (FR-33 or the study), and chooses no window, estimator or penalty: the best of several on three matches is not an independent estimate. It trains no model for use outside the evaluation.

CLI
python -m src.classify [table.csv] [--features both both_missing] [--config path] [--output summary.json]

The table needs clip_id, match_id, direction, net_distance and shoulder_angle (degrees, empty for missing), and may have lateral_position. Exit 0 when evaluated, 1 when the table or config would not load or the rows cannot be evaluated (a direction not in the three, a cell that is not a finite number, fewer than two matches, a training fold missing a direction), 2 for an unknown argument or feature set (argparse).

Config
Key	Meaning
classify.ridge_penalty	10. The study's; not tuned on the 90, and must not be

Files
File	Holds
classifier.py	DirectionClassifier, FeatureRow, Scores, Evaluation, score, FEATURE_SETS, ClassifyError
cli.py	main, read_rows and describe; the composition root
__init__.py	the stage and its vocabulary
