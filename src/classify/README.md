src/classify — DirectionClassifier (FR-34)

Scores how well the setter's net distance and shoulder orientation predict the set direction (LEFT, MIDDLE, RIGHT), holding out one match at a time. The evaluation set is the 90 reviewed sets in corpus/reviewed_features.csv, by the developer's decision of 2026-12-19, written by python -m tools.export_reviewed from the net-shoulders study's results and the setter's position measured there.

The model

The net-shoulders study's, reproduced exactly: class-balanced ridge regression on one-hot targets, penalty classify.ridge_penalty (10), intercept unpenalised; each training fold fills a missing input with its median (0 when it has none) and centres and scales by its own mean and standard deviation; the largest output is the prediction. On the 90, at the study's 100 ms cutoff, every one of the 360 predictions of its four models and every pooled and per-match score matched pose-results/net-shoulders-90/results on the study's own positions (checked 2026-12-19). The table now holds positions re-measured with a corrected rule, so the scores that use the net distance no longer equal the study's.

Feature sets

majority (no input), distance, orientation (the doubled angle's cosine and sine), both, position (net distance and the setter's lateral position, the flight-90 study's court-only model; added 2026-12-19), position_orientation (those and the angle), and both_missing, which adds 1 where the angle is missing: FR-33's span gate drops frames where one shoulder hides the other, half of them a line 60-90 degrees from the net, so a missing angle carries information.

Results on the 90 (2026-12-19, positions re-measured)

Feature set	Correct	Balanced accuracy	Macro F1
majority	39/90	0.333	0.202
distance	39/90	0.382	0.339
orientation	33/90	0.416	0.318
both	40/90	0.424	0.424
both_missing	40/90	0.432	0.430
position	40/90	0.416	0.378
position_orientation	37/90	0.401	0.400

No set beats the majority's raw count by more than one row: position, both and both_missing reach 40/90 against 39, and position gets 3 of the 30 RIGHT sets right. The setter's position is measured for every row by tools/export_reviewed.py (the study's footpoint rule with the court bounds applied before the best match, and a fixed-camera match's transform where a clip has none); 13 of the 90 still have none and take the training fold's median. With the study's own positions, 20 missing, position scored 43/90: part of that came from the fill. With 90 rows a 95% interval on an accuracy is about +-10 points.

What it deliberately does not do

It measures no feature (FR-33 or the study), and chooses no window, estimator or penalty: the best of several on three matches is not an independent estimate. fit fits a feature set's model on all the rows for the rally runner (tools/analyse_rally.py, FR-21); its accuracy is the held-out one evaluate reports.

CLI
python -m src.classify [table.csv] [--features both both_missing] [--config path] [--output summary.json]

The table needs clip_id, match_id, direction, net_distance and shoulder_angle (degrees, empty for missing), and may have lateral_position. Exit 0 when evaluated, 1 when the table or config would not load or the rows cannot be evaluated (a direction not in the three, a cell that is not a finite number, fewer than two matches, a training fold missing a direction), 2 for an unknown argument or feature set (argparse).

Config
Key	Meaning
classify.ridge_penalty	10. The study's; not tuned on the 90, and must not be

Files
File	Holds
classifier.py	DirectionClassifier (evaluate, and fit for the rally runner), DirectionModel, FeatureRow, Scores, Evaluation, score, FEATURE_SETS, ClassifyError
cli.py	main, read_rows and describe; the composition root
__init__.py	the stage and its vocabulary
