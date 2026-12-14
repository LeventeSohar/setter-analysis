src/calibration — CourtCalibration (FR-6, FR-7)

The image-to-court transform. Takes the four lines that bound the court, in image coordinates, and produces the homography every later stage works in.

Input

A CourtBoundary: the near baseline, the far baseline, and the two sidelines, each as two image points. The sidelines are first and second, not left and right — which is which is worked out from where they cross the near baseline, because a left/right swap would mirror every later stage's idea of the court.

Optionally a sequence of CrossLineCheck: a cross line held out of the fit and the distance along the court it must sit at. Also FR-4's own confidence, and the names of any boundary line FR-4 placed from its camera model without seeing it.

The stage does not read FR-4's output directly: no stage imports another (NFR-R6). Mapping labelled CourtLine segments onto a CourtBoundary is the runner's job.

Output

A CalibrationResult: the 3x3 transform, the four corners in image coordinates, a confidence, is_resolved, the per-line check_errors in metres, rests_on_inference, and notes saying why whenever the answer is not a confident yes. as_calibration() converts it to the dataset record, returning None when unresolved so Dataset.calibration stays unset rather than holding a transform nobody should use.

Why confidence does not come from the fit

Four corners and eight unknowns means the residual is zero by construction. It measures arithmetic, not whether those were the court's corners. FR-4 met the same thing one dimension down — three cross lines fit a camera exactly and can never contradict it — and its first version labelled an advertising banner while reporting confidence 1.0.

So confidence is the agreement of the lines held out of the fit. A calibration with no check available scores zero and says so: nothing can contradict it, and that is not the same as it being right.

FR-4's confidence gates and does not cap (2026-12-14). At zero — FR-4 refused a labelling that changed with the frames sampled, or had a single frame — the result is unresolved and nothing is fitted. Any other value is not used: it was 1 − residual/tolerance in pixels, and capping by it made rally_0011's calibration, checked to 0.03–0.11 m, score 0.25. On every wrong court the earlier FR-4 produced on rally_0001 and rally_0011, the held-out lines alone missed by 1.3 m or more, against 0.10 m at most on the correct ones.

Gates before the solve

Each of these describes an arrangement the solver accepts while mapping the court wrongly, so none of them can be left to the residual:

every pair of bounding lines must cross
the four corners must form a convex quadrilateral in order; four points in a crossed order fit at machine precision and map the court inside out
the near baseline must span more pixels than the far one, which perspective guarantees for any camera behind a baseline

All three report. Bad footage is what this stage exists to notice; only wiring faults raise CalibrationError.

Config
Key	Meaning
calibration.min_confidence	below this, is_resolved is false
calibration.max_check_error_metres	how far a held-out line may land from its true distance

Both are starting values, not validated against footage.

CLI
python -m src.calibration \
  --near-baseline 0,650,1280,650 \
  --far-baseline 0,300,1280,300 \
  --sideline 928,650,815,300 \
  --sideline 352,650,465,300 \
  --check CENTRE_LINE:422.29,432.29,857.71,432.29:9.0

Exit 0 when the calibration resolved, 2 when it ran and could not, 1 when the arguments or the config would not load — the same convention as FR-1 and FR-4, so a batch script can tell an unusable clip from a broken invocation.

Lines are given by hand rather than read from FR-4, because no CLI may import another stage, and because measuring four lines in an image viewer is how this stage gets checked against a real frame.

Files
File	Holds
calibration.py	CourtCalibration, CalibrationResult, CourtBoundary, CrossLineCheck
homography.py	the solver: fit_transform, project, residuals, intersect, is_convex_quadrilateral. Pure Python, no numpy
cli.py	main and describe; the composition root, and the only module here importing the config loader
__init__.py	the stage and its vocabulary, never the solver