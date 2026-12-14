src/setter — SetterIdentifier (FR-10)

Names the analysed team's setter and derives all six roles. Section 13's stages E and F. Added 2026-12-12. The rotation is the setter's slot, so once the roles are written Dataset.rotation() answers; nothing stores it.

Stage E: the libero narrows it to two, movement picks one

The libero replaces the back-row middle, so its slot leaves two possible rotations, three slots apart: one with a front-row setter and one with a back-row setter (CourtModel.candidate_rotations_for_libero_slot). An arrangement cannot tell them apart, so movement does.

A candidate's distance to the setting zone (CourtModel.setting_zone_centre) is taken from two per-axis median positions, before and after, and its fall is the first minus the second. With serveContact in the dataset (FR-29), before is the formation — every observation from the first frame holding every slotted and disputed track up to contact — and after is the setter.convergence_window_seconds past contact, which is when a back-row setter runs. Without it the window runs from the formation's first frame and each candidate's observations in it are split into halves, as first built; on rally_0001 that window ended 1.3 s before the serve.

A candidate not seen after contact has no fall; the falls are then not compared and only the setting position can decide. That was blind to one case — a back-row setter whose run FR-5 gave a new id while a front-row player stands at the setting position — so the setting position is vetoed by any analysed-side track, whatever its id, that starts behind the attack line after contact and closes on the net by more than setter.min_runner_close_metres. The named track and the libero are exempt. It vetoes and never names. On rally_0001 the largest such close is 0.22 m (#17); on the fixture's slot-5 state with the setter's run moved to a new id it fires, where without it the slot-2 decoy was named.

Why towards the zone, not the net: a front-row setter slides along the net to the setting position, which net distance cannot see (fixture state 3: 1.72 m towards the zone, -0.11 m towards the net). A setter chasing an off-target pass moves away from the zone instead — #11 on rally_0001 does — and the setting position names him.

1. A candidate whose fall beats the other's by setter.ambiguity_margin is the setter. Ranked by how far it travelled, never by where it ends: on the serve-receive fixture ranking by arrival picks the player already standing at the setting position in five of six states.
2. Otherwise, if exactly one candidate starts within setter.setting_zone_radius of the zone, it is the setter: nothing converging means the setter was already there.
3. Otherwise unresolved, both candidates named.

Why not convergence over all six

Section 13 planned convergence as a second, independent route ranking all six players, with disagreement reporting unresolved. Measured on rally_0001, the player whose distance falls most is #17, an outside hitter moving up to attack, so that route would have overruled a correct answer. Convergence only decides between the libero's two candidates, and a clip with no libero in a slot reports unresolved rather than falling back to it.

Disputed slots

FR-9 leaves a slot it cannot pin down empty and marks the tracks disputing it role UNKNOWN (python -m src.rotation --write). A candidate slot left empty stands for all of those tracks at their worst — the nearest start and the largest fall — so the other candidate wins only by beating every one of them. An empty slot never names a setter: which track holds it is exactly what is not known. Disputed tracks keep role UNKNOWN.

Stage F: roles

CourtModel.roles_by_slot maps the fixed 5-1 lineup order (setter, outside, middle, opposite, outside, middle) onto the slots from the setter's, with LIBERO in the back-row middle's slot.

Confidence

Decided by the fall: how far the gap cleared the margin, as a fraction of the margin, capped at 1. Decided by the setting position: the smaller of how far inside the radius the setter started and how far outside it the other candidate did, each as a fraction of the radius.

Measured on rally_0001, 2026-12-12

As first built, window frames 0-90: libero (#22) in slot 1, so the setter is in slot 2 or 5. Slot 2 is #11 (track 5), 0.67 m from the zone, falling 0.16 m; slot 5 is disputed between #1 and #8 (tracks 10 and 1), nearest 7.41 m, falling 0.00 m. The falls differ by less than the margin, only #11 starts within the radius: setter #11, rotation 2, confidence 0.55. Roles: slot 4 #24 MIDDLE, slot 6 #17 OUTSIDE, slots 3 and 5 OUTSIDE and OPPOSITE between #1 and #8, both UNKNOWN.

Re-anchored 2026-12-12 at FR-29's serve contact, frame 131: before is frames 0-131, after 132-176. Slot 5's tracks (#8 ends at frame 128, #1's formation track at 16) are not seen after contact, so the falls are not compared; #11's formation position is 0.52 m from the zone, the other candidates' nearest 7.42 m: setter #11, confidence 0.66. #11 then moves away from the zone, towards the pass, before setting at about frame 178. First built with the window from frame 0 to 90, all before the serve.

On the serve-receive fixture, all six states name the right setter and every role matches the file: five by convergence, the state with the setter in slot 2 by the setting position.

What it deliberately does not do

- Correct an airborne player's court position (section 7). The setter jump-sets; the fall is measured before the set.
- Read jersey numbers (stage G).
- Find the set contact moment. Nothing does yet.
- Resolve FR-9's disputed pair, or rejoin fragments (FR-5).
- Give a role to tracks outside the formation: later fragments of the same players keep no role.

Files

__init__.py     exports the stage and its vocabulary
__main__.py     python -m src.setter
identifier.py   SetterIdentifier, SetterResult, Candidate, Route, ConfigLike, SetterError, apply_roles
cli.py          main, describe; the composition root

Config

setter.convergence_window_seconds  1.5  after serve contact; the set on rally_0001 is 1.57 s after it; the fixture's thinnest gap is 0.64 m
setter.setting_zone_radius         1.5  metres; "already at the setting position"; starting value, one clip
setter.ambiguity_margin            0.5  metres one fall must beat the other by; under the fixture's thinnest, 0.64
setter.min_runner_close_metres     0.5  metres a back-row runner must close on the net to veto; above rally_0001's largest, 0.22; starting value, one clip

CLI

python -m src.rotation dataset.json --write slotted.json
python -m src.setter slotted.json [--config path] [--output summary.json] [--write roles.json]

Prints a JSON summary. Exit 0 when the setter was named, 2 when the file was read and it could not be, 1 when the file or config would not load or the dataset has no analysed team. With --write, an unresolved run marks every slotted track but the libero UNKNOWN.
