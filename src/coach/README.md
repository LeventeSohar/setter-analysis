# src/coach — the coach's rules (FR-35)

The developer's coaching knowledge as rules: a situation before the set and the
set direction distribution a coach expects in it. Written by hand into
`corpus/coach_rules.csv`, never learned; a later stage blends them with the
model's probabilities (decided 2026-12-20: 0.3 rules, 0.7 model).

## The file

One row per rule:

| column | meaning |
|---|---|
| `rule_id` | unique name |
| `description` | free text |
| `net_distance_min`, `net_distance_max` | metres short of the net (attack line 3; negative past the net) |
| `lateral_position_min`, `lateral_position_max` | metres from the analysed team's own left sideline, 0 to 9 |
| `left`, `middle`, `right` | weights in any scale, normalised to sum to one |

A range includes its min and excludes its max; an empty cell is no bound. A
rule must bound at least one feature.

Example, the developer's own (the range is the developer's to set):

```
rule_id,description,net_distance_min,net_distance_max,lateral_position_min,lateral_position_max,left,middle,right
attack_line,setter on the 3 m line rarely sets the middle,2.5,3.5,,,0.5,0.1,0.4
```

## Firing

A rule fires when every feature it bounds is measured and in range. The rules
that fire are averaged; when none fires there is no prior, and the model
decides alone.

## What it does not do

It does not blend with the model, and does not produce probabilities from the
model: both are the next step. It does not learn or tune anything: the rules
and the 0.3 are fixed before the held-out evaluation (CONTEXT.md section 6).

## Files

| file | what |
|---|---|
| `rules.py` | `CoachRule`, `CoachPrior`, `PriorResult`, `read_rules`, `RuleError` |
| `cli.py` | `python -m src.coach`: validate, list, evaluate one rally, or count reach on a table without directions |
