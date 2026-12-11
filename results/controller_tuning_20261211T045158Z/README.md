# Controller tuning (20261211T045158Z)

How far each robot's hand moves for the same command, compared with the Panda (the reference: the demos are Panda commands). Error = difference from the Panda's movement / the Panda's movement, at the end of the move or after 1 s of holding, whichever is larger; sideways slip counts. Pass: every test within 10%, mean within 5%. Tests start from the home pose after a reset of `turn_on_the_stove` (seed 0), never from a bank start. Script: `scripts/tune_controllers.py`.

## Result

| Robot | Stiffness (position, rotation) | Worst test | Mean | Pass | Demo path off the Panda's (mean / worst clip) | Hold-still drift |
|---|---|---|---|---|---|---|
| ur5e (now) | 150, 150 | 35% | 14% | no | 12.7 / 49.3 mm | 0.0 mm |
| ur5e (proposed) | 160, 120 | 21% | 11% | no | 13.1 / 49.4 mm | 0.0 mm |
| gr1_fixed (now) | 150, 150 | 58% | 27% | no | 53.1 / 85.8 mm | 0.0 mm |
| gr1_fixed (proposed) | 110, 130 | 45% | 28% | no | 63.3 / 112.8 mm | 0.0 mm |

## Each test

Movement (and error vs the Panda).

| Test | Panda | ur5e now | ur5e proposed | gr1_fixed now | gr1_fixed proposed |
|---|---|---|---|---|---|
| +x | 52 mm | 50 mm (6%) | 52 mm (5%) | 43 mm (27%) | 36 mm (34%) |
| -x | 52 mm | 50 mm (6%) | 52 mm (6%) | 48 mm (40%) | 39 mm (40%) |
| +y | 60 mm | 53 mm (13%) | 55 mm (10%) | 44 mm (30%) | 36 mm (42%) |
| -y | 60 mm | 54 mm (12%) | 56 mm (10%) | 46 mm (24%) | 38 mm (38%) |
| +z | 59 mm | 55 mm (12%) | 57 mm (10%) | 59 mm (58%) | 50 mm (45%) |
| -z | 60 mm | 56 mm (12%) | 58 mm (10%) | 64 mm (29%) | 54 mm (27%) |
| +x full | 45 mm | 45 mm (7%) | 47 mm (5%) | 37 mm (42%) | 31 mm (34%) |
| +x small | 21 mm | 20 mm (5%) | 21 mm (8%) | 17 mm (18%) | 14 mm (32%) |
| +rx | 31.2° | 30.7° (8%) | 27.0° (15%) | 29.7° (16%) | 27.5° (18%) |
| -rx | 31.2° | 30.6° (12%) | 26.9° (18%) | 26.9° (15%) | 25.1° (21%) |
| +ry | 24.6° | 27.7° (14%) | 24.1° (6%) | 27.3° (24%) | 25.5° (20%) |
| -ry | 23.8° | 27.4° (16%) | 23.8° (4%) | 23.3° (21%) | 22.3° (18%) |
| +rz | 26.2° | 35.1° (35%) | 31.5° (21%) | 27.7° (8%) | 26.3° (5%) |
| -rz | 26.2° | 35.1° (35%) | 31.5° (21%) | 32.8° (27%) | 30.5° (19%) |

Joint-limit hits during the tests: ur5e default: none; ur5e tuned: none; gr1_fixed default: -x, +z; gr1_fixed tuned: -x, +z
