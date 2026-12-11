# GR1 home posture per scene (20261211T062003Z)

Same hand pose, different elbow placement. Motion error vs the Panda in the same scene (14 test moves; worst and mean), reference teacher successes (4 demos per task), and safety (joint-limit hits, 3 s hold drift, arm touching the scene). A candidate replaces `default` only if it is closer to the Panda on both worst and mean, hits joint limits in no more test moves than `default`, does not drift or touch the scene, and the teacher does at least as well. Script: `scripts/choose_gr1_posture.py`.

| Scene | Posture | Worst | Mean | Teacher | Joint-limit hits | Drift | Chosen |
|---|---|---|---|---|---|---|---|
| libero_goal | default | 58% | 27% | 0/12 | -x, +z | 0.0 mm |  |
| libero_goal | seed_20 | 54% | 38% | 3/12 | none | 0.0 mm |  |
| libero_goal | seed_39 | 46% | 27% | 12/12 | -rx, +ry | 0.0 mm |  |
| libero_goal | seed_12 | 41% | 23% | 9/12 | -rx, +ry | 0.0 mm | **yes** |
| libero_goal | seed_32 | 58% | 24% | 4/12 | -rx, +ry | 0.0 mm |  |
| libero_goal | seed_18 | 59% | 24% | 3/12 | -rx, +ry | 0.0 mm |  |
| KITCHEN_SCENE2 | default | 78% | 45% | 4/12 | +rz | 0.0 mm | **yes** |
| KITCHEN_SCENE2 | seed_20 | 56% | 35% | 1/12 | none | 0.0 mm |  |
| KITCHEN_SCENE2 | seed_27 | 94% | 48% | 2/12 | +rz | 0.0 mm |  |
| KITCHEN_SCENE2 | seed_33 | 46% | 31% | 2/12 | +z | 0.0 mm |  |
| KITCHEN_SCENE2 | seed_19 | 47% | 29% | 2/12 | +z | 0.0 mm |  |
| KITCHEN_SCENE5 | default | 71% | 28% | 1/4 | +y, -y, +x full, -rx | 0.0 mm | **yes** |
| KITCHEN_SCENE5 | seed_49 | 83% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE5 | seed_8 | 79% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE5 | seed_54 | 79% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE5 | seed_0 | 78% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE5 | seed_38 | 89% | 22% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE4 | default | 78% | 45% | 3/4 | +rz | 0.0 mm |  |
| KITCHEN_SCENE4 | seed_20 | 56% | 35% | 2/4 | none | 0.0 mm |  |
| KITCHEN_SCENE4 | seed_27 | 94% | 48% | 3/4 | +rz | 0.0 mm |  |
| KITCHEN_SCENE4 | seed_33 | 46% | 31% | 3/4 | +z | 0.0 mm | **yes** |
| KITCHEN_SCENE4 | seed_19 | 47% | 29% | 3/4 | +z | 0.0 mm |  |
| KITCHEN_SCENE6 | default | 70% | 28% | 0/4 | +y, -y, +x full, -rx | 0.0 mm |  |
| KITCHEN_SCENE6 | seed_49 | 69% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE6 | seed_59 | 70% | 24% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE6 | seed_16 | 65% | 24% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE6 | seed_38 | 97% | 24% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE6 | seed_27 | 63% | 24% | 0/4 | -rx | 0.0 mm | **yes** |
| STUDY_SCENE2 | default | 74% | 29% | 3/4 | +x, +y, -y, +x full, -rx | 0.0 mm |  |
| STUDY_SCENE2 | seed_3 | 32% | 19% | 3/4 | -rx, +ry | 0.0 mm |  |
| STUDY_SCENE2 | seed_28 | 33% | 20% | 3/4 | -rx, +ry | 0.0 mm |  |
| STUDY_SCENE2 | seed_26 | 33% | 20% | 3/4 | -rx, +ry | 0.0 mm |  |
| STUDY_SCENE2 | seed_38 | 29% | 19% | 3/4 | -rx, +ry | 0.0 mm | **yes** |
| STUDY_SCENE2 | seed_15 | 35% | 22% | 3/4 | +ry | 0.0 mm |  |
