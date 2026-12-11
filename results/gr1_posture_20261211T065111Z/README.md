# GR1 home posture per scene (20261211T065111Z)

Same hand pose, different elbow placement. Motion error vs the Panda in the same scene (14 test moves; worst and mean), reference teacher successes (4 demos per task), and safety (joint-limit hits, 3 s hold drift, arm touching the scene). A candidate replaces `default` only if it is closer to the Panda on both worst and mean, hits joint limits in no more test moves than `default`, does not drift or touch the scene, and the teacher does at least as well. Script: `scripts/choose_gr1_posture.py`.

| Scene | Posture | Worst | Mean | Teacher | Joint-limit hits | Drift | Chosen |
|---|---|---|---|---|---|---|---|
| libero_goal | default | 58% | 27% | 1/12 | -x, +z | 0.0 mm |  |
| libero_goal | seed_20 | 54% | 38% | 2/12 | none | 0.0 mm |  |
| libero_goal | seed_39 | 46% | 27% | 11/12 | -rx, +ry | 0.0 mm |  |
| libero_goal | seed_12 | 41% | 23% | 10/12 | -rx, +ry | 0.0 mm | **yes** |
| libero_goal | seed_32 | 58% | 24% | 6/12 | -rx, +ry | 0.0 mm |  |
| libero_goal | seed_18 | 59% | 24% | 5/12 | -rx, +ry | 0.0 mm |  |
| KITCHEN_SCENE2 | default | 78% | 45% | 3/12 | +rz | 0.0 mm |  |
| KITCHEN_SCENE2 | seed_20 | 56% | 35% | 4/12 | none | 0.0 mm |  |
| KITCHEN_SCENE2 | seed_27 | 94% | 48% | 4/12 | +rz | 0.0 mm |  |
| KITCHEN_SCENE2 | seed_33 | 46% | 31% | 4/12 | +z | 0.0 mm | **yes** |
| KITCHEN_SCENE2 | seed_19 | 47% | 29% | 4/12 | +z | 0.0 mm |  |
| KITCHEN_SCENE5 | default | 71% | 28% | 3/4 | +y, -y, +x full, -rx | 0.0 mm | **yes** |
| KITCHEN_SCENE5 | seed_49 | 83% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE5 | seed_8 | 79% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE5 | seed_54 | 79% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE5 | seed_0 | 78% | 23% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE5 | seed_38 | 89% | 22% | 0/4 | -rx | 0.0 mm |  |
| KITCHEN_SCENE4 | default | 78% | 45% | 3/4 | +rz | 0.0 mm | **yes** |
| KITCHEN_SCENE4 | seed_20 | 56% | 35% | 2/4 | none | 0.0 mm |  |
| KITCHEN_SCENE4 | seed_27 | 94% | 48% | 4/4 | +rz | 0.0 mm |  |
| KITCHEN_SCENE4 | seed_33 | 46% | 31% | 2/4 | +z | 0.0 mm |  |
| KITCHEN_SCENE4 | seed_19 | 47% | 29% | 2/4 | +z | 0.0 mm |  |
| KITCHEN_SCENE1 | default | 63% | 32% | 1/4 | -y, +x full, -rx | 0.0 mm | **yes** |
| KITCHEN_SCENE1 | seed_33 | 66% | 24% | 0/4 | none | 0.0 mm |  |
| KITCHEN_SCENE1 | seed_59 | 70% | 22% | 0/4 | none | 0.0 mm |  |
| KITCHEN_SCENE1 | seed_27 | 58% | 25% | 0/4 | none | 0.0 mm |  |
| KITCHEN_SCENE1 | seed_15 | 62% | 26% | 0/4 | none | 0.0 mm |  |
| KITCHEN_SCENE1 | seed_16 | 58% | 26% | 0/4 | none | 0.0 mm |  |
| STUDY_SCENE2 | default | 74% | 29% | 3/4 | +x, +y, -y, +x full, -rx | 0.0 mm |  |
| STUDY_SCENE2 | seed_3 | 32% | 19% | 3/4 | -rx, +ry | 0.0 mm |  |
| STUDY_SCENE2 | seed_28 | 33% | 20% | 3/4 | -rx, +ry | 0.0 mm |  |
| STUDY_SCENE2 | seed_26 | 33% | 20% | 3/4 | -rx, +ry | 0.0 mm |  |
| STUDY_SCENE2 | seed_38 | 29% | 19% | 3/4 | -rx, +ry | 0.0 mm | **yes** |
| STUDY_SCENE2 | seed_15 | 35% | 22% | 3/4 | +ry | 0.0 mm |  |
