# Source replay check (20261211T064122Z)

Recorded Panda actions replayed from each demo's recorded initial state in the pinned build (robosuite 1.4.0, MuJoCo 3.3.7, hf-libero 0.1.3). Success = LIBERO goal predicate true at any step. Pass mark 40/50 per task (spec §9.3).

**Total: 477/500. All tasks passed: True. All deterministic: True.**

| Task | Replay success | Result | Controller matches data | Repeat identical | Median max state deviation | Demo length (median / 98th pct / max steps) | Failed demos |
|---|---|---|---|---|---|---|---|
| put_the_bowl_on_the_stove | 49/50 | pass | yes | yes | 3.02e+00 | 100 / 119 / 123 | demo_34 |
| put_the_cream_cheese_in_the_bowl | 49/50 | pass | yes | yes | 4.16e+00 | 104 / 152 / 169 | demo_40 |
| turn_on_the_stove | 50/50 | pass | yes | yes | 3.08e-01 | 90 / 103 / 119 | - |
| libero_90/KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | 50/50 | pass | yes | yes | 3.97e+00 | 116 / 137 / 143 | - |
| libero_90/KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | 47/50 | pass | yes | yes | 3.49e+00 | 108 / 151 / 168 | demo_11, demo_17, demo_44 |
| libero_90/KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | 50/50 | pass | yes | yes | 1.47e-01 | 74 / 97 / 98 | - |
| libero_90/KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | 50/50 | pass | yes | yes | 1.43e-01 | 74 / 90 / 110 | - |
| libero_90/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet | 47/50 | pass | yes | yes | 5.14e+00 | 127 / 169 / 174 | demo_6, demo_37, demo_46 |
| libero_90/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it | 41/50 | pass | yes | yes | 4.26e+00 | 196 / 249 / 252 | demo_15, demo_19, demo_21, demo_22, demo_28, demo_31, demo_32, demo_33, demo_37 |
| libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | 44/50 | pass | yes | yes | 3.70e+00 | 147 / 211 / 211 | demo_7, demo_8, demo_13, demo_16, demo_22, demo_43 |
