# Source replay check (20261210T175105Z)

Recorded Panda actions replayed from each demo's recorded initial state in the pinned build (robosuite 1.4.0, MuJoCo 3.3.7, hf-libero 0.1.3). Success = LIBERO goal predicate true at any step. Pass mark 40/50 per task (spec §9.3).

**Total: 471/500. All tasks passed: True. All deterministic: True.**

| Task | Replay success | Result | Controller matches data | Repeat identical | Median max state deviation | Failed demos |
|---|---|---|---|---|---|---|
| open_the_middle_drawer_of_the_cabinet | 47/50 | pass | yes | yes | 2.13e-01 | demo_16, demo_17, demo_32 |
| open_the_top_drawer_and_put_the_bowl_inside | 42/50 | pass | yes | yes | 7.65e+00 | demo_0, demo_16, demo_24, demo_26, demo_28, demo_31, demo_42, demo_48 |
| push_the_plate_to_the_front_of_the_stove | 40/50 | pass | yes | yes | 6.43e+00 | demo_11, demo_13, demo_15, demo_18, demo_23, demo_27, demo_35, demo_37, demo_46, demo_49 |
| put_the_bowl_on_the_plate | 48/50 | pass | yes | yes | 3.85e+00 | demo_0, demo_21 |
| put_the_bowl_on_the_stove | 49/50 | pass | yes | yes | 3.02e+00 | demo_34 |
| put_the_bowl_on_top_of_the_cabinet | 48/50 | pass | yes | yes | 4.53e+00 | demo_26, demo_46 |
| put_the_cream_cheese_in_the_bowl | 49/50 | pass | yes | yes | 4.16e+00 | demo_40 |
| put_the_wine_bottle_on_the_rack | 48/50 | pass | yes | yes | 3.51e+00 | demo_34, demo_40 |
| put_the_wine_bottle_on_top_of_the_cabinet | 50/50 | pass | yes | yes | 1.97e+00 | - |
| turn_on_the_stove | 50/50 | pass | yes | yes | 3.08e-01 | - |
