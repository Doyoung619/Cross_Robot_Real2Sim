# Start-state banks v2 (20261211T071110Z)

Per task: 50 evaluation starts (official LIBERO starts, fixtures placed by env.reset() with seed 1000+i) and 100 adaptation starts (LIBERO's placement sampler, seeds from 2000). Each start is checked per robot: robot not inside the scene at home, no fixed robot part inside the table/fixtures, objects move < 5 mm while the robot holds still 20 steps, and applying it twice gives the same state. Script: `scripts/build_start_banks.py`; hashes and exclusions: `configs/benchmark/banks/v2.json`.

## Valid starts per robot (evaluation / adaptation)

| Task | panda | ur5e | gr1_fixed | Closest to a demo start |
|---|---|---|---|---|
| put_the_bowl_on_the_stove | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 6.1 mm |
| put_the_cream_cheese_in_the_bowl | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 6.9 mm |
| turn_on_the_stove | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 5.9 mm |
| libero_90/KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 8.0 mm |
| libero_90/KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 11.4 mm |
| libero_90/KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 8.2 mm |
| libero_90/KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 5.6 mm |
| libero_90/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 3.3 mm |
| libero_90/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 2.2 mm |
| libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | 50/50 / 100/100 | 50/50 / 100/100 | 50/50 / 100/100 | 3.1 mm |

## Exclusions

None.
