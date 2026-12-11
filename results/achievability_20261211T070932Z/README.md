# Achievability gate (20261211T070932Z)

A reference teacher follows the Panda demo's hand path on each robot through the 7-D interface, in the demo's own object layout, and copies its gripper commands (10 demos per cell; held success = goal true for 1 s). A cell passes with at least one success (spec §9.3 check 3). The Panda is the control. Script: `scripts/check_achievability.py`.

| Task | panda | ur5e | gr1_fixed |
|---|---|---|---|
| put_the_bowl_on_the_stove | 10/10 | 10/10 | 10/10 |
| put_the_cream_cheese_in_the_bowl | 9/10 | 9/10 | 4/10 |
| turn_on_the_stove | 10/10 | 10/10 | 10/10 |
| KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | 8/10 | 9/10 | 1/10 |
| KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | 9/10 | 8/10 | 4/10 |
| KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | 10/10 | 4/10 | 6/10 |
| KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | 10/10 | 10/10 | 9/10 |
| KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet | 10/10 | 8/10 | 7/10 |
| KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it | 10/10 | 2/10 | 2/10 |
| STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | 9/10 | 7/10 | 7/10 |
