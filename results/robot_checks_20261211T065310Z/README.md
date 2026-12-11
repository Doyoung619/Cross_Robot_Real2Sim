# Robot checks (20261211T065310Z)

At home, through the benchmark interface. Pass: start hand pose within 5 mm / 2 deg of the Panda's, 3 s hold drift < 1 mm, gripper reads > 0.9 open and < 0.1 closed, arm not touching the scene. Measured after the 0.5 s settle every start includes. Script: `scripts/check_robots.py`.

| Task | Robot | Start vs Panda | Drift | Gripper open / closed | Touching scene | Pass |
|---|---|---|---|---|---|---|
| put_the_bowl_on_the_stove | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| put_the_bowl_on_the_stove | ur5e | 0.0 mm / 1.69 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| put_the_bowl_on_the_stove | gr1_fixed | 0.5 mm / 0.05 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| put_the_cream_cheese_in_the_bowl | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| put_the_cream_cheese_in_the_bowl | ur5e | 0.0 mm / 1.69 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| put_the_cream_cheese_in_the_bowl | gr1_fixed | 0.5 mm / 0.05 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| turn_on_the_stove | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| turn_on_the_stove | ur5e | 0.0 mm / 1.69 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| turn_on_the_stove | gr1_fixed | 0.5 mm / 0.05 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | ur5e | 0.0 mm / 1.69 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | gr1_fixed | 0.1 mm / 0.04 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | ur5e | 0.0 mm / 1.69 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | gr1_fixed | 0.1 mm / 0.04 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | ur5e | 0.0 mm / 1.69 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | gr1_fixed | 0.1 mm / 0.04 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | ur5e | 0.0 mm / 1.69 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | gr1_fixed | 1.8 mm / 0.70 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet | ur5e | 0.0 mm / 0.27 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet | gr1_fixed | 0.5 mm / 0.04 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it | ur5e | 0.0 mm / 1.69 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it | gr1_fixed | 1.8 mm / 0.71 deg | 0.00 mm | 0.95 / 0.04 | 0 | yes |
| STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | panda | 0.0 mm / 0.00 deg | 0.00 mm | 0.97 / 0.02 | 0 | yes |
| STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | ur5e | 0.0 mm / 0.02 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
| STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | gr1_fixed | 0.0 mm / 0.01 deg | 0.00 mm | 0.95 / 0.03 | 0 | yes |
