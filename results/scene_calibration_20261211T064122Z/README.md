# Robot placement per scene layout (20261211T064122Z)

Reach = share of the Panda's demo grip poses (every 10th frame, recorded scenes) the robot can reach by IK (15 mm / 0.15 rad, joint limits, no arm in the scene). Pass: at least 90%. UR5e pedestal and GR1 feet on the floor; no fixed robot part inside the table or fixtures. Script: `scripts/calibrate_scenes.py`.

| Robot | Scene | Base (m) | Body check (worst, m) | Reach per task |
|---|---|---|---|---|
| ur5e | libero_goal | [-0.66, 0.0, 0.912] | ok (0.0, floor -0.0055) | put_the_bowl_on_the_stove 100%; put_the_cream_cheese_in_the_bowl 100%; turn_on_the_stove 100% |
| ur5e | KITCHEN_SCENE2 | [-0.66, 0.0, 0.912] | ok (0.0, floor -0.0055) | KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl 100%; KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate 100%; KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet 100% |
| ur5e | KITCHEN_SCENE5 | [-0.66, 0.0, 0.912] | ok (0.0, floor -0.0055) | KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet 100% |
| ur5e | KITCHEN_SCENE4 | [-0.66, 0.1, 0.912] | ok (-0.0004, floor -0.0055) | KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet 98% |
| ur5e | KITCHEN_SCENE1 | [-0.66, 0.0, 0.912] | ok (0.0, floor -0.0055) | KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it 99% |
| ur5e | STUDY_SCENE2 | [-0.9, 0.0, 0.912] | ok (0.0406, floor -0.0055) | STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy 100% |
| gr1_fixed | libero_goal | [-0.555, 0.28, 0.95] | ok (0.0, floor -0.013) | put_the_bowl_on_the_stove 100%; put_the_cream_cheese_in_the_bowl 100%; turn_on_the_stove 96% |
| gr1_fixed | KITCHEN_SCENE2 | [-0.555, 0.255, 0.95] | ok (0.0, floor -0.013) | KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl 100%; KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate 99%; KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet 99% |
| gr1_fixed | KITCHEN_SCENE5 | [-0.555, 0.105, 0.95] | ok (0.0, floor -0.013) | KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet 100% |
| gr1_fixed | KITCHEN_SCENE4 | [-0.555, 0.255, 0.95] | ok (0.0, floor -0.013) | KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet 99% |
| gr1_fixed | KITCHEN_SCENE1 | [-0.555, 0.18, 0.95] | ok (0.0, floor -0.013) | KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it 98% |
| gr1_fixed | STUDY_SCENE2 | [-0.795, 0.105, 0.95] | ok (0.0, floor -0.013) | STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy 93% |

Panda control: put_the_bowl_on_the_stove 98%; put_the_cream_cheese_in_the_bowl 98%; turn_on_the_stove 100%; KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl 100%; KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate 100%; KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet 100%; KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet 100%; KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet 99%; KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it 100%; STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy 100%
