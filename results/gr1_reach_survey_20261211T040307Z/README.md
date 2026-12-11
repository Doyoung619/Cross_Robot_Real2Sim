# GR1 reach over all LIBERO tasks (20261211T040307Z)

Task-selection aid. For every LIBERO task: the share of the Panda's demo grip poses (every 10th frame, recorded scene) the fixed-body GR1 can reach (IK within 15 mm / 0.15 rad, joint limits, no arm link in the scene), with the GR1 at the best legal floor spot for that scene layout (feet on the floor, no body part inside the table or fixtures, waist leaning 26 degrees as in Doyoung's setup). Pass: at least 90%. Panda column: the Panda reaching its own sampled poses (control; should be near 100%). Script: `scripts/survey_gr1_reach.py`; details in `summary.json`.

## By scene layout

| Scene | Room | Tasks | Passing (>=90%) | Mean reach | GR1 base (m) |
|---|---|---|---|---|---|
| KITCHEN_SCENE10 | Kitchen_Tabletop | 6 | 5 | 91% | [-0.555, 0.205, 0.95] |
| KITCHEN_SCENE2 | Kitchen_Tabletop | 7 | 4 | 89% | [-0.555, 0.255, 0.95] |
| libero_goal | Tabletop | 10 | 4 | 80% | [-0.555, 0.28, 0.95] |
| STUDY_SCENE2 | Study_Tabletop | 4 | 3 | 91% | [-0.795, 0.105, 0.95] |
| KITCHEN_SCENE3 | Kitchen_Tabletop | 5 | 3 | 87% | [-0.555, 0.28, 0.95] |
| KITCHEN_SCENE4 | Kitchen_Tabletop | 7 | 3 | 81% | [-0.555, 0.255, 0.95] |
| KITCHEN_SCENE6 | Kitchen_Tabletop | 3 | 2 | 93% | [-0.555, 0.13, 0.95] |
| KITCHEN_SCENE1 | Kitchen_Tabletop | 5 | 2 | 85% | [-0.555, 0.23, 0.95] |
| KITCHEN_SCENE5 | Kitchen_Tabletop | 5 | 2 | 80% | [-0.555, 0.105, 0.95] |
| STUDY_SCENE3 | Study_Tabletop | 5 | 2 | 71% | [-0.795, 0.08, 0.95] |
| KITCHEN_SCENE8 | Kitchen_Tabletop | 3 | 1 | 90% | [-0.555, 0.03, 0.95] |
| KITCHEN_SCENE9 | Kitchen_Tabletop | 6 | 1 | 79% | [-0.555, 0.28, 0.95] |
| STUDY_SCENE4 | Study_Tabletop | 4 | 1 | 79% | [-0.795, 0.18, 0.95] |
| libero_spatial | Tabletop | 10 | 1 | 67% | [-0.555, 0.28, 0.95] |
| KITCHEN_SCENE7 | Kitchen_Tabletop | 3 | 0 | 89% | [-0.555, 0.155, 0.95] |
| STUDY_SCENE1 | Study_Tabletop | 5 | 0 | 71% | [-0.795, 0.28, 0.95] |
| LIVING_ROOM_SCENE1 | Living_Room_Tabletop | 5 | 0 | 0% | no legal spot |
| LIVING_ROOM_SCENE2 | Living_Room_Tabletop | 7 | 0 | 0% | no legal spot |
| LIVING_ROOM_SCENE3 | Living_Room_Tabletop | 5 | 0 | 0% | no legal spot |
| LIVING_ROOM_SCENE4 | Living_Room_Tabletop | 5 | 0 | 0% | no legal spot |
| LIVING_ROOM_SCENE5 | Living_Room_Tabletop | 5 | 0 | 0% | no legal spot |
| LIVING_ROOM_SCENE6 | Living_Room_Tabletop | 5 | 0 | 0% | no legal spot |
| libero_object | Floor | 10 | 0 | 0% | [-0.47, 0.23, 0.95] |

## All tasks, best first

| # | Task | Scene | GR1 reach | Panda control |
|---|---|---|---|---|
| 1 | put_the_bowl_on_the_stove | libero_goal | 100% | 100% |
| 2 | put_the_cream_cheese_in_the_bowl | libero_goal | 100% | 97% |
| 3 | libero_90/KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl | KITCHEN_SCENE2 | 100% | 100% |
| 4 | libero_90/KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet | KITCHEN_SCENE5 | 100% | 100% |
| 5 | libero_90/KITCHEN_SCENE9_turn_on_the_stove | KITCHEN_SCENE9 | 100% | 100% |
| 6 | libero_90/KITCHEN_SCENE8_turn_off_the_stove | KITCHEN_SCENE8 | 100% | 100% |
| 7 | libero_90/KITCHEN_SCENE3_turn_on_the_stove | KITCHEN_SCENE3 | 100% | 100% |
| 8 | libero_90/KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate | KITCHEN_SCENE2 | 99% | 100% |
| 9 | libero_90/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet | KITCHEN_SCENE4 | 99% | 100% |
| 10 | libero_90/KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet | KITCHEN_SCENE2 | 99% | 100% |
| 11 | libero_90/KITCHEN_SCENE6_close_the_microwave | KITCHEN_SCENE6 | 99% | 100% |
| 12 | libero_90/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it | KITCHEN_SCENE1 | 98% | 100% |
| 13 | libero_90/KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate | KITCHEN_SCENE2 | 98% | 100% |
| 14 | libero_90/KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet | KITCHEN_SCENE10 | 98% | 100% |
| 15 | libero_spatial/pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate | libero_spatial | 96% | 100% |
| 16 | turn_on_the_stove | libero_goal | 96% | 100% |
| 17 | libero_90/KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it | KITCHEN_SCENE10 | 96% | 100% |
| 18 | libero_90/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it | KITCHEN_SCENE3 | 96% | 100% |
| 19 | libero_90/KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it | KITCHEN_SCENE10 | 95% | 100% |
| 20 | open_the_top_drawer_and_put_the_bowl_inside | libero_goal | 95% | 100% |
| 21 | libero_90/KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet | KITCHEN_SCENE10 | 95% | 100% |
| 22 | libero_90/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet | KITCHEN_SCENE1 | 95% | 100% |
| 23 | libero_90/KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet | KITCHEN_SCENE5 | 94% | 100% |
| 24 | libero_90/KITCHEN_SCENE3_put_the_frying_pan_on_the_stove | KITCHEN_SCENE3 | 93% | 100% |
| 25 | libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | STUDY_SCENE2 | 93% | 100% |
| 26 | libero_90/KITCHEN_SCENE4_put_the_black_bowl_on_top_of_the_cabinet | KITCHEN_SCENE4 | 93% | 100% |
| 27 | libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy | STUDY_SCENE2 | 93% | 100% |
| 28 | libero_90/STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf | STUDY_SCENE4 | 92% | 100% |
| 29 | libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it | KITCHEN_SCENE6 | 91% | 100% |
| 30 | libero_90/STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy | STUDY_SCENE3 | 91% | 100% |
| 31 | libero_90/STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | STUDY_SCENE3 | 91% | 100% |
| 32 | libero_90/KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it | KITCHEN_SCENE10 | 91% | 100% |
| 33 | libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy | STUDY_SCENE2 | 90% | 100% |
| 34 | libero_90/KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet | KITCHEN_SCENE4 | 90% | 100% |
| 35 | libero_90/KITCHEN_SCENE7_put_the_white_bowl_on_the_plate | KITCHEN_SCENE7 | 90% | 100% |
| 36 | libero_90/KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate | KITCHEN_SCENE7 | 89% | 100% |
| 37 | libero_90/KITCHEN_SCENE2_put_the_middle_black_bowl_on_top_of_the_cabinet | KITCHEN_SCENE2 | 89% | 100% |
| 38 | libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy | STUDY_SCENE2 | 89% | 100% |
| 39 | libero_90/STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy | STUDY_SCENE3 | 89% | 100% |
| 40 | libero_90/KITCHEN_SCENE7_open_the_microwave | KITCHEN_SCENE7 | 89% | 100% |
| 41 | libero_90/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy | STUDY_SCENE1 | 89% | 100% |
| 42 | libero_90/KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove | KITCHEN_SCENE8 | 89% | 100% |
| 43 | libero_90/KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug | KITCHEN_SCENE6 | 87% | 100% |
| 44 | put_the_bowl_on_top_of_the_cabinet | libero_goal | 87% | 100% |
| 45 | libero_90/KITCHEN_SCENE9_put_the_white_bowl_on_top_of_the_cabinet | KITCHEN_SCENE9 | 85% | 100% |
| 46 | libero_spatial/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate | libero_spatial | 85% | 100% |
| 47 | libero_90/STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf | STUDY_SCENE4 | 85% | 100% |
| 48 | libero_90/KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet | KITCHEN_SCENE1 | 83% | 100% |
| 49 | libero_10/KITCHEN_SCENE8_put_both_moka_pots_on_the_stove | KITCHEN_SCENE8 | 83% | 100% |
| 50 | libero_90/KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf | KITCHEN_SCENE9 | 83% | 100% |
| 51 | libero_90/KITCHEN_SCENE1_put_the_black_bowl_on_top_of_the_cabinet | KITCHEN_SCENE1 | 81% | 100% |
| 52 | libero_90/STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf | STUDY_SCENE4 | 81% | 100% |
| 53 | libero_90/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy | STUDY_SCENE1 | 81% | 100% |
| 54 | libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it | KITCHEN_SCENE4 | 81% | 97% |
| 55 | libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate | libero_spatial | 81% | 100% |
| 56 | libero_90/KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer | KITCHEN_SCENE4 | 80% | 100% |
| 57 | put_the_bowl_on_the_plate | libero_goal | 80% | 100% |
| 58 | libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it | KITCHEN_SCENE3 | 79% | 100% |
| 59 | libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate | libero_spatial | 78% | 100% |
| 60 | libero_90/KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet | KITCHEN_SCENE5 | 78% | 100% |
| 61 | libero_90/KITCHEN_SCENE9_put_the_frying_pan_on_the_cabinet_shelf | KITCHEN_SCENE9 | 74% | 100% |
| 62 | libero_90/KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it | KITCHEN_SCENE10 | 74% | 100% |
| 63 | libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate | libero_spatial | 73% | 100% |
| 64 | open_the_middle_drawer_of_the_cabinet | libero_goal | 71% | 100% |
| 65 | libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy | STUDY_SCENE1 | 71% | 100% |
| 66 | libero_90/KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle | KITCHEN_SCENE2 | 70% | 100% |
| 67 | put_the_wine_bottle_on_the_rack | libero_goal | 70% | 100% |
| 68 | libero_90/KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack | KITCHEN_SCENE4 | 70% | 100% |
| 69 | libero_90/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy | STUDY_SCENE1 | 70% | 100% |
| 70 | libero_90/KITCHEN_SCENE3_put_the_moka_pot_on_the_stove | KITCHEN_SCENE3 | 69% | 100% |
| 71 | libero_90/KITCHEN_SCENE9_put_the_frying_pan_on_top_of_the_cabinet | KITCHEN_SCENE9 | 69% | 100% |
| 72 | libero_spatial/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate | libero_spatial | 68% | 100% |
| 73 | libero_90/KITCHEN_SCENE5_put_the_black_bowl_on_the_plate | KITCHEN_SCENE5 | 67% | 100% |
| 74 | libero_90/KITCHEN_SCENE1_put_the_black_bowl_on_the_plate | KITCHEN_SCENE1 | 66% | 100% |
| 75 | libero_spatial/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate | libero_spatial | 66% | 100% |
| 76 | libero_90/KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it | KITCHEN_SCENE9 | 66% | 100% |
| 77 | libero_90/KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate | KITCHEN_SCENE2 | 65% | 100% |
| 78 | put_the_wine_bottle_on_top_of_the_cabinet | libero_goal | 65% | 100% |
| 79 | libero_90/KITCHEN_SCENE5_put_the_black_bowl_on_top_of_the_cabinet | KITCHEN_SCENE5 | 61% | 100% |
| 80 | libero_90/STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf | STUDY_SCENE4 | 58% | 100% |
| 81 | libero_spatial/pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate | libero_spatial | 57% | 100% |
| 82 | libero_90/STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy | STUDY_SCENE3 | 56% | 100% |
| 83 | libero_90/KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet | KITCHEN_SCENE4 | 55% | 100% |
| 84 | libero_90/STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy | STUDY_SCENE1 | 47% | 100% |
| 85 | libero_spatial/pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate | libero_spatial | 35% | 100% |
| 86 | push_the_plate_to_the_front_of_the_stove | libero_goal | 32% | 100% |
| 87 | libero_spatial/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate | libero_spatial | 32% | 100% |
| 88 | libero_90/STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy | STUDY_SCENE3 | 27% | 100% |
| 89 | libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 90 | libero_object/pick_up_the_bbq_sauce_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 91 | libero_object/pick_up_the_butter_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 92 | libero_object/pick_up_the_chocolate_pudding_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 93 | libero_object/pick_up_the_cream_cheese_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 94 | libero_object/pick_up_the_ketchup_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 95 | libero_object/pick_up_the_milk_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 96 | libero_object/pick_up_the_orange_juice_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 97 | libero_object/pick_up_the_salad_dressing_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 98 | libero_object/pick_up_the_tomato_sauce_and_place_it_in_the_basket | libero_object | 0% | 100% |
| 99 | libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket | LIVING_ROOM_SCENE1 | 0% | 100% |
| 100 | libero_10/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket | LIVING_ROOM_SCENE2 | 0% | 100% |
| 101 | libero_10/LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket | LIVING_ROOM_SCENE2 | 0% | 100% |
| 102 | libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate | LIVING_ROOM_SCENE5 | 0% | 100% |
| 103 | libero_10/LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate | LIVING_ROOM_SCENE6 | 0% | 100% |
| 104 | libero_90/LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket | LIVING_ROOM_SCENE1 | 0% | 100% |
| 105 | libero_90/LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket | LIVING_ROOM_SCENE1 | 0% | 100% |
| 106 | libero_90/LIVING_ROOM_SCENE1_pick_up_the_ketchup_and_put_it_in_the_basket | LIVING_ROOM_SCENE1 | 0% | 100% |
| 107 | libero_90/LIVING_ROOM_SCENE1_pick_up_the_tomato_sauce_and_put_it_in_the_basket | LIVING_ROOM_SCENE1 | 0% | 100% |
| 108 | libero_90/LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket | LIVING_ROOM_SCENE2 | 0% | 100% |
| 109 | libero_90/LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket | LIVING_ROOM_SCENE2 | 0% | 100% |
| 110 | libero_90/LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket | LIVING_ROOM_SCENE2 | 0% | 100% |
| 111 | libero_90/LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket | LIVING_ROOM_SCENE2 | 0% | 100% |
| 112 | libero_90/LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket | LIVING_ROOM_SCENE2 | 0% | 100% |
| 113 | libero_90/LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray | LIVING_ROOM_SCENE3 | 0% | 100% |
| 114 | libero_90/LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray | LIVING_ROOM_SCENE3 | 0% | 100% |
| 115 | libero_90/LIVING_ROOM_SCENE3_pick_up_the_cream_cheese_and_put_it_in_the_tray | LIVING_ROOM_SCENE3 | 0% | 100% |
| 116 | libero_90/LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray | LIVING_ROOM_SCENE3 | 0% | 100% |
| 117 | libero_90/LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray | LIVING_ROOM_SCENE3 | 0% | 100% |
| 118 | libero_90/LIVING_ROOM_SCENE4_pick_up_the_black_bowl_on_the_left_and_put_it_in_the_tray | LIVING_ROOM_SCENE4 | 0% | 100% |
| 119 | libero_90/LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray | LIVING_ROOM_SCENE4 | 0% | 100% |
| 120 | libero_90/LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray | LIVING_ROOM_SCENE4 | 0% | 100% |
| 121 | libero_90/LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray | LIVING_ROOM_SCENE4 | 0% | 100% |
| 122 | libero_90/LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray | LIVING_ROOM_SCENE4 | 0% | 100% |
| 123 | libero_90/LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate | LIVING_ROOM_SCENE5 | 0% | 100% |
| 124 | libero_90/LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate | LIVING_ROOM_SCENE5 | 0% | 100% |
| 125 | libero_90/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate | LIVING_ROOM_SCENE5 | 0% | 100% |
| 126 | libero_90/LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate | LIVING_ROOM_SCENE5 | 0% | 100% |
| 127 | libero_90/LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate | LIVING_ROOM_SCENE6 | 0% | 100% |
| 128 | libero_90/LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate | LIVING_ROOM_SCENE6 | 0% | 100% |
| 129 | libero_90/LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate | LIVING_ROOM_SCENE6 | 0% | 100% |
| 130 | libero_90/LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate | LIVING_ROOM_SCENE6 | 0% | 100% |
