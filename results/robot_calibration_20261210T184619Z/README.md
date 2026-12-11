# Robot calibration and reachability (20261210T184619Z)

Target: the Panda's grip pose at every 10th frame of all 500 LIBERO-Goal demos, in each demo's recorded scene. Reachable = IK within 15 mm / 0.15 rad, inside joint limits, no arm link in the scene. Candidate base positions are first screened by a body check: no fixed robot part (base, pedestal, the welded GR1 body) may be inside the table or kitchen fixtures (touching allowed, 1 mm tolerance). The GR1 keeps its earlier base height (feet on the floor). Pass: at least 90% per task (spec §9.3 check 2). The Panda column is a control: the Panda reaching its own poses.

| Task | panda | ur5e | gr1_fixed |
|---|---|---|---|
| open_the_middle_drawer_of_the_cabinet | 100% | 99% | 71% |
| open_the_top_drawer_and_put_the_bowl_inside | 100% | 100% | 95% |
| push_the_plate_to_the_front_of_the_stove | 100% | 100% | 32% |
| put_the_bowl_on_the_plate | 99% | 100% | 80% |
| put_the_bowl_on_the_stove | 98% | 100% | 100% |
| put_the_bowl_on_top_of_the_cabinet | 100% | 100% | 87% |
| put_the_cream_cheese_in_the_bowl | 98% | 100% | 100% |
| put_the_wine_bottle_on_the_rack | 100% | 99% | 70% |
| put_the_wine_bottle_on_top_of_the_cabinet | 100% | 100% | 65% |
| turn_on_the_stove | 100% | 100% | 96% |

- **ur5e**: base [-0.66, 0.1, 1.012] (offset from default [0.0, 0.1, 0.1]); coarse best on grid edge: no; body check (fixed parts vs table/fixtures, every demo scene): pass, closest -0 mm, floor 50 mm; candidate bases excluded by it: {'coarse': 180, 'fine': 66}; home pose reachable: True; tasks below 90%: none
- **gr1_fixed**: base [-0.555, 0.28, 0.95] (offset from default [-0.025, 0.05, 0.0]); coarse best on grid edge: no; body check (fixed parts vs table/fixtures, every demo scene): pass, closest 0 mm, floor -13 mm; candidate bases excluded by it: {'coarse': 48, 'fine': 9}; home pose reachable: True; tasks below 90%: open_the_middle_drawer_of_the_cabinet, push_the_plate_to_the_front_of_the_stove, put_the_bowl_on_the_plate, put_the_bowl_on_top_of_the_cabinet, put_the_wine_bottle_on_the_rack, put_the_wine_bottle_on_top_of_the_cabinet
