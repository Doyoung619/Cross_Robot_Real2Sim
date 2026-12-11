# Start-state banks v1 (20261211T033052Z)

Per task: 50 evaluation starts (official LIBERO starts, fixtures placed by env.reset() with seed 1000+i) and 16 adaptation starts (LIBERO's placement sampler, seeds from 2000). Each start is checked per robot: robot not inside the scene at home, no fixed robot part inside the table/fixtures, objects move < 5 mm while the robot holds still 20 steps, and applying it twice gives the same state. Script: `scripts/build_start_banks.py`; hashes and exclusions: `configs/benchmark/banks/v1.json`.

## Valid starts per robot (evaluation / adaptation)

| Task | panda | ur5e | gr1_fixed | Closest to a demo start |
|---|---|---|---|---|
| open_the_middle_drawer_of_the_cabinet | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 7.3 mm |
| open_the_top_drawer_and_put_the_bowl_inside | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 7.2 mm |
| push_the_plate_to_the_front_of_the_stove | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 5.2 mm |
| put_the_bowl_on_the_plate | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 8.8 mm |
| put_the_bowl_on_the_stove | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 6.7 mm |
| put_the_bowl_on_top_of_the_cabinet | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 6.5 mm |
| put_the_cream_cheese_in_the_bowl | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 6.9 mm |
| put_the_wine_bottle_on_the_rack | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 7.5 mm |
| put_the_wine_bottle_on_top_of_the_cabinet | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 5.2 mm |
| turn_on_the_stove | 50/50 / 16/16 | 50/50 / 16/16 | 50/50 / 16/16 | 8.9 mm |

## Exclusions

None.
