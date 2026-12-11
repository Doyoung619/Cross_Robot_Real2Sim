# Reference policies on the benchmark (20261211T194323Z)

Held success (goal true for 1 s within 300 steps), no practice on the target robot (K = 0), mean over the 10 tasks. Hold still and demo replay: sealed evaluation runs, 50 evaluation starts per task and robot (training seed 0; both policies are deterministic). Demo replay with correction (the task-validation check, spec §9.3) ran in the demos' own object layouts (10 demos per task and robot) and uses the Panda's hand path, so it is not a benchmark score. Script: `scripts/plot_reference_policies.py`.

![reference policies](chart.png)

| Policy | Panda | UR5e | GR1 |
|---|---|---|---|
| Hold still | 0% | 0% | 0% |
| Demo replay | 63% | 54% | 32% |
| Demo replay with correction | 95% | 77% | 60% |

## Per task

| Task | Demo replay Panda | Demo replay UR5e | Demo replay GR1 | Demo replay with correction Panda | Demo replay with correction UR5e | Demo replay with correction GR1 |
|---|---|---|---|---|---|---|
| put the bowl on the stove | 92% | 92% | 96% | 100% | 100% | 100% |
| put the cream cheese in the bowl | 48% | 38% | 34% | 90% | 90% | 40% |
| turn on the stove | 96% | 96% | 82% | 100% | 100% | 100% |
| KSCENE1 open the top drawer of the cabinet and put the bowl in it | 48% | 14% | 6% | 100% | 20% | 20% |
| KSCENE2 open the top drawer of the cabinet | 94% | 56% | 8% | 100% | 40% | 60% |
| KSCENE2 put the black bowl at the back on the plate | 34% | 20% | 0% | 90% | 80% | 40% |
| KSCENE2 stack the middle black bowl on the back black bowl | 26% | 32% | 0% | 80% | 90% | 10% |
| KSCENE4 put the black bowl in the bottom drawer of the cabinet | 76% | 74% | 0% | 100% | 80% | 70% |
| KSCENE5 close the top drawer of the cabinet | 94% | 100% | 96% | 100% | 100% | 90% |
| SSCENE2 pick up the book and place it in the front compartment of the caddy | 18% | 16% | 0% | 90% | 70% | 70% |
