# Dofbot | Inverse Kinematics for a Five-Axis Robot Arm

A comparison of closed-form inverse kinematics, numerical optimization, and learned joint proposals on 1,000 reachable poses. The benchmark measures where the gripper ends up and which way it points.

**432 targets had two valid joint configurations.** For target 40, the elbow angles differ by about 120°, yet both solutions put the gripper in the same pose. Training against a single reference configuration can penalize a perfectly good answer.

| Target 40 · radians | Base | Shoulder | Elbow | Wrist pitch | Wrist roll |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sampled configuration | −0.4728 | 1.0028 | **2.6169** | −0.0506 | 2.0284 |
| Alternative analytical solution | −0.4728 | 2.0498 | **0.5231** | 0.9963 | 2.0284 |

[Interactive report](report.html) · [Report preview](results/preview.png) · [Per-target errors](results/errors.csv) · [Reproduce the benchmark](#reproduce-the-benchmark)

## From a block transfer to a pose benchmark

In a PyBullet simulation, the gripper lifted a block to a peak center height of 65.26 mm and set it down 6.61 mm from its target in the horizontal plane.

| Lift · 10.0 s | Release and retreat · 25.7 s |
| --- | --- |
| ![Gripper holding the green block](results/lift.png) | ![Block resting near the target after release](results/final.png) |

This transfer used a joint-limited numerical solver. Contact, friction, and the timing of release all affected the final placement. To isolate the solver, the benchmark removes the block and feeds each predicted joint configuration through forward kinematics.

An [earlier model evaluation](results/archive.json) passed every target within 10 mm and 5°. Tightening those limits to 1 mm and 1° left 639 passes. That prompted a second experiment separating candidate selection from geometric refinement.

## How much does refinement help?

The table uses **one newly trained pair of networks** throughout. Each trained for 80 epochs on 60,000 sampled configurations with seed 42. The test poses come from a separate draw of 1,000 joint configurations using seed 2025. Every target is reachable by construction.

| Method | Mean position error | 95th percentile | Within 1 mm and 1° | Within 10 mm and 5° |
| --- | ---: | ---: | ---: | ---: |
| Closed-form IK | <0.001 mm | <0.001 mm | 1,000 | 1,000 |
| Joint midpoints, 30 iterations | 240.579 mm | 500.943 mm | 103 | 112 |
| Learned selection | 2.322 mm | 4.834 mm | 124 | 988 |
| Geometric reranking alone | 2.322 mm | 4.834 mm | 124 | 988 |
| Refine selected candidate twice | 0.277 mm | 1.183 mm | **923** | 999 |
| Refine both candidates twice each | 0.275 mm | 1.183 mm | **924** | 999 |
| Both refined, tool length overestimated by 2 mm | 2.100 mm | 2.342 mm | 0 | 999 |

**Refining the second branch added one pass.** The first two updates on the selected branch accounted for nearly all the improvement. Target 786 shows a failure case. The network starts far from either feasible solution, and two local updates leave errors of 19.39 mm and 10.95°.

Calibration had a much larger effect. Changing the solver's assumed tool length from 95 to 97 mm while evaluating at 95 mm preserved all 999 passes at the looser tolerance. Under the tighter criterion the count fell from 924 to zero.

For this known geometry, the closed-form method is the strongest choice. It shares parameters with the target generator, so its near-zero residual measures mathematical consistency. The midpoint baseline uses a single fixed starting point. The methods have different compute budgets, and the tests cover neither collision avoidance nor hardware accuracy.

## Solver design

| Component | Implementation |
| --- | --- |
| [Forward model](arm.py) | Preserve the five joint axes, mounting offsets, and tool center from the simulation. The maximum position difference against 1,000 archived target poses was below 0.00002 mm. |
| [Analytical inverse](analytic.py) | Use the three parallel pitch axes to reduce the problem to a planar triangle. Enumerate base and elbow branches, enforce limits, and check each solution by forward substitution. |
| [Networks](networks.py) · [Training](learn.py) | Train a residual forward model, freeze it, and score two inverse proposals per target. Sine and cosine pairs keep the periodic joints continuous across ±π. |
| [Benchmark](benchmark.py) · [Demo](demo.py) | Apply damped least squares with a spatial Jacobian. Reject steps that increase weighted error. Rank refined candidates by their larger normalized pose error. |
| [Report](report.py) · [Template](viewer.html) | Combine the tolerance controls and the separate, downsampled block-transfer trace in a standalone page. |
| [Archive audit](archive.py) · [Tests](test_arm.py) | Cross-check simulation records, numerical derivatives, limits, unreachable poses, and replay results. |

## Reproduce the benchmark

The [saved proposals](results/starts.csv) contain two five-angle predictions and the selected branch per target. The replay regenerates target poses from the seed, so it needs neither a simulator nor trained weights.

```bash
python -m pip install -r requirements.txt
python demo.py 40
python demo.py 786
python -m unittest -v
python benchmark.py
python report.py --folder runs/replay --output runs/replay.html
```

Open `runs/replay.html` to adjust the tolerances. Compare `runs/replay/summary.json` with the [reference statistics](results/summary.json).

<details>
<summary>Train a new pair of networks</summary>

```bash
python -m pip install -r requirements-train.txt
python learn.py
python benchmark.py --starts runs/starts.csv --out runs/fresh
python report.py --folder runs/fresh --output runs/fresh.html
```

Tested with Python 3.13, NumPy 2.2.6, SciPy 1.16.2, and PyTorch 2.11 on CPU. New training runs may vary across environments. The archived PyBullet data and the fresh training pipeline are independent.

</details>
