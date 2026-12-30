# CortexFrame
Motor fMRI repeatability across ten participants and two visits, plus a C++ tracking simulator and ROS 2 message checks.

**How much does a motor fMRI map change between visits?** This project measures repeatability in ten people, then explores a separate engineering problem in a virtual tracking experiment. Both show how the choice of measurement can change a conclusion.

Keeni Rajesh Babu · Medical imaging and data science portfolio

[Tracking replay](#can-motion-history-reveal-a-tool-shift) · [Study methods](docs/METHODS.md) · [Analysis plan](docs/PROTOCOL.md) · [Participant scores](results/participant_scores.csv) · [Summary statistics](results/summary.csv)

## Motor fMRI across two visits

The pipeline processes paired T1 and functional scans from all ten participants in [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114). Of 3,680 functional volumes, 3,600 entered the task model after removal of four initial frames per run. Each participant contributes one paired score per task.

| Movement | Pilot r | Median r in the other nine | Median r in all ten | 95% bootstrap interval for all ten |
|---|---:|---:|---:|---:|
| Finger | 0.327 | 0.558 | 0.545 | 0.394–0.651 |
| Foot | 0.348 | 0.556 | 0.549 | 0.502–0.622 |
| Lips | 0.087 | 0.499 | 0.481 | 0.381–0.586 |

The pilot had the lowest foot and lip correlations in this dataset. Correlation uses unthresholded spatial maps. Dice measures overlap after selecting positive responses. The task with the highest median Dice changed from finger movement at t > 3 to lip movement at t > 5.

| Median Dice | t > 3 | t > 4 | t > 5 |
|---|---:|---:|---:|
| Finger | 0.440 | 0.368 | 0.348 |
| Foot | 0.364 | 0.340 | 0.259 |
| Lips | 0.394 | 0.368 | 0.388 |

The [wider-grid sensitivity check](results/wider_summary.csv) changed all three median correlations by less than 0.002. Individual differences were larger. The biggest change was 0.022 for lip movement in participant 04.

## Tracking failure experiment

A C++17 forward-kinematics simulation generates a virtual arm trajectory. Python estimates the pose from six noisy markers and writes a ROS 2 recording. A stale-frame check and a residual check rejected all 25 stale frames and all 25 outlier frames. They accepted all 30 frames with an injected 6 mm tool displacement because that offset left the reference markers consistent.

One deterministic run contains 240 frames at 20 Hz. The three fault windows are contiguous events. A round-trip check verifies 670 serialised messages. The image and simulation frames are independent. There is no hardware interface.

### Can motion history reveal a tool shift?

**The shift is visible at its edges.** At a 3 mm threshold, a second check flagged frames 165 and 166 as the tool moved off course. It fell silent for the remaining 28 displaced frames. It also flagged nominal frames 195 and 196 when the tool returned. Frame numbers start at zero.

The [C++17 detector](robot/innovation.cpp) predicts the next position from the last two accepted positions, assuming constant velocity at 50 ms intervals. It reports the Euclidean distance between prediction and observation in mm. A constant offset cancels once all three positions share it. A sudden change in actual motion can also trigger an alert.

| Threshold | Alerts during displacement (30 scored) | Alerts during nominal motion (154 scored) |
|---:|---:|---:|
| 1 mm | 6 | 36 |
| 2 mm | 3 | 3 |
| 3 mm | 2 | 2 |
| 5 mm | 2 | 2 |
| 8 mm | 0 | 0 |

The [replay](robot/replay.py) passes only time, acceptance status and estimated position to the detector. It uses fault labels for scoring afterward. The 50 rejected frames reset history. Six accepted frames are warm-up samples across three segments. Alerts use a strict greater-than comparison and leave the original tracker decisions unchanged.

Run this from the repository root with Python 3.12, NumPy, SciPy and g++ to regenerate the [threshold sweep and frame indices](results/innovation.csv) in memory. All intermediate files stay in a temporary directory.

```bash
python -m robot.replay
python -m unittest discover -s tests -p test_replay.py -v
```

This exploratory sweep uses one simulated displacement and one recovery. Adjacent alerts share samples. A persistent offset would require an independent position reference to confirm. The replay measures neither hardware latency nor clinical performance.

## Reproduce the results

Use Python 3.12 from the repository root. Create and activate a virtual environment. The default tests verify the published results, geometry and simulator without downloading MRI data. They require a C++17 compiler named g++ on the search path.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For the full MRI analysis, use a working copy. These commands download approximately 660 MiB of public data, verify 44 input hashes, fit the original models and overwrite the result tables. Use one worker to keep memory use down. The final step runs the additional imaging checks on the generated maps.

```bash
python -m fusion.run --workers 1
python -m fusion.summarise
python -m fusion.coverage
python -m unittest discover -s tests -v
```

To generate the simulator outputs separately on Linux or macOS with g++ installed, run the following commands. The bag utility validates an existing recording. Move the generated results/bench_ros2 folder aside to generate a fresh one.

```bash
g++ -std=c++17 -O2 robot/arm.cpp -o arm_demo
./arm_demo > results/arm.csv
python -m robot.tracker
python -m robot.bag
```

## Interpretation and credits

The analysis uses Python, NumPy, SciPy, NiBabel, SimpleITK and VTK. The intervals resample complete participants 10,000 times. All ten people came from one dataset. The pilot informed the analysis choices. The display thresholds are exploratory. Registration similarity cannot establish anatomical accuracy.

The public release contains code, methods and numerical results. MRI source files, generated imaging volumes and the interactive application are excluded. This independent AI-assisted portfolio study has no clinical validation. No robot, patient or live scanner was connected.

Source data and protocol from Gorgolewski et al. (2013), [A test-retest fMRI dataset for motor, language and spatial attention functions](https://doi.org/10.1186/2047-217X-2-6). [Dataset DOI](https://doi.org/10.18112/openneuro.ds000114.v1.0.1) · [Exact file digests](fusion/cohort_sources.json)
