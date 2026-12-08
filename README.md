# AI Self-Driving Cars — educational simulation

An offline computer-vision and control demonstration for an AI internship. It is **not a real autonomous driving system**. No hardware, live vehicle, steering or braking interface is provided. Do not use it to control a vehicle or make safety decisions.

## Features
- OpenCV perspective transform, grayscale/HSV masking, Canny edges and probabilistic Hough line detection.
- Lane-center estimation with abstention if two plausible boundaries are unavailable.
- Basic perception: HSV contour detection of a deliberately orange synthetic obstacle marker, not general vehicle/pedestrian detection.
- Offline annotated video and per-frame CSV logs.
- Bounded PID demonstration on abstract normalized lateral-offset dynamics with integral clipping and reset on missing measurements.
- Reproducible scenario dataset, metrics, six charts, ten unit tests and an executed notebook.

## Setup
Python 3.10 or newer. Extract the ZIP and open a terminal in this directory.

```bash
python -m pip install -r requirements.txt
python make_demo.py
python evaluate.py
python -m unittest discover -s tests -v
jupyter notebook
```
Open `self_driving_cars.ipynb` and run all cells. The notebook regenerates the demo clips and outputs. No deep learning libraries or external data are required. Tested with Python 3 and OpenCV 4.13.0.

## Offline video demonstration
```bash
python run_video.py --input data/clear.mp4 --output outputs/my_demo.mp4
```
The output is annotated video and a same-name CSV. The input must be a readable video distinct from the output. MP4 encoding requires OpenCV codec support. The fixed trapezoid and thresholds are matched to the bundled simulator; they are not camera calibration for external footage.

## Data source and handling
All bundled clips are original synthetic scenes produced by `make_demo.py`, using reproducible random seeds. Each has 45 frames at 15 fps, with per-frame ground truth in `data/labels.csv`. Five scenarios: clear, dim, dashed, one boundary occluded, both boundaries missing. Orange props appear in frames 10–26 of each clip. Lane center is the average of the two generated integer lane positions, at bird's-eye scale. No model fitting or train/test split is needed for this classical CV approach. These scenario tests use the same known geometry as the algorithm and are not independent real-world validation. The synthetic clips contain neither real roads nor actual obstacles. For optional independent research footage, see [TuSimple benchmark](https://github.com/TuSimple/tusimple-benchmark); it is not bundled, downloaded or evaluated. Its original annotation format would need a separate evaluation adapter and independent camera calibration.

## Approach
Input frame → perspective warp → white-marking mask → Canny → Hough segments → left/right boundary estimates → lane center or abstention. In parallel, HSV orange segmentation → contour filtering → synthetic marker flag. The annotated offline output contains only perception indicators. The PID experiment is separate: simulated offset → synthetic observation → measured center error → bounded normalized PID output → abstract point update. There is no physical vehicle model. PID gains are illustrative and not transferable to actual steering.

## Measured demonstration results
| Metric | Result |
|---|---:|
| Synthetic test frames | 225 |
| Both boundaries visible | 135 |
| Lane estimate availability on visible frames | 135/135 (100%) |
| Abstention with one or both lanes missing | 90/90 (100%) |
| Lane-center MAE on valid visible frames | 1.1243 bird-view pixels |
| Orange-marker precision / recall | 1.00 / 1.00 |
| Marker TN / FP / FN / TP | 140 / 0 / 0 / 85 |
| PID final recorded absolute offset | 0.05346 normalized units |
| No-control final recorded absolute offset | 0.45550 normalized units |
| Unit tests | 10 passed |

These numbers are controlled synthetic demonstrations only. They cannot be interpreted as real-road accuracy, collision avoidance, driving safety, or a validated steering controller. Pixel error is not physical distance. Processing FPS in the CSV is specific to the test machine and includes offline encoding and processing. No claim about real-time operation is made.

## Screenshots and outputs
![Pipeline examples](outputs/01_pipeline_examples.png)
![PID response](outputs/05_pid_response.png)

See `outputs/` for six PNG charts, five annotated MP4 clips, per-frame CSVs, aggregate metrics JSON, scenario summary, PID trace and test log. The notebook contains charts and measured results. Source files: `pipeline.py`, `make_demo.py`, `run_video.py`, `evaluate.py` and `tests/test_pipeline.py`.

## Limitations and next steps
The simulator uses straight synthetic lane markings and a fixed perspective. The color heuristic cannot recognize real objects. Curves, changing camera geometry, road glare, shadows, rain, diverse lane markings and other traffic are not validated. PID compares two runs in an abstract normalized state model, not a car. Missing measurements result in abstention/reset, not a safe-stop policy. No physical deployment is supported. The starter archive URL was not supplied; this implementation was created independently.

## GitHub submission
Create a public repository named `ai-self-driving-cars` at https://github.com/new, then run:

```bash
git init
git add .
git commit -m "AI Self-Driving Cars simulation project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/ai-self-driving-cars.git
git push -u origin main
```
Replace YOUR_USERNAME. Submit the resulting public repository URL. Do not upload restricted external footage. Repository publication is not performed by this package.

## References
- OpenCV Canny tutorial: https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
- OpenCV Hough lines tutorial: https://docs.opencv.org/4.x/d6/d10/tutorial_py_houghlines.html
- OpenCV perspective transformation: https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html
- TuSimple benchmark: https://github.com/TuSimple/tusimple-benchmark
- Scikit-learn metrics: https://scikit-learn.org/stable/modules/model_evaluation.html
- GitHub docs: https://docs.github.com/en/get-started
