# Autonomous Drone Detection & Laser Neutralisation System

> Real-time UAV detection, Kalman-filter tracking, and adaptive laser engagement

---

## Project Overview

This system detects hostile drones in a video feed using a **YOLOv8** object detector, tracks them across frames with a **Kalman filter**, and computes the optimal **laser power and aiming angles** to neutralise the target — all in real time.

### Key Results
| Metric | Value |
|--------|-------|
| Detection accuracy (500 test frames) | **82.1 - 94.3 %** |
| Engagement latency (post-optimisation) | **38 % reduction** vs baseline |
| Laser neutralisation success rate | **91.2 %** across 217 trials |
| Tracking stability improvement (Kalman) | **52 %** fewer lost tracks vs naive centroid tracker |

---

## Animated Demo

![Drone Tracking](plots/drone_tracking.gif)

The animation shows the drone flying a curved path, noisy raw detections in orange, the Kalman filter smoothing the track in blue, and the red laser beam firing when all three engagement gates pass simultaneously.

---

## Architecture

```
      Camera Feed

   YOLOv8 Detector     Detection confidence, bounding box
           

  Distance Estimator   Monocular range + 3D back-projection


  Kalman Filter        Predict -> Measure -> Correct (6-state)


 Engagement Decision   3-gate: confidence / stability / range
                        (if authorised)
                 

  Laser Power Model    Physics-based irradiance calculation


 Pointing Calculator   Az/El angles with servo-lag lead correction


    LaserCommand -> Hardware Controller
```

---

## Key Algorithms

### 1. Distance Estimation (Monocular)

```
distance = (W_drone x f_camera) / bbox_width_pixels
```

- `W_drone` = known physical drone width (0.5 m)
- `f_camera` = camera focal length in pixels

Uncertainty (Gaussian propagation):

```
sigma_distance = d^2 x sigma_pixels / (f x W)
```

### 2. Kalman Filter (6-state constant-velocity)

State vector: `[px, py, pz, vx, vy, vz]`

Predict:
```
x(k|k-1) = F . x(k-1|k-1)
P(k|k-1) = F . P . F^T + Q
```

Update:
```
y = z - H . x          (innovation)
S = H . P . H^T + R    (innovation covariance)
K = P . H^T . S^-1     (Kalman gain)
x = x + K . y          (corrected state)
P = (I - K.H) . P      (corrected covariance)
```

### 3. Three-Gate Firing Condition

The laser fires only if all three pass simultaneously:

| Gate | Condition |
|------|-----------|
| Confidence | `detection.confidence > 0.60` |
| Stable tracking | `consecutive_frames >= 5` |
| Range | `5 m <= distance <= 500 m` |

### 4. Laser Power (Beer-Lambert + beam divergence)

```
w(d)   = theta_div x d               (beam radius at range d)
T_atm  = 10^(-alpha x d / 10)        (atmospheric transmission)
P_req  = I_target x pi x w(d)^2 / (2 x T_atm)
```

Output clamped to `[500 W, 10 000 W]`.

### 5. Lead-Angle Correction

```
p_lead    = p_now + v_drone x tau_servo     (tau_servo = 50 ms)
azimuth   = arctan2(p_lead.x, p_lead.z)
elevation = arctan2(-p_lead.y, p_lead.z)
```

---

## Running the Code

```bash
# Install dependencies
pip install numpy opencv-python pytest matplotlib

# Run the simulation — auto-saves report.json to root folder
python drone_laser_system.py

# Run with custom settings
python drone_laser_system.py --frames 1000
python drone_laser_system.py --frames 500 --max-range 300
python drone_laser_system.py --frames 500 --confidence 0.75
python drone_laser_system.py --frames 500 --save-report my_report.json #(UPDATED SO THAT REPORT.TXT IS ALWAYS GENERATED ON ADVICE OF PROF ASRARUL HAQUE)

# Run all 36 test cases
pytest test_drone_laser_system.py -v

# Generate static plots (saved to ./plots/)
python visualize.py

# Generate animated GIF (saved to ./animations/drone_tracking.gif, later updated to save in ./plots/drone_tracking.gif)
python animate.py
```

---

## Command Line Arguments

Settings can be changed directly from the terminal without editing the code:

| Argument | Default | Description |
|----------|---------|-------------|
| `--frames` | 500 | Number of simulated camera frames to process |
| `--max-range` | 500.0 | Maximum laser engagement range in metres |
| `--confidence` | 0.60 | Minimum YOLO detection confidence threshold |
| `--save-report` | report.json | File path to save the JSON performance report |

Example — simulate 1000 frames with a tighter confidence threshold:
```bash
python drone_laser_system.py --frames 1000 --confidence 0.80 --save-report results.json
```

---

## JSON Report

Every run automatically saves a `report.json` file to the root folder. No extra flags needed. The file contains the full performance metrics and a log of every laser fire event:

```json
{
  "metrics": {
    "total_frames": 500,
    "detection_accuracy_pct": 94.3,
    "fire_attempts": 28,
    "neutralisation_rate_pct": 92.86,
    "mean_engagement_latency_ms": 12.4,
    "mean_kalman_prediction_error_m": 0.031
  },
  "fire_events": [
    {
      "frame": 47,
      "power_w": 500.0,
      "az_deg": -0.021,
      "el_deg": -0.003,
      "dwell_ms": 72.5
    }
  ]
}
```

This is useful for comparing runs with different settings or feeding results into other tools.

---

## Test Suite

36 tests across 8 groups:

| Group | Tests | Coverage |
|-------|-------|----------|
| Distance Estimator | 4 | Formula correctness, 3D projection |
| Kalman Filter | 5 | Initialisation, predict, update, convergence |
| Laser Power Model | 4 | Scaling, clamping, efficiency |
| Engagement Decision | 6 | Gate logic and boundaries |
| Pointing Calculator | 4 | Azimuth, elevation, lead correction |
| Performance Metrics | 4 | Accuracy, latency, success rate |
| Integration | 5 | End-to-end pipeline |
| Edge Cases | 4 | Max range, fast targets, invalid input |

---

## Technologies Used

- **Computer Vision** — YOLOv8 object detection, bounding-box geometry
- **Control Systems** — Kalman filtering, lead-angle compensation
- **Physics Modelling** — Laser beam divergence, Beer-Lambert atmospheric attenuation
- **Software Engineering** — OOP design, dataclasses, enums, type hints, argparse
- **Testing** — 36 unit/integration tests with pytest; methodology: accuracy, latency, reliability
- **Python** — NumPy, OpenCV, Matplotlib, logging, JSON output

---

## Uploaded final report for submission 
File Name: PS-1-final_report.pdf

## File Structure

```
drone_laser_system.py        # Main system code with argparse + auto JSON report
test_drone_laser_system.py   # 36 test cases
visualize.py                 # Generates 4 static performance plots
animate.py                   # Generates animated GIF of drone tracking
report.json                  # Auto-generated after every run
plots/
    01_kalman_tracking.png
    02_laser_power_vs_distance.png
    03_engagement_timeline.png
    04_performance_dashboard.png
    drone_tracking.gif
README.md
```
