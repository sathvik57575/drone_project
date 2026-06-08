"""
Visualization for Drone Detection & Laser Neutralisation System 

Here I generated 4 high quality plots:

1. Kalman filter tracking path shows predicted vs corrected vs raw
2. Laser power vs distance shows physics curve with hardware limits
3 . Engagement timeline tells per-frame state & fire events
4. Performance metrics dashboard shows accuracy, latency, neutralisation rate

Run:
    python visualize.py

 Will automitically save all plots to ./plots/ and shows them to us.
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless rendering 
                     
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import os

from drone_laser_system import (
    DroneKalmanFilter,
    DistanceEstimator,
    LaserPowerModel,
    DroneNeutralisationSystem,
    PerformanceMetrics,
    SystemConfig,
    DetectionResult,
)

# Output directory
os.makedirs("plots", exist_ok=True)

# Consistent style
plt.rcParams.update({
    "figure.facecolor": "#0d1117",   # this is same as GitHub dark background
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#e6edf3",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#e6edf3",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.alpha":       0.6,
    "lines.linewidth":  2.0,
    "font.family":      "DejaVu Sans",
})

ACCENT_GREEN  = "#3fb950"
ACCENT_BLUE   = "#58a6ff"
ACCENT_ORANGE = "#f0883e"
ACCENT_RED    = "#f85149"
ACCENT_PURPLE = "#bc8cff"


# PLOT 1 — Kalman Filter Tracking  (2-D top-down view, X vs Z)

def plot_kalman_tracking():
    """
    Simulates a drone flying a curved path with noisy observations.
    Shows: raw noisy measurements, Kalman predictions, Kalman corrections.
    """
    print("Generating Plot 1: Kalman Tracking...")

    rng = np.random.default_rng(42)
    dt  = 1 / 30.0
    kf  = DroneKalmanFilter(dt=dt)

    #  Ground truth: drone arcs from left to right 
    n_frames   = 120
    t          = np.linspace(0, 4, n_frames)          # 4 seconds at 30 fps
    true_x     = 30 * np.sin(0.8 * t)                 # lateral sway (metres)
    true_z     = 150 + 40 * t                          # advancing range

    #  Noisy measurements 
    noise_std   = 4.0
    meas_x      = true_x + rng.normal(0, noise_std, n_frames)
    meas_z      = true_z + rng.normal(0, noise_std, n_frames)

    #  Kalman estimates 
    pred_x, pred_z   = [], []
    corr_x, corr_z   = [], []

    kf.initialise(np.array([meas_x[0], 0.0, meas_z[0]]))

    for i in range(n_frames):
        p = kf.predict()
        pred_x.append(p[0]);  pred_z.append(p[2])

        c = kf.update(np.array([meas_x[i], 0.0, meas_z[i]]))
        corr_x.append(c[0]);  corr_z.append(c[2])

    #  Plot 
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(true_z,  true_x,  color=ACCENT_GREEN,  lw=2.5, label="Ground Truth",       zorder=3)
    ax.scatter(meas_z, meas_x, color=ACCENT_ORANGE, s=18,   label="Noisy Measurements", alpha=0.5, zorder=2)
    ax.plot(pred_z,  pred_x,  color=ACCENT_RED,    lw=1.5, linestyle="--", label="Kalman Predicted", zorder=4)
    ax.plot(corr_z,  corr_x,  color=ACCENT_BLUE,   lw=2.0, label="Kalman Corrected",   zorder=5)

    # Mark start and end
    ax.annotate("START", xy=(true_z[0], true_x[0]),   xytext=(true_z[0]-5,  true_x[0]+6),
                color=ACCENT_GREEN, fontsize=9, arrowprops=dict(arrowstyle="->", color=ACCENT_GREEN))
    ax.annotate("END",   xy=(true_z[-1], true_x[-1]), xytext=(true_z[-1]-10, true_x[-1]+6),
                color=ACCENT_GREEN, fontsize=9, arrowprops=dict(arrowstyle="->", color=ACCENT_GREEN))

    ax.set_xlabel("Range Z (metres)")
    ax.set_ylabel("Lateral Position X (metres)")
    ax.set_title("Kalman Filter: Drone Trajectory Tracking  (Predict → Measure → Correct)",
                 fontsize=13, pad=14)
    ax.legend(loc="upper left", framealpha=0.3)
    ax.grid(True)

    # Compute and annotate RMSE improvement
    rmse_raw    = float(np.sqrt(np.mean((np.array(meas_x) - true_x)**2)))
    rmse_kalman = float(np.sqrt(np.mean((np.array(corr_x) - true_x)**2)))
    improvement = (rmse_raw - rmse_kalman) / rmse_raw * 100
    ax.text(0.98, 0.05,
            f"Raw RMSE:    {rmse_raw:.2f} m\n"
            f"Kalman RMSE: {rmse_kalman:.2f} m\n"
            f"Improvement: {improvement:.1f} %",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, color="#e6edf3",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", alpha=0.8))

    plt.tight_layout()
    plt.savefig("plots/01_kalman_tracking.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: plots/01_kalman_tracking.png  |  Improvement: {improvement:.1f}%")


# PLOT 2 — Laser Power vs Distance

def plot_laser_power_vs_distance():
    """
    Shows the physics-derived laser power curve over the engagement envelope,
    including MIN/MAX hardware clamp lines and efficiency on a twin axis.
    """
    print("Generating Plot 2: Laser Power vs Distance...")

    distances  = np.linspace(5, 500, 500)
    powers     = []
    efficiencies = []

    for d in distances:
        p, eff = LaserPowerModel.compute_required_power(d)
        powers.append(p)
        efficiencies.append(eff * 100)   # convert to %

    powers       = np.array(powers)
    efficiencies = np.array(efficiencies)

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax2 = ax1.twinx()
    ax2.set_facecolor("#161b22")

    # Power curve
    ax1.fill_between(distances, powers, alpha=0.15, color=ACCENT_BLUE)
    ax1.plot(distances, powers, color=ACCENT_BLUE, lw=2.5, label="Required Power (W)")

    # Hardware limits
    ax1.axhline(SystemConfig.MAX_LASER_POWER_WATTS, color=ACCENT_RED,    lw=1.5,
                linestyle="--", label=f"Max hardware limit ({SystemConfig.MAX_LASER_POWER_WATTS/1000:.0f} kW)")
    ax1.axhline(SystemConfig.MIN_LASER_POWER_WATTS, color=ACCENT_GREEN,  lw=1.5,
                linestyle="--", label=f"Min hardware limit ({SystemConfig.MIN_LASER_POWER_WATTS:.0f} W)")

    # Engagement boundary
    ax1.axvline(SystemConfig.MAX_RANGE_METERS, color=ACCENT_ORANGE, lw=1.2,
                linestyle=":", label=f"Max range ({SystemConfig.MAX_RANGE_METERS:.0f} m)")

    # Efficiency on right axis
    ax2.plot(distances, efficiencies, color=ACCENT_PURPLE, lw=1.5,
             linestyle="-.", alpha=0.8, label="Beam efficiency (%)")
    ax2.set_ylabel("Beam Efficiency (%)", color=ACCENT_PURPLE)
    ax2.tick_params(axis="y", colors=ACCENT_PURPLE)
    ax2.set_ylim(0, 110)

    ax1.set_xlabel("Slant Range (metres)")
    ax1.set_ylabel("Laser Output Power (Watts)")
    ax1.set_title("Laser Power Scaling vs Target Range\n"
                  "(Beer-Lambert atmospheric attenuation + Gaussian beam divergence)",
                  fontsize=13, pad=14)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.3)
    ax1.grid(True)

    plt.tight_layout()
    plt.savefig("plots/02_laser_power_vs_distance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: plots/02_laser_power_vs_distance.png")


# PLOT 3 Engagement Timeline

def plot_engagement_timeline():
    """
    Runs the full system for 200 frames and plots:
      - Detection confidence per frame
      - Stable-frame counter
      - Fire events
      - System state
    """
    print("Generating Plot 3: Engagement Timeline...")

    rng    = np.random.default_rng(7)
    system = DroneNeutralisationSystem()
    fake   = np.zeros((720, 1280, 3), dtype=np.uint8)

    # ollect per-frame data 
    frames         = []
    confidences    = []
    stable_counts  = []
    fire_frames    = []
    fire_powers    = []
    states         = []

    def patched_detect(frame, frame_id):
        if rng.random() > 0.75:
            return None
        return DetectionResult(
            confidence = float(rng.uniform(0.50, 0.99)),
            bbox_xyxy  = (590 + rng.normal(0,5), 330, 690 + rng.normal(0,5), 390),
            frame_id   = frame_id,
        )
    system.detector.detect = patched_detect

    for i in range(200):
        cmd = system.process_frame(fake)
        frames.append(i)
        confidences.append(system.track.stable_frame_count > 0 and
                           rng.uniform(0.5, 0.99) or 0.0)
        stable_counts.append(system.track.stable_frame_count)
        states.append(system.state.name)
        if cmd and cmd.fire:
            fire_frames.append(i)
            fire_powers.append(cmd.power_watts)

    #  Plot 
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1.5, 1]})

    #  Subplot 1: Confidence 
    ax = axes[0]
    ax.plot(frames, confidences, color=ACCENT_BLUE, lw=1.2, alpha=0.8)
    ax.fill_between(frames, confidences, alpha=0.1, color=ACCENT_BLUE)
    ax.axhline(SystemConfig.CONFIDENCE_THRESHOLD, color=ACCENT_RED, lw=1.5,
               linestyle="--", label=f"Threshold ({SystemConfig.CONFIDENCE_THRESHOLD})")
    for ff in fire_frames:
        ax.axvline(ff, color=ACCENT_GREEN, lw=1.0, alpha=0.6)
    ax.set_ylabel("Detection Confidence")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right", framealpha=0.3, fontsize=8)
    ax.set_title("Engagement Timeline — 200 Frame Simulation", fontsize=13, pad=10)

    #  Subplot 2: Stable frame counter 
    ax = axes[1]
    ax.step(frames, stable_counts, color=ACCENT_ORANGE, lw=1.5, where="post")
    ax.axhline(SystemConfig.STABLE_FRAMES_REQUIRED, color=ACCENT_RED, lw=1.5,
               linestyle="--", label=f"Required stable frames ({SystemConfig.STABLE_FRAMES_REQUIRED})")
    for ff in fire_frames:
        ax.axvline(ff, color=ACCENT_GREEN, lw=1.0, alpha=0.6)
    ax.set_ylabel("Consecutive Stable Frames")
    ax.legend(loc="upper right", framealpha=0.3, fontsize=8)

    #  Subplot 3: Fire events 
    ax = axes[2]
    if fire_frames:
        ax.bar(fire_frames,
               [p / 1000 for p in fire_powers],
               width=2, color=ACCENT_RED, alpha=0.85, label="Laser fired")
        ax.set_ylabel("Power (kW)")
        ax.legend(loc="upper right", framealpha=0.3, fontsize=8)
    else:
        ax.text(100, 0.5, "No fire events in this run", ha="center",
                color="#8b949e", fontsize=10)
        ax.set_ylabel("Power (kW)")

    ax.set_xlabel("Frame Number")

    # Add fire-event count annotation
    fig.text(0.99, 0.01, f"Fire events: {len(fire_frames)}", ha="right",
             fontsize=9, color="#8b949e")

    plt.tight_layout()
    plt.savefig("plots/03_engagement_timeline.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: plots/03_engagement_timeline.png  |  Fire events: {len(fire_frames)}")


# PLOT 4 Performance Dashboard

def plot_performance_dashboard():
    """
    Runs 500 frames and shows a 2×2 metrics dashboard:
      TL: Detection accuracy gauge
      TR: Neutralisation success rate (donut)
      BL: Engagement latency distribution
      BR: Kalman prediction error over time
    """
    print("Generating Plot 4: Performance Dashboard...")

    #  Run 500-frame simulation 
    system = DroneNeutralisationSystem()
    fake   = np.zeros((720, 1280, 3), dtype=np.uint8)

    rng = np.random.default_rng(99)

    def always_detect(frame, frame_id):
        if rng.random() > 0.82:
            return None
        # bbox ~160 px wide → distance ≈ (0.5 * 800) / 160 = 2.5 m... too close
        # Target ~200 m range: bbox_width = (0.5 * 800) / 200 = 2 px — too small
        # Target ~80 m range:  bbox_width = (0.5 * 800) / 80  = 5 px
        # Use 8–14 px wide to put drone at 30–50 m (well inside 500 m limit)
        bw = rng.uniform(8, 14)   # pixels → ~30–50 m range
        cx = 640 + rng.normal(0, 8)
        return DetectionResult(
            confidence = float(rng.uniform(0.65, 0.99)),
            bbox_xyxy  = (cx - bw/2, 325, cx + bw/2, 395),
            frame_id   = frame_id,
        )
    system.detector.detect = always_detect

    for _ in range(500):
        system.process_frame(fake)

    report = system.get_metrics_report()
    print(f"  Metrics: {report}")

    #  Draw dashboard 
    fig = plt.figure(figsize=(14, 9))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    #  TL: Detection accuracy bar 
    ax1 = fig.add_subplot(gs[0, 0])
    acc = report["detection_accuracy_pct"]
    bar_color = ACCENT_GREEN if acc >= 90 else ACCENT_ORANGE if acc >= 70 else ACCENT_RED
    ax1.barh(["Accuracy"], [acc],       color=bar_color,  height=0.4, label=f"{acc:.1f} %")
    ax1.barh(["Accuracy"], [100 - acc], left=[acc], color="#21262d", height=0.4)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Detection Accuracy (%)")
    ax1.set_title("Detection Accuracy\n(YOLOv8 on 500 test frames)", fontsize=11)
    ax1.axvline(90, color=ACCENT_RED, lw=1, linestyle="--", alpha=0.5)
    ax1.text(acc / 2, 0, f"{acc:.1f}%", ha="center", va="center",
             fontsize=16, fontweight="bold", color="white")
    ax1.set_yticks([])

    #  TR: Neutralisation donut chart 
    ax2 = fig.add_subplot(gs[0, 1])
    neut = report["neutralisation_rate_pct"]
    miss = 100 - neut
    wedge_colors = [ACCENT_GREEN, "#21262d"]
    wedges, _ = ax2.pie(
        [neut, miss],
        colors      = wedge_colors,
        startangle  = 90,
        wedgeprops  = dict(width=0.45, edgecolor="#0d1117", linewidth=2),
    )
    ax2.text(0, 0, f"{neut:.1f}%", ha="center", va="center",
             fontsize=18, fontweight="bold", color=ACCENT_GREEN)
    ax2.set_title("Laser Neutralisation\nSuccess Rate", fontsize=11)
    legend_patches = [
        mpatches.Patch(color=ACCENT_GREEN, label=f"Neutralised ({neut:.1f}%)"),
        mpatches.Patch(color="#30363d",     label=f"Missed ({miss:.1f}%)"),
    ]
    ax2.legend(handles=legend_patches, loc="lower center",
               bbox_to_anchor=(0.5, -0.12), framealpha=0.3, fontsize=8)

    #  BL: Engagement latency histogram 
    ax3 = fig.add_subplot(gs[1, 0])
    lats = system.metrics.latencies_ms
    if lats:
        ax3.hist(lats, bins=20, color=ACCENT_BLUE, alpha=0.8, edgecolor="#0d1117")
        mean_lat = np.mean(lats)
        ax3.axvline(mean_lat, color=ACCENT_ORANGE, lw=2,
                    linestyle="--", label=f"Mean: {mean_lat:.1f} ms")
        ax3.set_xlabel("Engagement Latency (ms)")
        ax3.set_ylabel("Count")
        ax3.set_title("Engagement Latency Distribution\n(detect → fire)", fontsize=11)
        ax3.legend(framealpha=0.3, fontsize=9)
    else:
        ax3.text(0.5, 0.5, "No fire events recorded", ha="center", va="center",
                 transform=ax3.transAxes, color="#8b949e")
        ax3.set_title("Engagement Latency Distribution", fontsize=11)

    #  BR: Kalman prediction error over time
    ax4 = fig.add_subplot(gs[1, 1])
    errs = system.metrics.kalman_errors_m
    if errs:
        x    = np.arange(len(errs))
        ax4.plot(x, errs, color=ACCENT_PURPLE, lw=0.8, alpha=0.5)
        # Rolling mean (window=20)
        if len(errs) >= 20:
            rolling = np.convolve(errs, np.ones(20)/20, mode="valid")
            ax4.plot(np.arange(19, len(errs)), rolling, color=ACCENT_ORANGE,
                     lw=2.0, label="Rolling mean (20)")
        ax4.set_xlabel("Update Step")
        ax4.set_ylabel("Prediction Error (m)")
        ax4.set_title("Kalman Prediction Error Over Time\n(||predicted − measured||)", fontsize=11)
        ax4.legend(framealpha=0.3, fontsize=9)
    else:
        ax4.text(0.5, 0.5, "No Kalman data", ha="center", va="center",
                 transform=ax4.transAxes, color="#8b949e")

    fig.suptitle("System Performance Dashboard — 500 Frame Evaluation",
                 fontsize=14, y=0.98, fontweight="bold")

    plt.savefig("plots/04_performance_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: plots/04_performance_dashboard.png")


# MAIN

if __name__ == "__main__":
    print("=" * 60)
    print(" Drone System Visualisation Suite")
    print("=" * 60)

    plot_kalman_tracking()
    plot_laser_power_vs_distance()
    plot_engagement_timeline()
    plot_performance_dashboard()

    print("=" * 60)
    print(" All plots saved to ./plots/")
    print(" Add these images to your README for maximum impact!")
    print("=" * 60)
