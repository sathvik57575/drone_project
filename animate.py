"""
Animated Drone Tracking and Laser Engagement (GIF Generator)

This script generates an animated GIF that visualizes the drone tracking
and laser engagement process.

It shows the drone's ground-truth flight path, noisy detections from the
sensor, the Kalman-filtered tracking result, and the moment when the laser
is fired. Basic status information such as frame number, estimated distance,
laser power, and current system state is also displayed in the animation,  BUT I ADDED THIS stuff later

Run: python animate.py

Output: plots/drone_tracking.gif

Dependencies: numpy, matplotlib, pillow
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter

from drone_laser_system import (
    DroneKalmanFilter,
    LaserPowerModel,
    SystemConfig,
)

os.makedirs("plots", exist_ok=True)

# Simulation settings
N_FRAMES      = 120
FPS           = 12
DT            = 1 / 30.0
NOISE_STD     = 3.5
DETECT_PROB   = 0.82
STABLE_NEEDED = 5

rng = np.random.default_rng(seed=7)

# Ground truth: drone flies a smooth arc and approaches
t      = np.linspace(0, 4, N_FRAMES)
true_x = 30 * np.sin(0.9 * t)
true_z = 120 - 0.3 * t * t
true_z = np.clip(true_z, 10, 500)

# Pre-run simulation to know fire frames before drawing
kf           = DroneKalmanFilter(dt=DT)
stable_count = 0
in_cooldown  = 0

raw_x,  raw_z   = [], []
corr_x, corr_z  = [], []
fire_frames     = set()
power_per_frame = []
state_per_frame = []

for i in range(N_FRAMES):

    if in_cooldown > 0:
        in_cooldown -= 1
        raw_x.append(None); raw_z.append(None)
        corr_x.append(corr_x[-1] if corr_x else true_x[i])
        corr_z.append(corr_z[-1] if corr_z else true_z[i])
        power_per_frame.append(0)
        state_per_frame.append("COOLDOWN")
        continue

    detected = rng.random() < DETECT_PROB

    if detected:
        mx = true_x[i] + rng.normal(0, NOISE_STD)
        mz = true_z[i] + rng.normal(0, NOISE_STD)
        raw_x.append(mx); raw_z.append(mz)
        stable_count += 1
        meas = np.array([mx, 0.0, mz])
        if kf.x is None:
            kf.initialise(meas)
            cx, cz = mx, mz
        else:
            kf.predict()
            corr = kf.update(meas)
            cx, cz = corr[0], corr[2]
        corr_x.append(cx); corr_z.append(cz)
    else:
        raw_x.append(None); raw_z.append(None)
        stable_count = max(0, stable_count - 1)
        corr_x.append(corr_x[-1] if corr_x else true_x[i])
        corr_z.append(corr_z[-1] if corr_z else true_z[i])

    dist = true_z[i]
    conf = rng.uniform(0.65, 0.99) if detected else 0.0
    in_range = SystemConfig.MIN_RANGE_METERS <= dist <= SystemConfig.MAX_RANGE_METERS

    if (detected
            and conf >= SystemConfig.CONFIDENCE_THRESHOLD
            and stable_count >= STABLE_NEEDED
            and in_range):
        fire_frames.add(i)
        power, _ = LaserPowerModel.compute_required_power(dist)
        power_per_frame.append(power)
        state_per_frame.append("FIRING")
        stable_count = 0
        in_cooldown  = 8
    else:
        power_per_frame.append(0)
        if stable_count >= STABLE_NEEDED:
            state_per_frame.append("TRACKING")
        elif stable_count > 0:
            state_per_frame.append(f"LOCKING ({stable_count}/{STABLE_NEEDED})")
        else:
            state_per_frame.append("SCANNING")

# Build figure
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#161b22")
for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")

ax.set_xlim(-60, 60)
ax.set_ylim(0, 140)
ax.set_xlabel("Lateral Position X (metres)", color="#8b949e", fontsize=10)
ax.set_ylabel("Range Z (metres)",            color="#8b949e", fontsize=10)
ax.tick_params(colors="#8b949e")
ax.grid(color="#21262d", linestyle="--", alpha=0.5)
ax.set_title(
    "Drone Tracking & Laser Engagement\n"
    "Green=Truth  |  Orange=Raw Detection  |  Blue=Kalman Filter  |  Red=Laser",
    color="#e6edf3", fontsize=11, pad=10,
)

# Ground truth path (faint, shown from start)
ax.plot(true_x, true_z, color="#3fb950", lw=1.2, alpha=0.25,
        linestyle="--", label="Ground Truth Path")

# Laser emitter at origin
ax.scatter([0], [0], marker="^", s=140, color="#f85149", zorder=10)
ax.text(0, -8, "LASER EMITTER", color="#f85149", ha="center", fontsize=7)

# Dynamic artists
scat_raw,    = ax.plot([], [], "o",  color="#f0883e", ms=4, alpha=0.55, label="Raw Detections")
line_kalman, = ax.plot([], [], "-",  color="#58a6ff", lw=2.0,           label="Kalman Track")
drone_dot,   = ax.plot([], [], "s",  color="#3fb950", ms=11, zorder=8,  label="Drone (truth)")
laser_line,  = ax.plot([], [], "-",  color="#f85149", lw=3,  alpha=0.0, zorder=7)

flash = patches.Circle((0, 0), radius=5, color="#f85149", alpha=0.0, zorder=9)
ax.add_patch(flash)

hud = ax.text(
    0.02, 0.97, "", transform=ax.transAxes,
    fontsize=9, color="#e6edf3", va="top", fontfamily="monospace",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", alpha=0.85),
)

ax.legend(loc="upper right", fontsize=8, framealpha=0.3,
          labelcolor="#e6edf3", facecolor="#21262d")

# State colour bar on the right edge
STATE_COLOURS = {
    "SCANNING": "#8b949e",
    "FIRING":   "#f85149",
    "COOLDOWN": "#f0883e",
}

def state_colour(s):
    for k, c in STATE_COLOURS.items():
        if k in s:
            return c
    return "#58a6ff"   # TRACKING / LOCKING

state_bar = ax.text(
    0.98, 0.97, "", transform=ax.transAxes,
    fontsize=10, fontweight="bold", color="#e6edf3",
    va="top", ha="right",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", alpha=0.85),
)

# Update function
def update(i):
    # Raw trail
    rx = [v for v in raw_x[:i+1] if v is not None]
    rz = [v for v in raw_z[:i+1] if v is not None]
    scat_raw.set_data(rx, rz)

    # Kalman trail
    line_kalman.set_data(corr_x[:i+1], corr_z[:i+1])

    # Drone position
    drone_dot.set_data([true_x[i]], [true_z[i]])

    # Laser fire effect
    if i in fire_frames:
        laser_line.set_data([0, true_x[i]], [0, true_z[i]])
        laser_line.set_alpha(0.9)
        flash.center = (true_x[i], true_z[i])
        flash.set_alpha(0.75)
    elif (i - 1) in fire_frames:
        laser_line.set_alpha(0.3)
        flash.set_alpha(0.3)
    else:
        laser_line.set_alpha(0.0)
        flash.set_alpha(0.0)

    # HUD
    state = state_per_frame[i] if i < len(state_per_frame) else "—"
    dist  = true_z[i]
    power = power_per_frame[i] if i < len(power_per_frame) else 0
    fired = ">>> LASER FIRED <<<" if i in fire_frames else ""

    hud.set_text(
        f"Frame : {i+1:03d} / {N_FRAMES}\n"
        f"Range : {dist:.1f} m\n"
        f"Power : {power:.0f} W\n"
        f"{fired}"
    )

    state_bar.set_text(state)
    state_bar.set_color(state_colour(state))

    return scat_raw, line_kalman, drone_dot, laser_line, flash, hud, state_bar


# Render & save
print("Rendering animation — takes about 20-30 seconds...")
anim = FuncAnimation(fig, update, frames=N_FRAMES, interval=1000 / FPS, blit=True)
writer = PillowWriter(fps=FPS)
gif_path = "plots/drone_tracking.gif"
anim.save(gif_path, writer=writer, dpi=120)
plt.close()

print(f"Saved → {gif_path}")
print("Add to README:  ![Drone Tracking](plots/drone_tracking.gif)")