"""
Milestone 2 — Task 7
12-State Kalman Filter Analysis Plots
Joint of choice: Pelvis (index 0)

State layout per joint — 12 states, cols at base = j * 12:
  offset  0 = px   1 = vx   2 = ax   3 = jx
  offset  4 = py   5 = vy   6 = ay   7 = jy
  offset  8 = pz   9 = vz  10 = az  11 = jz

Raw CSV layout: joint j → cols [j*3, j*3+1, j*3+2]  (x, y, z)

Plots produced:
  1. Position     (x, y, z) — True vs Noisy vs LKF vs EKF
  2. Velocity     (x, y, z) — True (∇pos) vs LKF vs EKF
  3. Acceleration (x, y, z) — True (∇vel) vs LKF vs EKF  [az tracked — 12-state]
  4. Jerk         (x, y, z) — True (∇acc) vs LKF vs EKF  [jz tracked — 12-state]
  5. Noise reduction comparison — True vs Noisy vs LKF vs EKF
  6. LKF vs EKF detailed — residuals · velocity · full 12-state RMSE bar chart
  7. Zoomed 0–5 s — close-up noise smoothing evidence
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG  — edit only this block if paths or joint change
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
NOISY_CSV = os.path.join(BASE_DIR, "3D Full Body Humain Gait Walking Dataset (Noisy Values).csv")
TRUE_CSV  = os.path.join(BASE_DIR, "3D Full Body Humain Gait Walking Dataset (True Values).csv")
LKF_CSV   = os.path.join(BASE_DIR, "LKF filtered states.csv")
EKF_CSV   = os.path.join(BASE_DIR, "ekf filtered states.csv")
OUT_DIR   = os.path.join(BASE_DIR, "plots output")
DT        = 0.03333   # seconds per frame (30 fps)
JOINT_IDX = 0         # pelvis (joint of choice for analysis)
JOINT_NAME = "Pelvis"

os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  STYLE
# ─────────────────────────────────────────────────────────────────────────────
BG   = "#0d1117"
AX   = "#161b22"
GRID = "#21262d"
EDGE = "#30363d"
TXT  = "#c9d1d9"
MUT  = "#8b949e"

C_TRUE  = "#00FF00"   # green
C_NOISY = "#FF2D2D"   # red
C_LKF   = "#00D9FF"   # blue
C_EKF   = "#FFD400"   # yellow


plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   AX,
    "axes.edgecolor":   EDGE,
    "axes.labelcolor":  TXT,
    "axes.titlecolor":  "#ffffff",
    "xtick.color":      MUT,
    "ytick.color":      MUT,
    "text.color":       TXT,
    "grid.color":       GRID,
    "grid.linestyle":   "--",
    "grid.linewidth":   0.5,
    "legend.facecolor": BG,
    "legend.edgecolor": EDGE,
    "legend.fontsize":  9,
    "font.family":      "DejaVu Sans",
    "lines.linewidth":  1.5,
    "figure.dpi":       100,
})

# ─────────────────────────────────────────────────────────────────────────────
#  LOADERS
# ─────────────────────────────────────────────────────────────────────────────
def load_csv(path):
    with open(path) as f:
        rdr = csv.reader(f)
        next(rdr)   # skip header row
        rows = [[float(v) for v in row] for row in rdr if row]
    return np.array(rows)

print("Loading data …")
noisy = load_csv(NOISY_CSV)   # (T, 69)  — raw x,y,z × 23 joints
true_ = load_csv(TRUE_CSV)    # (T, 69)
lkf   = load_csv(LKF_CSV)     # (T, 276) — 12 states × 23 joints
ekf   = load_csv(EKF_CSV)     # (T, 276)
print(f"  Frames: {true_.shape[0]}   Raw cols: {noisy.shape[1]}   Filtered cols: {lkf.shape[1]}")

T    = true_.shape[0]
time = np.arange(T) * DT   # seconds axis

# ─────────────────────────────────────────────────────────────────────────────
#  EXTRACT STATES FOR CHOSEN JOINT
#
#  Raw CSV:      joint j  →  cols  j*3,  j*3+1,  j*3+2        (x, y, z)
#  Filtered CSV: joint j  →  cols  j*12 + offset  (0-11)
#    offset: 0=px 1=vx 2=ax 3=jx | 4=py 5=vy 6=ay 7=jy | 8=pz 9=vz 10=az 11=jz
# ─────────────────────────────────────────────────────────────────────────────
j    = JOINT_IDX
base = j * 12   # first column index for this joint in filtered CSVs

def col(arr, offset):
    """Extract one state column for the chosen joint."""
    return arr[:, base + offset]

# Raw position measurements
n_px, n_py, n_pz = noisy[:, j*3], noisy[:, j*3+1], noisy[:, j*3+2]
t_px, t_py, t_pz = true_[:, j*3], true_[:, j*3+1], true_[:, j*3+2]

# LKF estimated states — all 12 per axis
lkf_px, lkf_vx, lkf_ax, lkf_jx = col(lkf, 0),  col(lkf, 1),  col(lkf, 2),  col(lkf, 3)
lkf_py, lkf_vy, lkf_ay, lkf_jy = col(lkf, 4),  col(lkf, 5),  col(lkf, 6),  col(lkf, 7)
lkf_pz, lkf_vz, lkf_az, lkf_jz = col(lkf, 8),  col(lkf, 9),  col(lkf, 10), col(lkf, 11)

# EKF estimated states — all 12 per axis
ekf_px, ekf_vx, ekf_ax, ekf_jx = col(ekf, 0),  col(ekf, 1),  col(ekf, 2),  col(ekf, 3)
ekf_py, ekf_vy, ekf_ay, ekf_jy = col(ekf, 4),  col(ekf, 5),  col(ekf, 6),  col(ekf, 7)
ekf_pz, ekf_vz, ekf_az, ekf_jz = col(ekf, 8),  col(ekf, 9),  col(ekf, 10), col(ekf, 11)

# Numerical "true" references via central differences (used as ground truth for
# velocity, acceleration and jerk since only position is in the raw CSV)
t_vx = np.gradient(t_px, DT);  t_vy = np.gradient(t_py, DT);  t_vz = np.gradient(t_pz, DT)
t_ax = np.gradient(t_vx, DT);  t_ay = np.gradient(t_vy, DT);  t_az = np.gradient(t_vz, DT)
t_jx = np.gradient(t_ax, DT);  t_jy = np.gradient(t_ay, DT);  t_jz = np.gradient(t_az, DT)

# ─────────────────────────────────────────────────────────────────────────────
#  UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def rmse(est, ref):
    return np.sqrt(np.mean((est - ref) ** 2))

def pct_improvement(noisy_sig, filt_sig, ref):
    rn = rmse(noisy_sig, ref)
    return (rn - rmse(filt_sig, ref)) / rn * 100.0

def save(fig, filename):
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {filename}  →  {path}")

# ═════════════════════════════════════════════════════════════════════════════
# PLOT 1 — POSITION TIME-SERIES  (x, y, z)
#   Shows: True signal, noisy measurement, LKF estimate, EKF estimate
#   Includes RMSE and noise-reduction % for each filter per axis
# ═════════════════════════════════════════════════════════════════════════════
print("\nPlot 1 — Position …")
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
fig.suptitle(
    f"Plot 1 · Position Time-Series — {JOINT_NAME} Joint\n"
    "True Signal vs Noisy Measurement vs LKF Estimate vs EKF Estimate",
    fontsize=13, fontweight="bold", y=0.99,
)

data_rows = [
    ("X  (m)", t_px, n_px, lkf_px, ekf_px),
    ("Y  (m)", t_py, n_py, lkf_py, ekf_py),
    ("Z  (m)", t_pz, n_pz, lkf_pz, ekf_pz),
]
for ax, (ylabel, tr, no, lk, ek) in zip(axes, data_rows):
    rn = rmse(no, tr);  rl = rmse(lk, tr);  re = rmse(ek, tr)
    ax.plot(time, no, color=C_NOISY, alpha=0.35, lw=0.8,
            label=f"Noisy       RMSE = {rn:.4f} m")
    ax.plot(time, tr, color=C_TRUE,  alpha=1.00, lw=2.0,
            label="True        RMSE = 0")
    ax.plot(time, lk, color=C_LKF,  alpha=0.92, lw=1.5,
            label=f"LKF         RMSE = {rl:.4f} m  ({pct_improvement(no, lk, tr):.1f}% ↓)")
    ax.plot(time, ek, color=C_EKF,  alpha=0.92, lw=1.5,
            label=f"EKF         RMSE = {re:.4f} m  ({pct_improvement(no, ek, tr):.1f}% ↓)")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(True)

axes[-1].set_xlabel("Time  (s)", fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "plot1_position.png")

# ═════════════════════════════════════════════════════════════════════════════
# PLOT 2 — VELOCITY TIME-SERIES  (x, y, z)
#   True reference = numerical derivative of true position
#   Filter estimates come directly from state vector (vx, vy, vz)
# ═════════════════════════════════════════════════════════════════════════════
print("Plot 2 — Velocity …")
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
fig.suptitle(
    f"Plot 2 · Velocity Time-Series — {JOINT_NAME} Joint\n"
    "True Reference (∇ position) vs LKF Estimated vs EKF Estimated",
    fontsize=13, fontweight="bold", y=0.99,
)

data_rows = [
    ("Vx  (m/s)", t_vx, lkf_vx, ekf_vx),
    ("Vy  (m/s)", t_vy, lkf_vy, ekf_vy),
    ("Vz  (m/s)", t_vz, lkf_vz, ekf_vz),
]
for ax, (ylabel, tv, lv, ev) in zip(axes, data_rows):
    ax.plot(time, tv, color=C_TRUE, alpha=0.90, lw=2.0,
            label="True  (∇ position)")
    ax.plot(time, lv, color=C_LKF,  alpha=0.90, lw=1.5,
            label=f"LKF   RMSE = {rmse(lv, tv):.4f} m/s")
    ax.plot(time, ev, color=C_EKF,  alpha=0.90, lw=1.5,
            label=f"EKF   RMSE = {rmse(ev, tv):.4f} m/s")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(True)

axes[-1].set_xlabel("Time  (s)", fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "plot2_velocity.png")

# ═════════════════════════════════════════════════════════════════════════════
# PLOT 3 — ACCELERATION TIME-SERIES  (x, y, z)
#   12-state model tracks ax, ay, az as explicit states (unlike a 10-state
#   model that only tracks pz, vz for the Z-axis).
#   True reference = second numerical derivative of true position.
# ═════════════════════════════════════════════════════════════════════════════
print("Plot 3 — Acceleration (12-state: ax, ay, az all estimated) …")
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
fig.suptitle(
    f"Plot 3 · Acceleration Time-Series — {JOINT_NAME} Joint\n"
    "True Reference (∇ velocity) vs LKF Estimated vs EKF Estimated\n"
    "12-state model: ax, ay, az are all explicitly tracked — Z-axis is not zero here",
    fontsize=12, fontweight="bold", y=0.99,
)

data_rows = [
    ("Ax  (m/s²)", t_ax, lkf_ax, ekf_ax),
    ("Ay  (m/s²)", t_ay, lkf_ay, ekf_ay),
    ("Az  (m/s²)", t_az, lkf_az, ekf_az),
]
for ax, (ylabel, ta, la, ea) in zip(axes, data_rows):
    ax.plot(time, ta, color=C_TRUE, alpha=0.90, lw=2.0,
            label="True  (∇ velocity)")
    ax.plot(time, la, color=C_LKF,  alpha=0.90, lw=1.5,
            label=f"LKF   RMSE = {rmse(la, ta):.4f} m/s²")
    ax.plot(time, ea, color=C_EKF,  alpha=0.90, lw=1.5,
            label=f"EKF   RMSE = {rmse(ea, ta):.4f} m/s²")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(True)

axes[-1].set_xlabel("Time  (s)", fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "plot3_acceleration.png")

# ═════════════════════════════════════════════════════════════════════════════
# PLOT 4 — JERK TIME-SERIES  (x, y, z)
#   12-state model tracks jx, jy, jz as explicit states.
#   True reference = third numerical derivative of true position.
# ═════════════════════════════════════════════════════════════════════════════
print("Plot 4 — Jerk (12-state: jx, jy, jz all estimated) …")
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
fig.suptitle(
    f"Plot 4 · Jerk Time-Series — {JOINT_NAME} Joint\n"
    "True Reference (∇ acceleration) vs LKF Estimated vs EKF Estimated\n"
    "12-state model: jx, jy, jz are all explicitly tracked — Z-axis is not zero here",
    fontsize=12, fontweight="bold", y=0.99,
)

data_rows = [
    ("Jx  (m/s³)", t_jx, lkf_jx, ekf_jx),
    ("Jy  (m/s³)", t_jy, lkf_jy, ekf_jy),
    ("Jz  (m/s³)", t_jz, lkf_jz, ekf_jz),
]
for ax, (ylabel, tj, lj, ej) in zip(axes, data_rows):
    ax.plot(time, tj, color=C_TRUE, alpha=0.90, lw=2.0,
            label="True  (∇ acceleration)")
    ax.plot(time, lj, color=C_LKF,  alpha=0.90, lw=1.5,
            label=f"LKF   RMSE = {rmse(lj, tj):.4f} m/s³")
    ax.plot(time, ej, color=C_EKF,  alpha=0.90, lw=1.5,
            label=f"EKF   RMSE = {rmse(ej, tj):.4f} m/s³")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(True)

axes[-1].set_xlabel("Time  (s)", fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "plot4_jerk.png")

# ═════════════════════════════════════════════════════════════════════════════
# PLOT 5 — TRUE vs NOISY vs ESTIMATED POSITION  (noise reduction comparison)
#   Same data as Plot 1 but with a fill-between noise envelope to visually
#   highlight how much the filters shrink the error band.
# ═════════════════════════════════════════════════════════════════════════════
print("Plot 5 — Noise reduction comparison …")
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
fig.suptitle(
    f"Plot 5 · Position Estimation Quality — {JOINT_NAME} Joint\n"
    "Noise Reduction: Noisy Measurements  →  Filtered Estimates  →  True Signal",
    fontsize=12, fontweight="bold", y=0.99,
)

data_rows = [
    ("Position X  (m)", t_px, n_px, lkf_px, ekf_px),
    ("Position Y  (m)", t_py, n_py, lkf_py, ekf_py),
    ("Position Z  (m)", t_pz, n_pz, lkf_pz, ekf_pz),
]
for ax, (ylabel, tr, no, lk, ek) in zip(axes, data_rows):
    rn = rmse(no, tr);  rl = rmse(lk, tr);  re = rmse(ek, tr)
    # Shaded band between noisy and true highlights the noise to be removed
    ax.fill_between(time, no, tr, alpha=0.07, color=C_NOISY)
    ax.plot(time, no, color=C_NOISY, alpha=0.35, lw=0.8,
            label=f"Noisy measurement   RMSE = {rn:.4f} m")
    ax.plot(time, tr, color=C_TRUE,  alpha=1.00, lw=2.2,
            label="True signal         RMSE = 0")
    ax.plot(time, lk, color=C_LKF,  alpha=0.92, lw=1.5,
            label=f"LKF estimate        RMSE = {rl:.4f} m  ({(rn-rl)/rn*100:.1f}% improvement)")
    ax.plot(time, ek, color=C_EKF,  alpha=0.92, lw=1.5,
            label=f"EKF estimate        RMSE = {re:.4f} m  ({(rn-re)/rn*100:.1f}% improvement)")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(True)

axes[-1].set_xlabel("Time  (s)", fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "plot5_noise_reduction.png")

# ═════════════════════════════════════════════════════════════════════════════
# PLOT 6 — LKF vs EKF DETAILED COMPARISON
#   Row 0: Position residuals (estimate − true) for X, Y, Z
#   Row 1: Velocity tracking comparison for X, Y, Z
#   Row 2: RMSE bar chart across all 12 states (full-width)
# ═════════════════════════════════════════════════════════════════════════════
print("Plot 6 — LKF vs EKF detailed comparison …")
fig = plt.figure(figsize=(18, 16))
fig.patch.set_facecolor(BG)
fig.suptitle(
    f"Plot 6 · LKF vs EKF Detailed Comparison — {JOINT_NAME} Joint\n"
    "Position Residuals  ·  Velocity Tracking  ·  Full 12-State RMSE Summary",
    fontsize=13, fontweight="bold", color="white", y=1.00,
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.32)

# ── Row 0: position residuals  (error = estimate − true) ──────────────────
for col_idx, (lp, ep, tp, title) in enumerate([
    (lkf_px, ekf_px, t_px, "Position Residual  X  (m)"),
    (lkf_py, ekf_py, t_py, "Position Residual  Y  (m)"),
    (lkf_pz, ekf_pz, t_pz, "Position Residual  Z  (m)"),
]):
    ax = fig.add_subplot(gs[0, col_idx])
    le = lp - tp;  ee = ep - tp
    ax.plot(time, le, color=C_LKF, lw=1.1, alpha=0.85,
            label=f"LKF  σ = {np.std(le):.4f}")
    ax.plot(time, ee, color=C_EKF, lw=1.1, alpha=0.85,
            label=f"EKF  σ = {np.std(ee):.4f}")
    ax.axhline(0, color="white", lw=0.6, alpha=0.3)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True)

# ── Row 1: velocity tracking ───────────────────────────────────────────────
for col_idx, (tv, lv, ev, title) in enumerate([
    (t_vx, lkf_vx, ekf_vx, "Velocity  X  (m/s)"),
    (t_vy, lkf_vy, ekf_vy, "Velocity  Y  (m/s)"),
    (t_vz, lkf_vz, ekf_vz, "Velocity  Z  (m/s)"),
]):
    ax = fig.add_subplot(gs[1, col_idx])
    ax.plot(time, tv, color=C_TRUE, lw=1.8, alpha=0.85, label="True")
    ax.plot(time, lv, color=C_LKF,  lw=1.2, alpha=0.90,
            label=f"LKF  RMSE = {rmse(lv, tv):.4f}")
    ax.plot(time, ev, color=C_EKF,  lw=1.2, alpha=0.90,
            label=f"EKF  RMSE = {rmse(ev, tv):.4f}")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True)

# ── Row 2: RMSE bar chart — all 12 states (full row width) ────────────────
ax_bar = fig.add_subplot(gs[2, :])

state_labels = ["px", "py", "pz", "vx", "vy", "vz", "ax", "ay", "az", "jx", "jy", "jz"]
true_refs    = [t_px,  t_py,  t_pz,
                t_vx,  t_vy,  t_vz,
                t_ax,  t_ay,  t_az,
                t_jx,  t_jy,  t_jz]
lkf_vals     = [lkf_px, lkf_py, lkf_pz,
                lkf_vx, lkf_vy, lkf_vz,
                lkf_ax, lkf_ay, lkf_az,
                lkf_jx, lkf_jy, lkf_jz]
ekf_vals     = [ekf_px, ekf_py, ekf_pz,
                ekf_vx, ekf_vy, ekf_vz,
                ekf_ax, ekf_ay, ekf_az,
                ekf_jx, ekf_jy, ekf_jz]
units        = ["m",    "m",    "m",
                "m/s",  "m/s",  "m/s",
                "m/s²", "m/s²", "m/s²",
                "m/s³", "m/s³", "m/s³"]

lkf_rmses = [rmse(l, t) for l, t in zip(lkf_vals, true_refs)]
ekf_rmses = [rmse(e, t) for e, t in zip(ekf_vals, true_refs)]

xp = np.arange(len(state_labels));  w = 0.35
b1 = ax_bar.bar(xp - w/2, lkf_rmses, w, label="LKF", color=C_LKF, alpha=0.88)
b2 = ax_bar.bar(xp + w/2, ekf_rmses, w, label="EKF", color=C_EKF, alpha=0.88)

ax_bar.set_xticks(xp)
ax_bar.set_xticklabels(state_labels, fontsize=9)
ax_bar.set_ylabel("RMSE", fontsize=9)
ax_bar.set_title("RMSE Across All 12 States — LKF vs EKF", fontsize=10)
ax_bar.legend(fontsize=9)
ax_bar.grid(True, axis="y")

# Group separator lines between position / velocity / acceleration / jerk
for x_sep in [2.5, 5.5, 8.5]:
    ax_bar.axvline(x_sep, color=EDGE, lw=1.2, alpha=0.7)

# Group labels below the x-axis
for mid, grp in [(1.0, "Position"), (4.0, "Velocity"), (7.0, "Acceleration"), (10.0, "Jerk")]:
    ax_bar.text(mid, -max(lkf_rmses) * 0.12, grp,
                ha="center", va="top", fontsize=8, color=MUT, style="italic")

# Numeric value labels on top of each bar
for bars in [b1, b2]:
    for bar in bars:
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width() / 2,
                    h + max(lkf_rmses) * 0.01,
                    f"{h:.3f}", ha="center", va="bottom",
                    fontsize=6.5, color=TXT)

plt.tight_layout(rect=[0, 0, 1, 0.97])
save(fig, "plot6_lkf_vs_ekf_comparison.png")

# ═════════════════════════════════════════════════════════════════════════════
# PLOT 7 — ZOOMED 0 – 5 s  (close-up noise reduction evidence)
#   Restricts the time axis to the first 5 seconds so individual
#   noisy samples, filter responses, and the true signal are clearly visible.
# ═════════════════════════════════════════════════════════════════════════════
print("Plot 7 — Zoomed 0–5 s …")
zn = int(5.0 / DT)   # number of frames in the first 5 seconds
tz = time[:zn]

fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
fig.suptitle(
    f"Plot 7 · Zoomed View — First 5 Seconds — {JOINT_NAME} Joint\n"
    "Individual noisy samples visible; filters clearly track the true signal",
    fontsize=12, fontweight="bold", y=0.99,
)

data_rows = [
    ("Position X  (m)", t_px, n_px, lkf_px, ekf_px),
    ("Position Y  (m)", t_py, n_py, lkf_py, ekf_py),
    ("Position Z  (m)", t_pz, n_pz, lkf_pz, ekf_pz),
]
for ax, (ylabel, tr, no, lk, ek) in zip(axes, data_rows):
    ax.plot(tz, no[:zn], color=C_NOISY, alpha=0.50, lw=1.0,
            label="Noisy measurement")
    ax.plot(tz, tr[:zn], color=C_TRUE,  alpha=1.00, lw=2.3,
            label="True signal")
    ax.plot(tz, lk[:zn], color=C_LKF,  alpha=0.95, lw=1.6,
            label=f"LKF  RMSE = {rmse(lk[:zn], tr[:zn]):.4f} m")
    ax.plot(tz, ek[:zn], color=C_EKF,  alpha=0.95, lw=1.6,
            label=f"EKF  RMSE = {rmse(ek[:zn], tr[:zn]):.4f} m")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(True)

axes[-1].set_xlabel("Time  (s)", fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "plot7_zoomed_5s.png")

# ─────────────────────────────────────────────────────────────────────────────
#  CONSOLE RMSE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print(f"  RMSE SUMMARY — {JOINT_NAME} (joint {JOINT_IDX}) — All 12 States")
print("=" * 70)
print(f"  {'State':<5}  {'Unit':<6}  {'LKF RMSE':>13}  {'EKF RMSE':>13}  Winner")
print("-" * 70)
for lbl, tr, lk, ek, u in zip(state_labels, true_refs, lkf_vals, ekf_vals, units):
    rl = rmse(lk, tr);  re = rmse(ek, tr)
    print(f"  {lbl:<5}  {u:<6}  {rl:>13.5f}  {re:>13.5f}  {'LKF' if rl < re else 'EKF'}")
print("=" * 70)
print(f"\n  All 7 plots saved to:  {OUT_DIR}\n")
