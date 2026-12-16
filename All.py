import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# ============================================================
# 1. INPUT PARAMETERS
# ============================================================

# ==========================================
# BARGE PARAMETERS - BOKABARGE 7
# ==========================================

rho = 1025.0          # Seawater density (kg/m^3)
g = 9.8               # Gravity (m/s^2)

L = 84.0              # Barge length (m)
B = 23.50             # Barge breadth (m)
depth = 5.50          # Barge depth (m)
draft = 0.90          # Barge draft (m)

M = 1821000.0         # Actual barge mass (kg)

# Displaced volume
V = L * B * draft

# Waterplane area
Awp = L * B

# Projected frontal area (assuming waves travel along barge length)
Aproj = B * draft

# Added masses (temporary assumptions - replace if available)
Ma_x = 0.2 * rho * V
Ma_z = 0.2 * rho * V

# Hydrodynamic coefficients
Cm = 1.75
Cd = 1.0

# ENVIRONMENTAL AND WAVE PARAMETERS
# ==========================================

H =3.0             # Wave height (m)
T = 5.0               # Wave period (s)
h = 26.5             # Water depth (m)

omega = 2 * np.pi / T

# Wave amplitude
a = H / 2

# Simulation duration
t_end = 60.0          # 10 wave periods
dt = 0.05

# ==========================================
# MOORING LINE PARAMETERS
# ==========================================

E = 113e9             # Young's modulus (Pa)
A_cable = 0.002064    # Cable cross-sectional area (m^2)
L0 = 43.2             # Unstretched cable length (m)

theta = np.radians(45)  # Mooring angle

# Stiffness of ONE mooring line
kc = E * A_cable / L0

print("Individual Cable Stiffness =", kc, "N/m")

# Simulation settings
simulation_time = 3600
dt = 0.05

time = np.arange(0, simulation_time + dt, dt)


# ============================================================
# 2. CALCULATE WAVE NUMBER
# ============================================================

def dispersion_equation(k):

    return g * k * np.tanh(k * h) - omega**2


k = brentq(dispersion_equation, 1e-8, 10.0)

wavelength = 2 * np.pi / k

print("Wavelength:", wavelength, "m")
print("Wave number:", k, "1/m")
print("Angular frequency:", omega, "rad/s")


# ============================================================
# 3. WAVE KINEMATICS
# ============================================================

def airy_wave(t, x, z):

    z_water = np.clip(-draft / 2 + z, -h, 0.0)

    phase = omega * t - k * x

    # Water particle velocity
    u = (
        a * omega
        * np.cosh(k * (z_water + h))
        / np.sinh(k * h)
        * np.cos(phase)
    )

    # Water particle acceleration
    aw = (
        -a * g * k
        * np.cosh(k * (z_water + h))
        / np.cosh(k * h)
        * np.sin(phase)
    )

    # Airy wave elevation
    eta = a * np.cos(phase)

    return u, aw, eta


def stokes_wave(t, x, z):

    z_water = np.clip(-draft / 2 + z, -h, 0.0)

    phase = omega * t - k * x

    # First-order velocity component
    u1 = (
        a * omega
        * np.cosh(k * (z_water + h))
        / np.sinh(k * h)
        * np.cos(phase)
    )

    # Second-order velocity component
    u2 = (
        0.75 * omega * k * a**2
        * np.cosh(2 * k * (z_water + h))
        / np.sinh(k * h)**4
        * np.cos(2 * phase)
    )

    u = u1 + u2

    # First-order water particle acceleration
    aw1 = (
        -a * g * k
        * np.cosh(k * (z_water + h))
        / np.cosh(k * h)
        * np.sin(phase)
    )

    # Second-order water particle acceleration
    aw2 = (
        -1.5 * omega**2 * k * a**2
        * np.cosh(2 * k * (z_water + h))
        / np.sinh(k * h)**4
        * np.sin(2 * phase)
    )

    aw = aw1 + aw2

    # Second-order Stokes surface elevation
    eta = (
        a * np.cos(phase)
        + (k * a**2 / 4)
        * np.cosh(k * h) / np.sinh(k * h)**3
        * (2 + np.cosh(2 * k * h))
        * np.cos(2 * phase)
    )

    return u, aw, eta


# ============================================================
# 4. MOORING RESTORING FORCES
# ============================================================

def mooring_forces(x, z):

    # Two identical, symmetrically arranged mooring lines

    Fx = 2 * kc * np.cos(theta)**2 * x

    Fz = 2 * kc * np.sin(theta)**2 * z

    return Fx, Fz


# ============================================================
# 5. GOVERNING EQUATIONS OF MOTION
# ============================================================

def barge_equations(t, y, wave_type, moored):

    # State variables
    x, xdot, z, zdot = y

    # Select wave theory
    if wave_type == "Airy":

        u, aw, eta = airy_wave(t, x, z)

    elif wave_type == "Stokes":

        u, aw, eta = stokes_wave(t, x, z)

    else:
        raise ValueError("Invalid wave type")

    # Relative water-barge velocity
    U = u - xdot

    # ------------------------------------------
    # SURGE FORCES
    # ------------------------------------------

    # Inertia force
    F_inertia = Cm * rho * V * aw

    # Hydrodynamic drag
    F_drag = 0.5 * Cd * rho * Aproj * abs(U) * U

    # Mooring restoring force
    if moored:

        F_anchor_x, F_anchor_z = mooring_forces(x, z)

    else:

        F_anchor_x = 0.0
        F_anchor_z = 0.0

    # Surge acceleration
    xddot = (
        F_inertia
        + F_drag
        - F_anchor_x
    ) / (M + Ma_x)

    # ------------------------------------------
    # HEAVE FORCES
    # ------------------------------------------

    # Simplified wave excitation force
    F_wave = rho * g * Awp * eta

    # Hydrostatic restoring force
    F_hydrostatic = rho * g * Awp * z

    # Heave acceleration
    zddot = (
        F_wave
        - F_hydrostatic
        - F_anchor_z
    ) / (M + Ma_z)

    return [xdot, xddot, zdot, zddot]


# ============================================================
# 6. RUN THE FOUR SIMULATIONS
# ============================================================

def run_simulation(wave_type, moored):

    # Initial displacement and velocity
    initial_conditions = [0.0, 0.0, 0.0, 0.0]

    solution = solve_ivp(

        barge_equations,

        [0, simulation_time],

        initial_conditions,

        args=(wave_type, moored),

        t_eval=time,

        method="RK45",

        rtol=1e-7,

        atol=1e-9,

        max_step=dt
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    # Return results as a dictionary
    return {
        "time": solution.t,
        "surge": solution.y[0],
        "surge_velocity": solution.y[1],
        "heave": solution.y[2],
        "heave_velocity": solution.y[3]
    }


# Run all four cases

results = {}

results["Free - Airy"] = run_simulation("Airy", False)

results["Free - Stokes"] = run_simulation("Stokes", False)

results["Moored - Airy"] = run_simulation("Airy", True)

results["Moored - Stokes"] = run_simulation("Stokes", True)


# ============================================================
# 7. PLOT RESULTS
# ============================================================

# Line styles
styles = {
    "Free - Airy": "-",
    "Free - Stokes": "--",
    "Moored - Airy": "-.",
    "Moored - Stokes": ":"
}


# ==========================================
# PLOT 1: SURGE DISPLACEMENT
# ==========================================

plt.figure(figsize=(10, 6))
colors = {
    "Free - Airy": "#0072B2",
    "Free - Stokes": "#56B4E9",
    "Moored - Airy": "#D55E00",
    "Moored - Stokes": "#E69F00"
}

for name, result in results.items():

    plt.plot(
    result["time"],
    result["surge"],
    label=name,
    color=colors[name],
    linestyle=styles[name],
    linewidth=2
)
    

plt.xlabel("Time (s)", fontsize=12)
plt.ylabel("Surge Displacement (m)", fontsize=12)

plt.title(
    "Barge Surge Displacement vs Time",
    fontsize=14
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("Surge_Displacement.png", dpi=300)

plt.show()


# ==========================================
# PLOT 2: HEAVE DISPLACEMENT
# ==========================================

plt.figure(figsize=(10, 6))

for name, result in results.items():

    plt.plot(
        result["time"],
        result["heave"],
        label=name,
        color=colors[name],
        linestyle=styles[name],
        linewidth=2
    )

plt.xlabel("Time (s)", fontsize=12)
plt.ylabel("Heave Displacement (m)", fontsize=12)

plt.title(
    "Barge Heave Displacement vs Time",
    fontsize=14
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("Heave_Displacement.png", dpi=300)

plt.show()



# ============================================================
# 7. PLOT RESULTS
# ============================================================

styles = {
    "Free - Airy": "-",
    "Free - Stokes": "--",
    "Moored - Airy": "-.",
    "Moored - Stokes": ":"
}

colors = {
    "Free - Airy": "#0072B2",
    "Free - Stokes": "#56B4E9",
    "Moored - Airy": "#D55E00",
    "Moored - Stokes": "#E69F00"
}


def plot_five_panel(key, ylabel, title, filename):
    """
    Creates one figure with 5 graphs:
    4 individual graphs (one per case) + 1 combined comparison graph.
    """

    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(3, 2)

    case_names = list(results.keys())

    # Four individual graphs (2 x 2 grid on top)
    axes_individual = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]

    # Combined comparison graph spanning the full bottom row
    ax_all = fig.add_subplot(gs[2, :])

    # Shared y-limits so the 4 individual graphs are directly comparable
    all_values = np.concatenate([results[n][key] for n in case_names])
    pad = 0.05 * (all_values.max() - all_values.min() + 1e-12)
    ymin, ymax = all_values.min() - pad, all_values.max() + pad

    for ax, name in zip(axes_individual, case_names):

        ax.plot(
            results[name]["time"],
            results[name][key],
            color=colors[name],
            linestyle=styles[name],
            linewidth=2
        )

        ax.set_title(name, fontsize=12)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(ymin, ymax)
        ax.grid(True)

    # Combined comparison
    for name in case_names:

        ax_all.plot(
            results[name]["time"],
            results[name][key],
            label=name,
            color=colors[name],
            linestyle=styles[name],
            linewidth=2
        )

    ax_all.set_title("Comparison of All Cases", fontsize=12)
    ax_all.set_xlabel("Time (s)")
    ax_all.set_ylabel(ylabel)
    ax_all.grid(True)
    ax_all.legend(loc="upper right", ncol=2)

    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig.savefig(filename, dpi=300)
    plt.show()


# FIGURE 1: SURGE (5 graphs)
plot_five_panel(
    key="surge",
    ylabel="Surge Displacement (m)",
    title="Barge Surge Displacement vs Time",
    filename="Surge_Displacement.png"
)

# FIGURE 2: HEAVE (5 graphs)
plot_five_panel(
    key="heave",
    ylabel="Heave Displacement (m)",
    title="Barge Heave Displacement vs Time",
    filename="Heave_Displacement.png"
)



# ============================================================
# 8. NUMERICAL COMPARISON
# ============================================================

import csv

# Steady-state window: last 5 wave periods (avoids start-up transient)
n_periods_ss = 5
t_ss_start = simulation_time - n_periods_ss * T


def compute_metrics(result, key, vel_key):

    t = result["time"]
    q = result[key]
    v = result[vel_key]

    mask = t >= t_ss_start
    q_ss = q[mask]

    return {
        "Max (m)":            np.max(q),
        "Min (m)":            np.min(q),
        "Peak-to-peak (m)":   np.max(q) - np.min(q),
        "Max |disp| (m)":     np.max(np.abs(q)),
        "RMS (m)":            np.sqrt(np.mean(q**2)),
        "Max |vel| (m/s)":    np.max(np.abs(v)),
        "SS amplitude (m)":   0.5 * (np.max(q_ss) - np.min(q_ss)),
        "SS mean/drift (m)":  np.mean(q_ss),
        "Final value (m)":    q[-1],
    }


dof_info = {
    "SURGE": ("surge", "surge_velocity"),
    "HEAVE": ("heave", "heave_velocity"),
}

metrics = {}   # metrics[dof][case] = dict

for dof, (key, vel_key) in dof_info.items():
    metrics[dof] = {}
    for name, res in results.items():
        metrics[dof][name] = compute_metrics(res, key, vel_key)


# ---------- Table 1: all metrics for every case ----------
for dof in dof_info:

    print("\n" + "=" * 100)
    print(f"{dof} RESULTS  (steady state = last {n_periods_ss} periods, t >= {t_ss_start:.1f} s)")
    print("=" * 100)

    cases = list(results.keys())
    print(f"{'Metric':<22}" + "".join(f"{c:>20}" for c in cases))
    print("-" * 100)

    for m in metrics[dof][cases[0]].keys():
        row = f"{m:<22}"
        for c in cases:
            row += f"{metrics[dof][c][m]:>20.4f}"
        print(row)


# ---------- Table 2: Moored vs Free (effect of the mooring) ----------
print("\n" + "=" * 100)
print("EFFECT OF MOORING  (Moored vs Free), based on steady-state amplitude")
print("=" * 100)
print(f"{'DOF':<8}{'Wave':<10}{'Free (m)':>14}{'Moored (m)':>14}"
      f"{'Change (m)':>14}{'Change (%)':>14}")
print("-" * 100)

for dof in dof_info:
    for wave in ["Airy", "Stokes"]:
        free = metrics[dof][f"Free - {wave}"]["SS amplitude (m)"]
        moor = metrics[dof][f"Moored - {wave}"]["SS amplitude (m)"]
        diff = moor - free
        pct = 100 * diff / free if abs(free) > 1e-12 else float("nan")
        print(f"{dof:<8}{wave:<10}{free:>14.4f}{moor:>14.4f}{diff:>14.4f}{pct:>14.2f}")


# ---------- Table 3: Stokes vs Airy (effect of wave theory) ----------
print("\n" + "=" * 100)
print("EFFECT OF WAVE THEORY  (Stokes vs Airy), based on steady-state amplitude")
print("=" * 100)
print(f"{'DOF':<8}{'Condition':<10}{'Airy (m)':>14}{'Stokes (m)':>14}"
      f"{'Change (m)':>14}{'Change (%)':>14}")
print("-" * 100)

for dof in dof_info:
    for cond in ["Free", "Moored"]:
        airy = metrics[dof][f"{cond} - Airy"]["SS amplitude (m)"]
        stok = metrics[dof][f"{cond} - Stokes"]["SS amplitude (m)"]
        diff = stok - airy
        pct = 100 * diff / airy if abs(airy) > 1e-12 else float("nan")
        print(f"{dof:<8}{cond:<10}{airy:>14.4f}{stok:>14.4f}{diff:>14.4f}{pct:>14.2f}")


# ---------- Table 4: Mooring forces ----------
print("\n" + "=" * 100)
print("PEAK MOORING FORCES (Moored cases)")
print("=" * 100)
print(f"{'Case':<20}{'Max Fx (kN)':>18}{'Max Fz (kN)':>18}")
print("-" * 100)

for name in ["Moored - Airy", "Moored - Stokes"]:
    x = results[name]["surge"]
    z = results[name]["heave"]
    Fx, Fz = mooring_forces(x, z)
    print(f"{name:<20}{np.max(np.abs(Fx))/1e3:>18.2f}{np.max(np.abs(Fz))/1e3:>18.2f}")


# ---------- Save everything to CSV ----------
with open("Numerical_Comparison.csv", "w", newline="") as f:
    writer = csv.writer(f)
    cases = list(results.keys())
    for dof in dof_info:
        writer.writerow([dof])
        writer.writerow(["Metric"] + cases)
        for m in metrics[dof][cases[0]].keys():
            writer.writerow([m] + [f"{metrics[dof][c][m]:.6f}" for c in cases])
        writer.writerow([])

print("\nSaved: Numerical_Comparison.csv")