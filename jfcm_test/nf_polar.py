from pathlib import Path

import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np
import neuralfoil as nf
from matplotlib.ticker import FuncFormatter, LogLocator

# Define the airfoil, flow conditions, angle-of-attack range, and plot settings.
plt.close("all")
airfoil_name = "naca4412"
reynolds_number = 5e6
AoA_min = -20
AoA_max = 25
AoA_resolution = 0.5
angles_of_attack = np.arange(AoA_min, AoA_max + AoA_resolution, AoA_resolution)
analysis_confidence_min_plot = 0.8

# Run NeuralFoil across the angle-of-attack range.
results = nf.get_aero_from_airfoil(
    airfoil=asb.Airfoil(airfoil_name),
    alpha=angles_of_attack,
    Re=reynolds_number,
)

# Print lift, drag, and analysis confidence for each angle of attack.
analysis_confidence = np.asarray(results["analysis_confidence"]).ravel()
print("alpha [deg]        CL           CD     confidence")
for alpha, cl, cd, confidence in zip(
    angles_of_attack, results["CL"], results["CD"], analysis_confidence
):
    print(
        f"{alpha:>5.1f}          {cl:>10.6f}   {cd:>10.6f}   "
        f"{confidence:>10.6f}"
    )

# Prepare the coefficient arrays used by the plots.
lift_coefficient = np.asarray(results["CL"]).ravel()
drag_coefficient = np.asarray(results["CD"]).ravel()

# Create the polar and lift-curve plots, colored by analysis confidence.
fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
fig.suptitle(f"{airfoil_name.upper()} | Re = {reynolds_number:.2e}")
axes[0].plot(drag_coefficient, lift_coefficient, color="0.75", linewidth=0.8)
confidence_points = axes[0].scatter(
    drag_coefficient,
    lift_coefficient,
    c=analysis_confidence,
    cmap="viridis_r",
    vmin=analysis_confidence_min_plot,
    vmax=1,
    s=24,
    zorder=2,
)
axes[0].set_title("Drag polar (CL vs CD)")
axes[0].set_xlabel("CD")
axes[0].set_ylabel("CL")
axes[0].axhline(0, color="black", linewidth=1.5)
axes[0].grid(True, alpha=0.3)

axes[1].plot(angles_of_attack, lift_coefficient, color="0.75", linewidth=0.8)
axes[1].scatter(
    angles_of_attack,
    lift_coefficient,
    c=analysis_confidence,
    cmap="viridis_r",
    vmin=analysis_confidence_min_plot,
    vmax=1,
    s=24,
    zorder=2,
)
axes[1].set_title("CL vs angle of attack")
axes[1].set_xlabel("Angle of attack [deg]")
axes[1].set_ylabel("CL")
axes[1].axhline(0, color="black", linewidth=1.5)
axes[1].axvline(0, color="black", linewidth=1.5)
axes[1].grid(True, alpha=0.3)

# Add one shared confidence color bar and save and display the figure.
fig.colorbar(
    confidence_points,
    ax=axes,
    orientation="vertical",
    label="Analysis confidence",
)

output_dir = Path(__file__).parent / "outputs"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / f"{airfoil_name}_polar.png"
fig.savefig(output_path, dpi=200)
print(f"\nSaved plot to: {output_path}")

# Create a third figure with CD on a logarithmic x-axis.
log_scale_fig, log_scale_axes = plt.subplots(
    1, 2, figsize=(13, 5), constrained_layout=True
)
log_scale_fig.suptitle(f"{airfoil_name.upper()} | Re = {reynolds_number:.2e}")

log_scale_axes[0].plot(drag_coefficient, lift_coefficient, color="0.75", linewidth=0.8)
log_scale_confidence_points = log_scale_axes[0].scatter(
    drag_coefficient,
    lift_coefficient,
    c=analysis_confidence,
    cmap="viridis_r",
    vmin=analysis_confidence_min_plot,
    vmax=1,
    s=24,
    zorder=2,
)
log_scale_axes[0].set_xscale("log")
log_scale_axes[0].xaxis.set_major_locator(
    LogLocator(base=10, subs=(1.0, 2.0, 5.0))
)
log_scale_axes[0].xaxis.set_major_formatter(
    FuncFormatter(lambda value, _: f"{value:g}")
)
log_scale_axes[0].set_title("Drag polar (CD on log scale)")
log_scale_axes[0].set_xlabel("CD (log scale)")
log_scale_axes[0].set_ylabel("CL")
log_scale_axes[0].axhline(0, color="black", linewidth=1.5)
log_scale_axes[0].grid(True, alpha=0.3)

log_scale_axes[1].plot(angles_of_attack, lift_coefficient, color="0.75", linewidth=0.8)
log_scale_axes[1].scatter(
    angles_of_attack,
    lift_coefficient,
    c=analysis_confidence,
    cmap="viridis_r",
    vmin=analysis_confidence_min_plot,
    vmax=1,
    s=24,
    zorder=2,
)
log_scale_axes[1].set_title("CL vs angle of attack")
log_scale_axes[1].set_xlabel("Angle of attack [deg]")
log_scale_axes[1].set_ylabel("CL")
log_scale_axes[1].axhline(0, color="black", linewidth=1.5)
log_scale_axes[1].axvline(0, color="black", linewidth=1.5)
log_scale_axes[1].grid(True, alpha=0.3)

log_scale_fig.colorbar(
    log_scale_confidence_points,
    ax=log_scale_axes,
    orientation="vertical",
    label="Analysis confidence",
)

log_scale_output_path = output_dir / f"{airfoil_name}_polar_log_scale.png"
log_scale_fig.savefig(log_scale_output_path, dpi=200)
print(f"Saved plot to: {log_scale_output_path}")

plt.show()

