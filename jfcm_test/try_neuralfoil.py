from pathlib import Path

import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np
import neuralfoil as nf

# Define the airfoil and flow conditions for this analysis.
airfoil_name = "naca4412"
angle_of_attack = 5
reynolds_number = 5e6

# Run NeuralFoil for the selected condition.
results = nf.get_aero_from_airfoil(
    airfoil=asb.Airfoil(airfoil_name),
    alpha=angle_of_attack,
    Re=reynolds_number,
)

# Print the main aerodynamic outputs, followed by every returned output.
print("NeuralFoil, first outputs:")
for key in ("CL", "CD", "CM", "analysis_confidence"):
    print(f"{key}: {results[key]}")

print("\nAll NeuralFoil outputs:")
for key, value in results.items():
    print(f"{key}: {value}")

# Print the boundary-layer properties at each chordwise evaluation point.
for i, x_c in enumerate(nf.bl_x_points):
    print(f"x/c={x_c:.5f}")
    print(f"i={i}")
    for surface in ("upper", "lower"):
        theta = results[f"{surface}_bl_theta_{i}"]
        shape_factor = results[f"{surface}_bl_H_{i}"]
        velocity_ratio = results[f"{surface}_bl_ue/vinf_{i}"]
        print(
            f"  {surface}: theta={theta}, "
            f"H={shape_factor}, ue/vinf={velocity_ratio}"
        )

# Set up the boundary-layer quantities to plot against x/c.
x_c = nf.bl_x_points
plot_specs = (
    ("theta", r"Momentum thickness, $\theta$", r"$\theta$"),
    ("H", "Shape factor, H", "H"),
    ("ue/vinf", "Velocity ratio, ue/vinf", "ue/vinf"),
)

# Plot upper- and lower-surface distributions side by side.
fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
fig.suptitle(
    f"{airfoil_name.upper()} | Re = {reynolds_number:.2e} | "
    f"angle of attack = {angle_of_attack:g} deg"
)

for ax, (quantity, title, y_label) in zip(axes, plot_specs):
    for surface, label, color in (
        ("lower", "Bottom surface", "tab:blue"),
        ("upper", "Upper surface", "tab:red"),
    ):
        values = np.array(
            [
                np.asarray(results[f"{surface}_bl_{quantity}_{i}"]).item()
                for i in range(len(x_c))
            ]
        )
        ax.plot(x_c, values, color=color, label=label)

    ax.set_title(title)
    ax.set_xlabel("x/c")
    ax.set_ylabel(y_label)
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()

# Save the figure and display it.
output_dir = Path(__file__).parent / "outputs"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "boundary_layer_distributions.png"
fig.savefig(output_path, dpi=200)
#plt.close(fig)
print(f"\nSaved plot to: {output_path}")
plt.show()