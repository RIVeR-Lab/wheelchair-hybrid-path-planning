"""
preview_global_path.py
======================
Plots the Van-Ramp global path (the corner-routing route) and saves it as a PDF.

Replaces the old preview_single_truck_path.py. The only difference: the scenario
numbers are NOT COPIED here, they are read from scenario_config - so the plot
adapts automatically when ROBOT_IS_POINT / BUFFER change, instead of drawing the wrong
route with a fixed BUFFER=1.0 as the old script did.

The humans are intentionally not drawn: the global path only goes around the RECTANGLES;
avoiding the humans is the job of the local planners (RRT / A*) and the APF.
"""

import numpy as np
import matplotlib.pyplot as plt

import scenario_config as cfg
from tsp_planner import direct_corner_path

# ---------------------------------------------------------------------
# 1) CORNER ROUTING: start -> goal (single segment, NO TSP/PSO)
# ---------------------------------------------------------------------
full_geometric_path = direct_corner_path(
    cfg.Q_START, cfg.Q_GOAL_FINAL,
    cfg.RECT_OBSTACLES, cfg.EXPANDED_RECTS, cfg.EPS_EXPANDED_RECTS,
)
if full_geometric_path is None:
    raise SystemExit("No route found - start/goal may be inside a buffer zone.")

print("Global path points:")
print(full_geometric_path)
print("Total segment length:",
      float(np.sum(np.linalg.norm(np.diff(full_geometric_path, axis=0), axis=1))))
print(f"ROBOT_IS_POINT={cfg.ROBOT_IS_POINT}  BUFFER={cfg.BUFFER}")

# ---------------------------------------------------------------------
# 2) PLOT AND SAVE AS PDF
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
ax.set_xlim(-30, 30)
ax.set_ylim(-30, 30)
ax.set_aspect('equal')
ax.set_title("Global Path Preview: Van-Ramp Scenario")
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.grid(True)

ax.plot(cfg.Q_START[0], cfg.Q_START[1], 'ro', markersize=8, label="Start")
ax.plot(cfg.Q_GOAL_FINAL[0], cfg.Q_GOAL_FINAL[1], 'go', markersize=8, label="Goal")

# Label only the FIRST rectangle -> a single "Van" entry in the legend
for i, (x, y, w, h) in enumerate(cfg.RECT_OBSTACLES):
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, linewidth=2,
                               edgecolor='black', label="Van" if i == 0 else None))
for i, (x, y, w, h) in enumerate(cfg.EXPANDED_RECTS):
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, linewidth=1.5,
                               edgecolor='orange', linestyle='--',
                               label="Expanded Van" if i == 0 else None))

ax.plot(full_geometric_path[:, 0], full_geometric_path[:, 1],
        color='pink', linewidth=3, marker='o', markersize=4, label="Global path")

ax.legend()
plt.savefig("global_path_preview.pdf")
plt.show()
print("Saved: global_path_preview.pdf")
plt.close(fig)