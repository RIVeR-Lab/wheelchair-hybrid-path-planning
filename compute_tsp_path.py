"""
compute_tsp_path.py
====================
Run this once (after picking a SCENARIO in scenario_config.py) to compute
the global TSP path and save it to tsp_path.npy / tsp_polyline.npy.
main_sim_TSP_PF_RRT_Astar.py loads those two files at startup.

Equivalent to the old computeTSP.py, but reading the scenario from
scenario_config instead of having its own copy of the obstacle arrays.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import scenario_config as cfg
from tsp_planner import bestPath, build_tsp_indices, PSO_TSP, build_full_geometric_path
from forces import extract_polyline
from geometry_utils import ellipse_dims

def main():
    state = cfg.new_scenario_state()
    waypoints = state["waypoints"]

    traveller_sm, route_sm = bestPath(
        waypoints, cfg.Q_START, cfg.Q_GOAL_FINAL,
        state["rect_obstacles"], state["expanded_rects"], state["eps_expanded_rects"],
    )
    N, START, END, WAYPOINTS, nodes = build_tsp_indices(cfg.Q_START, cfg.Q_GOAL_FINAL, waypoints)

    best_path, best_cost = None, float("inf")
    for run in range(cfg.PSO_OFFLINE_RUNS):
        path, cost = PSO_TSP(traveller_sm, START=START, END=END, WAYPOINTS=WAYPOINTS,
                              n_particles=cfg.PSO_OFFLINE_PARTICLES,
                              n_iter=cfg.PSO_OFFLINE_ITERS)
        print(f"Run {run + 1} cost = {cost}")
        if cost < best_cost:
            best_cost, best_path = cost, path[:]
    print("Best TSP cost:", best_cost)

    full_geometric_path = build_full_geometric_path(best_path, route_sm)
    full_geometric_polyline = extract_polyline(full_geometric_path, waypoints)

    np.save("tsp_path.npy", full_geometric_path)
    np.save("tsp_polyline.npy", full_geometric_polyline)
    print(f"TSP path saved for scenario '{cfg.SCENARIO}'!")

    _plot(state, waypoints, full_geometric_path)


def _plot(state, waypoints, full_geometric_path):
    obstacles_true = state["obstacles_true"]
    obstacle_speeds = state["obstacle_speeds"]
    rect_obstacles = state["rect_obstacles"]
    expanded_rects = state["expanded_rects"]
    a_arr, b_arr, theta_arr = ellipse_dims(
        obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
        cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
    )

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_title(f"TSP path - scenario: {cfg.SCENARIO}")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect('equal')
    ax.grid(True)

    ax.plot(cfg.Q_START[0], cfg.Q_START[1], 'ro', label="Start")
    ax.plot(cfg.Q_GOAL_FINAL[0], cfg.Q_GOAL_FINAL[1], 'go', label="Goal")
    ax.scatter(waypoints[:, 0], waypoints[:, 1], color='purple', marker='*', s=120, label="Stations")
    ax.scatter(obstacles_true[:, 0], obstacles_true[:, 1], marker='o', alpha=0.5)

    for i in range(obstacles_true.shape[0]):
        x0, y0 = obstacles_true[i]
        ell = Ellipse((x0, y0), width=2 * a_arr[i], height=2 * b_arr[i], angle=theta_arr[i],
                      edgecolor='black', facecolor='cyan', alpha=0.15, linestyle='--', linewidth=1.2)
        ax.add_patch(ell)

    for x, y, w, h in rect_obstacles:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, linewidth=2))
    for x, y, w, h in expanded_rects:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, linewidth=1.5, edgecolor='orange', linestyle='--'))

    path_arr = np.array(full_geometric_path)
    ax.plot(path_arr[:, 0], path_arr[:, 1], color='pink', linewidth=3, label="TSP path")

    ax.legend()
    plt.savefig("TSP_path.pdf")
    plt.show()


if __name__ == "__main__":
    main()
