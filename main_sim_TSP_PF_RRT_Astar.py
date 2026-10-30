"""
main_sim_TSP_PF_RRT_Astar.py
=============================
Entry point for the "real" simulation: TSP (global waypoint order) +
Potential Field (local reactive avoidance) + RRT vs. A* (local planners),
compared head-to-head over N_MC Monte Carlo runs.

To change the test platform (obstacle density), edit ONE line at the top
of scenario_config.py - nothing in this file needs to change.

Run from anywhere - paths to tsp_path.npy / tsp_polyline.npy are resolved
relative to this script's own folder, not to whatever directory you
happened to `cd` into first.
"""

import os
import numpy as np

import scenario_config as cfg
from rrt_planner import RRTPlanner
from run_simulation import run_simulation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
N_MC = cfg.N_MC


def main():
    state = cfg.new_scenario_state()

    tsp_path_file = os.path.join(SCRIPT_DIR, "tsp_path.npy")
    tsp_polyline_file = os.path.join(SCRIPT_DIR, "tsp_polyline.npy")
    if not (os.path.exists(tsp_path_file) and os.path.exists(tsp_polyline_file)):
        raise FileNotFoundError(
            "tsp_path.npy / tsp_polyline.npy not found next to this script.\n"
            "Run `python3 compute_tsp_path.py` first (for the SCENARIO currently "
            "selected in scenario_config.py) to generate them."
        )

    full_geometric_path_rrt = np.load(tsp_path_file)
    full_geometric_polyline_rrt = np.load(tsp_polyline_file)
    q_goal_rrt = full_geometric_polyline_rrt[2]

    full_geometric_path_astar = full_geometric_path_rrt
    full_geometric_polyline_astar = full_geometric_polyline_rrt
    q_goal_astar = full_geometric_polyline_astar[2]

    distances_rrt, collisions_rrt, costs_rrt = [], [], []
    distances_astar, collisions_astar, costs_astar = [], [], []

    for i in range(N_MC):
        print(f"\n=== RUN {i + 1} ===")
        run_state = cfg.new_scenario_state()  # fresh obstacle positions/noise each run

        d_rrt, c_rrt, cost_rrt, d_astar, c_astar, cost_astar = run_simulation(
            cfg.Q_START.copy(),
            cfg.Q_START.copy(),
            q_goal_rrt.copy(),
            q_goal_astar.copy(),
            cfg.Q_GOAL_FINAL.copy(),
            run_state["obstacle_speeds"],
            run_state["rectangle_speeds"],
            run_state["waypoints"],
            run_state["obstacles_true"],
            run_state["rect_obstacles"],
            run_state["obstacles_noisy"],
            run_state["expanded_rects"],
            run_state["eps_expanded_rects"],
            cfg.SIGMA,
            cfg.V_ROBOT,
            [cfg.Q_START.copy()],
            [cfg.Q_START.copy()],
            full_geometric_path_rrt.copy(),
            full_geometric_polyline_rrt.copy(),
            full_geometric_path_astar.copy(),
            full_geometric_polyline_astar.copy(),
            RRTPlanner(cfg.RRT_STEP_SIZE, cfg.RRT_MAX_ITERATIONS),
            enable_animation=True,
        )
        distances_rrt.append(d_rrt); collisions_rrt.append(c_rrt); costs_rrt.append(cost_rrt)
        distances_astar.append(d_astar); collisions_astar.append(c_astar); costs_astar.append(cost_astar)

    print("\n=== MONTE CARLO RESULTS ===")
    print("Average Distance RRT:", np.mean(distances_rrt))
    print("Average Collisions RRT:", np.mean(collisions_rrt))
    print("Average Cost RRT:", np.mean(costs_rrt))
    print("All Distances RRT:", distances_rrt)
    print("All Costs RRT:", costs_rrt)

    print("Average Distance Astar:", np.mean(distances_astar))
    print("Average Collisions Astar:", np.mean(collisions_astar))
    print("Average Cost Astar:", np.mean(costs_astar))
    print("All Distances Astar:", distances_astar)
    print("All Costs Astar:", costs_astar)


if __name__ == "__main__":
    main()
