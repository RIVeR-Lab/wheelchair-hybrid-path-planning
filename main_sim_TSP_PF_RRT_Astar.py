"""
main_sim_TSP_PF_RRT_Astar.py  --  VAN-RAMP VERSION
==================================================
Entry point for the Van-Ramp scenario: two vans + a single swinging human,
RRT and A* compared head-to-head.

There are no stations, so tsp_path.npy / tsp_polyline.npy are NOT LOADED -
the global path is computed online every frame from the robot's current position
(see simulation_update.py). compute_tsp_path.py is not used in this scenario.

The ONLY place to change the scenario: scenario_config.py.
"""

import numpy as np

import scenario_config as cfg
from rrt_planner import RRTPlanner
from run_simulation import run_simulation


def main():
    distances_rrt, collisions_rrt, costs_rrt = [], [], []
    distances_astar, collisions_astar, costs_astar = [], [], []

    for i in range(cfg.N_MC):
        print(f"\n=== RUN {i + 1} ===")
        state = cfg.new_scenario_state()

        results = run_simulation(
            cfg.Q_START.copy(),
            cfg.Q_START.copy(),
            cfg.Q_GOAL_FINAL.copy(),
            state["obstacle_speeds"],
            state["rectangle_speeds"],
            state["obstacles_true"],
            state["rect_obstacles"],
            state["obstacles_noisy"],
            state["expanded_rects"],
            state["eps_expanded_rects"],
            cfg.SIGMA,
            cfg.V_ROBOT,
            [cfg.Q_START.copy()],
            [cfg.Q_START.copy()],
            RRTPlanner(step_size=cfg.RRT_STEP_SIZE, max_iterations=cfg.RRT_MAX_ITERATIONS),
            enable_animation=True,
        )

        d_rrt, c_rrt, cost_rrt, d_astar, c_astar, cost_astar = results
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