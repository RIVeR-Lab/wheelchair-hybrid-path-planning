"""
run_simulation.py  --  VAN-RAMP VERSION
=======================================
Matplotlib figure/artist setup + driver for one simulation run.
enable_animation=True  -> watch it live with FuncAnimation.
enable_animation=False -> runs to the end without opening a window (Monte Carlo).

Difference from the station-based version: no waypoint/polyline parameters, no station
plotting. The global path is recomputed every frame inside simulation_update;
the initial_path here is only there so that mystates has a valid initial
value.
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation

import scenario_config as cfg
from tsp_planner import direct_corner_path
from forces import init
from simulation_update import update


def run_simulation(
    q_rrt, q_astar, q_goal_final,
    obstacle_speeds, rectangle_speeds,
    obstacles_true, rect_obstacles, obstacles_noisy,
    expanded_rects, eps_expanded_rects,
    sigma, v_robot, path_data_rrt, path_data_astar,
    rrt, enable_animation=True, n_frames=800,
):
    plt.close("all")

    fig, ax = plt.subplots(figsize=(8, 8), dpi=80)
    # ADDED BY DAMLA TO MAKE THE FIGURE LOOK LARGER:
    # ax.set_xlim(*cfg.CAGE_XLIM)
    # ax.set_ylim(*cfg.CAGE_YLIM)
    ax.set_xlim(-30, 25)
    ax.set_ylim(-30, 20)
    ax.set_aspect('equal')
    # ax.set_title(f"Van-Ramp: RRT vs A*  "
    #                  f"({'point' if cfg.ROBOT_IS_POINT else 'ellipse'} robot, BUFFER={cfg.BUFFER})")
    # ADDED BY DAMLA TO MAKE THE FIGURE LOOK NICER:
    ax.set_title("Van-Ramp Scenario: PF-RRT and PF-A* (Ellipse Robot)", fontsize=14)
    # ax.set_xlabel("X (m)")
    # ax.set_ylabel("Y (m)")
    ax.set_xlabel("X (m)", fontsize=14)
    ax.set_ylabel("Y (m)", fontsize=14)
    ax.tick_params(axis='both', labelsize=12)
    # end of the added part
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.grid(color='gray', linestyle='--', linewidth=0.4, alpha=0.7)

    path_line_rrt, = ax.plot([], [], 'r-', linewidth=2, label="PF + RRT (ours)")
    robot_dot_rrt, = ax.plot([], [], 'ro', markersize=2 if not cfg.ROBOT_IS_POINT else 6)
    path_line_astar, = ax.plot([], [], 'b-', linewidth=2, label="PF + A* (ours)")
    robot_dot_astar, = ax.plot([], [], 'bo', markersize=2 if not cfg.ROBOT_IS_POINT else 6)

    true_scatter = ax.scatter([], [], c='black', s=40, label="Human - true center")
    noisy_scatter = ax.scatter([], [], c='red', s=40, label="Human - noisy center")
    goal_dot, = ax.plot(q_goal_final[0], q_goal_final[1], 'go', markersize=8, label="Goal")

    #ax.legend(loc="upper right", fontsize=8)
    # ALSO UPDATED BY DAMLA:
    ax.legend(fontsize=11, loc='lower right', labelspacing=0.3,
              handlelength=1.5, borderpad=0.3, framealpha=0.9)

    # Initial global path. update() will recompute it at frame 0 anyway,
    # but mystates should hold a valid initial value.
    initial_path_rrt = direct_corner_path(q_rrt, q_goal_final, rect_obstacles,
                                          expanded_rects, eps_expanded_rects)
    initial_path_astar = direct_corner_path(q_astar, q_goal_final, rect_obstacles,
                                            expanded_rects, eps_expanded_rects)

    mystates = {
        "q_rrt": q_rrt, "q_astar": q_astar,
        "obstacle_speeds": obstacle_speeds, "ani": None, "time": 0,
        "q_goal_final": q_goal_final,
        "obstacles_true": obstacles_true,
        "rectangle_speeds": rectangle_speeds, "rect_obstacles": rect_obstacles,
        "obstacles_noisy": obstacles_noisy, "sigma": sigma, "v_robot": v_robot,
        "path_data_rrt": path_data_rrt, "path_data_astar": path_data_astar,
        "path_line_rrt": path_line_rrt, "path_line_astar": path_line_astar,
        "robot_dot_rrt": robot_dot_rrt, "robot_dot_astar": robot_dot_astar,
        "true_scatter": true_scatter, "noisy_scatter": noisy_scatter, "goal_dot": goal_dot,
        "ellipse_patches": [], "rect_patches": [], "expanded_rect_patches": [],
        "robot_patches": [],
        "ax": ax, "expanded_rects": expanded_rects, "eps_expanded_rects": eps_expanded_rects,
        "full_geometric_path_rrt": initial_path_rrt,
        "full_geometric_path_astar": initial_path_astar,
        "rrt": rrt,
        "total_distance_rrt": 0, "total_distance_astar": 0,
        "collision_counter_rrt": 0, "collision_counter_astar": 0,
        "done": False, "done_rrt": False, "done_astar": False,
        "finish_counter_rrt": 0, "finish_counter_astar": 0,
    }

    def init_anim():
        return init(path_line_rrt, path_line_astar, robot_dot_rrt, robot_dot_astar,
                    true_scatter, noisy_scatter, goal_dot)

    if enable_animation:
        ani = animation.FuncAnimation(
            fig, update, frames=n_frames, fargs=(mystates,),
            init_func=init_anim, interval=40, blit=False,
        )
        mystates["ani"] = ani
        plt.show()
    else:
        frame = 0
        while not mystates["done"] and frame < n_frames:
            update(frame, mystates)
            frame += 1

    distance_rrt = mystates["total_distance_rrt"]
    collisions_rrt = mystates["collision_counter_rrt"]
    cost_rrt = distance_rrt + 100 * collisions_rrt

    distance_astar = mystates["total_distance_astar"]
    collisions_astar = mystates["collision_counter_astar"]
    cost_astar = distance_astar + 100 * collisions_astar

    # print("FINAL DISTANCE RRT:", distance_rrt)
    # print("FINAL COLLISIONS RRT:", collisions_rrt)
    # print("FINAL COST RRT:", cost_rrt)
    # print("FINAL DISTANCE ASTAR:", distance_astar)
    # print("FINAL COLLISIONS ASTAR:", collisions_astar)
    # print("FINAL COST ASTAR:", cost_astar)

    return distance_rrt, collisions_rrt, cost_rrt, distance_astar, collisions_astar, cost_astar