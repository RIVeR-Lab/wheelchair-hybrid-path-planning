"""
simulation_update.py  --  VAN-RAMP VERSION
==========================================
The "brain" of every frame: moves the humans, computes the APF forces,
asks the RRT and local A* planners for one step each, advances both robots,
counts collisions and refreshes the plot.

DIFFERENCES from the station-based version (the part specific to Van-Ramp):
  1. The global path is NOT read from .npy - it is recomputed every frame from
     the robot's CURRENT position with direct_corner_path(). No TSP/PSO, no
     stations to order.
  2. No station bookkeeping (stop_counter, goals_achieved_so_far, polyline).
     Instead there is corner-by-corner tracking: _next_subgoal() gives the next intermediate corner,
     and the goal is always q_goal_final.
  3. With HUMAN_SWING_MODE the human swings: it shuttles between SWING_A <-> SWING_B,
     with its speed magnitude fixed at HUMAN_WALK_SPEED.

Everything else (robot body/ellipse, vortex term, humans separating from
each other, speed resampling, A*/RRT improvements) is the SAME as in the station-based
version - it comes from the shared files (forces, astar_planner, rrt_planner,
geometry_utils).
"""

from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import scenario_config as cfg
from geometry_utils import (point_in_rect, compute_expanded_rects,
                            push_point_out_of_rect, separate_ellipses, ellipse_dims)
from point import Point
from astar_planner import astar_local, euclidean_distance, successors
from tsp_planner import direct_corner_path
from forces import (
    total_force, repulsive_force, repulsive_force_rectangles,
    closest_point_and_tangent_on_polyline, pull_tangent_force,
    apply_stochastic_maneuver, resample_speed_magnitudes, is_collision_check,
)


def _next_subgoal(q, path, q_goal_final):
    """
    Corner-by-corner tracking: the NEXT intermediate corner the robot should go to.

    direct_corner_path() is computed every frame from the robot's CURRENT position,
    so path[0] and path[1] are the robot itself, and the first actual corner is path[2]. If the
    robot is closer than cfg.SUBGOAL_TOLERANCE to the next corner, it moves on to the one after it.
    Once all corners have been reached, the goal is directly the final goal.
    """
    if path is None or len(path) < 3:
        return q_goal_final
    for corner in path[2:]:
        if np.linalg.norm(q - corner) > cfg.SUBGOAL_TOLERANCE:
            return np.array(corner, dtype=float)
    return q_goal_final


def update(frame, mystates):
    q_rrt = mystates["q_rrt"]
    q_astar = mystates["q_astar"]
    obstacle_speeds = mystates["obstacle_speeds"]
    ani = mystates["ani"]
    time = mystates["time"]
    q_goal_final = mystates["q_goal_final"]
    obstacles_true = mystates["obstacles_true"]
    rectangle_speeds = mystates["rectangle_speeds"]
    rect_obstacles = mystates["rect_obstacles"]
    obstacles_noisy = mystates["obstacles_noisy"]
    sigma = mystates["sigma"]
    v_robot = mystates["v_robot"]
    path_data_rrt = mystates["path_data_rrt"]
    path_data_astar = mystates["path_data_astar"]
    path_line_rrt = mystates["path_line_rrt"]
    path_line_astar = mystates["path_line_astar"]
    robot_dot_rrt = mystates["robot_dot_rrt"]
    robot_dot_astar = mystates["robot_dot_astar"]
    true_scatter = mystates["true_scatter"]
    noisy_scatter = mystates["noisy_scatter"]
    ellipse_patches = mystates["ellipse_patches"]
    rect_patches = mystates["rect_patches"]
    expanded_rect_patches = mystates["expanded_rect_patches"]
    ax = mystates["ax"]
    expanded_rects = mystates["expanded_rects"]
    eps_expanded_rects = mystates["eps_expanded_rects"]
    full_geometric_path_rrt = mystates["full_geometric_path_rrt"]
    full_geometric_path_astar = mystates["full_geometric_path_astar"]
    rrt = mystates["rrt"]
    total_distance_rrt = mystates["total_distance_rrt"]
    total_distance_astar = mystates["total_distance_astar"]
    collision_counter_rrt = mystates["collision_counter_rrt"]
    collision_counter_astar = mystates["collision_counter_astar"]
    done = mystates["done"]
    done_rrt = mystates["done_rrt"]
    done_astar = mystates["done_astar"]
    finish_counter_rrt = mystates["finish_counter_rrt"]
    finish_counter_astar = mystates["finish_counter_astar"]

    # Robot heading: the direction of motion in the PREVIOUS frame. The force computation
    # needs to know the robot's body, and the body's heading comes from the direction
    # given by the force - so we use it with a one-frame delay (dt=0.01 s, negligible).
    # In point mode it is None: all collision/force computations treat the robot
    # as a point.
    robot_patches = mystates.setdefault("robot_patches", [])
    if cfg.ROBOT_IS_POINT:
        theta_rrt = theta_astar = None
    else:
        theta_rrt = mystates.get("theta_rrt", 0.0)
        theta_astar = mystates.get("theta_astar", 0.0)

    tolerance = cfg.GOAL_TOLERANCE
    dt = cfg.DT
    time = time + 1

    # =======================================================================
    # 1) HUMAN MOTION
    # =======================================================================
    if getattr(cfg, "HUMAN_SWING_MODE", False):
        # Swing mode: the human shuttles between SWING_A <-> SWING_B.
        # It reverses direction at the ends; the speed magnitude is fixed at HUMAN_WALK_SPEED,
        # so the stochastic maneuver and speed resampling are NOT ACTIVE.
        A, B = cfg.SWING_A, cfg.SWING_B
        seg = B - A
        seg2 = np.dot(seg, seg)
        for i in range(len(obstacles_true)):
            obstacles_true[i] = obstacles_true[i] + obstacle_speeds[i] * dt
            t = np.dot(obstacles_true[i] - A, seg) / seg2
            if t >= 1.0 or t <= 0.0:
                obstacle_speeds[i] = -obstacle_speeds[i]
                obstacles_true[i] = obstacles_true[i] + obstacle_speeds[i] * dt
    else:
        # Free walking: direction from the stochastic maneuver, magnitude from HUMAN_SPEED_MODE
        obstacle_speeds = apply_stochastic_maneuver(obstacle_speeds)
        if cfg.HUMAN_SPEED_MODE == "resample":
            if time % cfg.HUMAN_SPEED_RESAMPLE_PERIOD == 0:
                obstacle_speeds = resample_speed_magnitudes(
                    obstacle_speeds, cfg.VMAG_MIN, cfg.VMAG_MAX)
        for i in range(len(obstacles_true)):
            obstacles_true[i] = obstacles_true[i] + obstacle_speeds[i] * dt

    # 1a) Humans do not walk through each other. The criterion is the ellipses' OWN
    #     geometry (size + heading) - see geometry_utils.separate_ellipses.
    _a_sep, _b_sep, _th_sep = ellipse_dims(
        obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
        cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
    )
    obstacles_true[:] = separate_ellipses(
        obstacles_true, _a_sep, _b_sep, _th_sep,
        factor=cfg.HUMAN_SEPARATION_FACTOR,
        strength=cfg.HUMAN_SEPARATION_STRENGTH,
    )

    # 1b) A human walking into a van is pushed out through the nearest edge.
    for i in range(len(obstacles_true)):
        for rect in rect_obstacles:
            obstacles_true[i] = push_point_out_of_rect(
                obstacles_true[i], rect,
                clearance=cfg.HUMAN_RECT_CLEARANCE,
                margin=cfg.HUMAN_RECT_PUSH_MARGIN)

    # 1c) Vans (stationary in Van-Ramp, rectangle_speeds = 0)
    for i in range(len(rect_obstacles)):
        rect_obstacles[i][0] += rectangle_speeds[i][0] * dt
        rect_obstacles[i][1] += rectangle_speeds[i][1] * dt
    expanded_rects = compute_expanded_rects(rect_obstacles, buffer=cfg.BUFFER).tolist()

    # 2) MoCap noise
    obstacles_noisy[:] = obstacles_true + np.random.normal(0, sigma, obstacles_true.shape)

    # =======================================================================
    # 3) GLOBAL PATH - every frame from the robot's CURRENT position
    # =======================================================================
    if not done_rrt:
        new_path_rrt = direct_corner_path(
            q_rrt, q_goal_final, rect_obstacles, expanded_rects, eps_expanded_rects)
        if new_path_rrt is not None:
            full_geometric_path_rrt = new_path_rrt
    if not done_astar:
        new_path_astar = direct_corner_path(
            q_astar, q_goal_final, rect_obstacles, expanded_rects, eps_expanded_rects)
        if new_path_astar is not None:
            full_geometric_path_astar = new_path_astar

    # Local goal: the next intermediate corner. Once reached, it moves on to the next corner.
    subgoal_rrt = _next_subgoal(q_rrt, full_geometric_path_rrt, q_goal_final)
    subgoal_astar = _next_subgoal(q_astar, full_geometric_path_astar, q_goal_final)

    # =======================================================================
    # 4) FORCES
    # =======================================================================
    # The global path tangents must be computed FIRST: the vortex term inside the force
    # uses them (they decide which side to go around).
    p_rrt, t_hat_rrt = closest_point_and_tangent_on_polyline(
        q_rrt, full_geometric_path_rrt, q_goal_final, flag=0)
    p_astar, t_hat_astar = closest_point_and_tangent_on_polyline(
        q_astar, full_geometric_path_astar, q_goal_final, flag=0)

    # Repulsive forces ONLY - used when escaping a collision
    # (push_out_of_collision). The total force is NOT used: its attractive term would
    # pull the robot toward the goal, i.e., back into the obstacle it is trying to escape from.
    # The vortex is also OFF (t_hat is not passed): the goal is to get straight out, not to go around.
    F1 = (repulsive_force(q_rrt, obstacles_noisy, obstacle_speeds, theta_rrt)
          + repulsive_force_rectangles(q_rrt, rect_obstacles))
    F1_astar = (repulsive_force(q_astar, obstacles_noisy, obstacle_speeds, theta_astar)
                + repulsive_force_rectangles(q_astar, rect_obstacles))

    F_rrt = total_force(q_rrt, subgoal_rrt, obstacles_noisy, obstacle_speeds,
                        rect_obstacles, robot_theta_deg=theta_rrt, t_hat=t_hat_rrt)
    F_astar = total_force(q_astar, subgoal_astar, obstacles_noisy, obstacle_speeds,
                          rect_obstacles, robot_theta_deg=theta_astar, t_hat=t_hat_astar)

    F_rrt = F_rrt + pull_tangent_force(q_rrt, p_rrt, t_hat_rrt)
    F_astar = F_astar + pull_tangent_force(q_astar, p_astar, t_hat_astar)

    # =======================================================================
    # 5) ROBOT MOTION -- RRT
    # =======================================================================
    if not done_rrt:
        F_rrt_norm = np.linalg.norm(F_rrt)
        direction_rrt = F_rrt / F_rrt_norm if F_rrt_norm >= 1e-8 else np.zeros_like(F_rrt)

        if F_rrt_norm >= 1e-8 and not cfg.ROBOT_IS_POINT:
            theta_rrt = np.degrees(np.arctan2(direction_rrt[1], direction_rrt[0]))

        q_old_rrt = q_rrt.copy()
        q_target_local_rrt = q_rrt + cfg.RRT_LOCAL_LOOKAHEAD * direction_rrt

        rrt_path = rrt.plan_path(
            start=Point(q_rrt[0], q_rrt[1]),
            goal=Point(q_target_local_rrt[0], q_target_local_rrt[1]),
            obstacles_noisy=obstacles_noisy,
            rect_obstacles=rect_obstacles,
            obstacle_speeds=obstacle_speeds,
            F=F1,
            expanded_rects=expanded_rects,
            robot_theta_deg=theta_rrt,
        )

        if rrt_path is not None and len(rrt_path) > 1:
            rrt_path = rrt.smooth_moving_average(rrt_path)
            target_rrt = np.array([rrt_path[1].x, rrt_path[1].y])
            vector_to_target_rrt = target_rrt - q_rrt
            dist_rrt = np.linalg.norm(vector_to_target_rrt)

            if dist_rrt > 1e-8:
                q_new = q_rrt + v_robot * dt * vector_to_target_rrt / dist_rrt
                p1 = Point(q_rrt[0], q_rrt[1])
                p2 = Point(q_new[0], q_new[1])
                if not rrt._is_path_clear(p1, p2, obstacles_noisy, obstacle_speeds, theta_rrt):
                    q_new = np.array([rrt_path[1].x, rrt_path[1].y])
                q_rrt = q_new
        else:
            # No path -> the robot WAITS WHERE IT IS. The potential field does not take over:
            # once the human passes, the gap reopens and the robot carries on.
            print("RRT failed to find path - waiting")

        path_data_rrt.append(q_rrt.copy())
        total_distance_rrt += np.linalg.norm(q_rrt - q_old_rrt)

    # =======================================================================
    # 5) ROBOT MOTION -- A*
    # =======================================================================
    if not done_astar:
        F_astar_norm = np.linalg.norm(F_astar)
        direction_astar = F_astar / F_astar_norm if F_astar_norm >= 1e-8 else np.zeros_like(F_astar)

        if F_astar_norm >= 1e-8 and not cfg.ROBOT_IS_POINT:
            theta_astar = np.degrees(np.arctan2(direction_astar[1], direction_astar[0]))

        q_old_astar = q_astar.copy()
        q_target_local_astar = q_astar + cfg.ASTAR_LOCAL_LOOKAHEAD * direction_astar

        xmin, xmax = q_astar[0] - cfg.ASTAR_LOCAL_HALF_BOX, q_astar[0] + cfg.ASTAR_LOCAL_HALF_BOX
        ymin, ymax = q_astar[1] - cfg.ASTAR_LOCAL_HALF_BOX, q_astar[1] + cfg.ASTAR_LOCAL_HALF_BOX
        q_target_local_astar = np.clip(q_target_local_astar, [xmin, ymin], [xmax, ymax])

        astar_path = astar_local(
            start_state=tuple(q_astar),
            goal_state=tuple(q_target_local_astar),
            heuristic_func=euclidean_distance,
            successors_func=successors,
            obstacles_noisy=obstacles_noisy,
            obstacle_speeds=obstacle_speeds,
            rect_obstacles=rect_obstacles,
            bounds=(xmin, xmax, ymin, ymax),
            step=cfg.ASTAR_LOCAL_STEP,
            back_cost=cfg.ASTAR_BACK_COST,
            side_cost=cfg.ASTAR_SIDE_COST,
            neighborhood=cfg.ASTAR_NEIGHBORHOOD,
            F=F1_astar,
            robot_theta_deg=theta_astar,
        )

        if astar_path is not None and len(astar_path) > 1:
            target_astar = np.array([astar_path[1][0], astar_path[1][1]])
            vector_to_target_astar = target_astar - q_astar
            dist_astar = np.linalg.norm(vector_to_target_astar)
            if dist_astar > 1e-8:
                q_astar = q_astar + v_robot * dt * vector_to_target_astar / dist_astar
        else:
            print("A* failed to find path - waiting")

        path_data_astar.append(q_astar.copy())
        total_distance_astar += np.linalg.norm(q_astar - q_old_astar)

    # =======================================================================
    # 6) END: has the final goal been reached
    # =======================================================================
    if not done_rrt and np.linalg.norm(q_rrt - q_goal_final) < tolerance:
        if finish_counter_rrt == 0:
            print(f"Reached goal with RRT at time {time/100}")
            print(f"Total traveled distance (RRT): {total_distance_rrt:.3f}")
            done_rrt = True
            mystates["distance_rrt"] = total_distance_rrt
            mystates["collision_rrt"] = collision_counter_rrt
        finish_counter_rrt += 1

    if not done_astar and np.linalg.norm(q_astar - q_goal_final) < tolerance:
        if finish_counter_astar == 0:
            print(f"Reached goal with A* at time {time/100}")
            print(f"Total traveled distance (A*): {total_distance_astar:.3f}")
            done_astar = True
            mystates["distance_astar"] = total_distance_astar
            mystates["collision_astar"] = collision_counter_astar
        finish_counter_astar += 1

    if done_rrt and done_astar:
        cost_rrt = total_distance_rrt + 100 * collision_counter_rrt
        cost_astar = total_distance_astar + 100 * collision_counter_astar
        mystates["cost_rrt"] = cost_rrt
        mystates["cost_astar"] = cost_astar
        mystates["done"] = True

        if ani is not None:
            ani.event_source.stop()
            mytime = datetime.now().strftime("%Y%m%d_%H%M%S")
            plt.savefig(f"sim_result_rrt_{cost_rrt:.2f}_astar_{cost_astar:.2f}_{mytime}.png",
                        dpi=600, bbox_inches="tight")
        return mystates

    # =======================================================================
    # 7) COLLISION COUNTING (scoring only, no effect on motion)
    # =======================================================================
    if not done_rrt:
        count, hits = is_collision_check(q_rrt, obstacles_noisy, obstacle_speeds, theta_rrt)
        if count > 0:
            print("Collision detected with obstacle RRT:", hits)
            collision_counter_rrt += count
        for rect in rect_obstacles:
            if point_in_rect(q_rrt, rect):
                print("Collision detected with rectangle RRT:", rect)
                collision_counter_rrt += 1

    if not done_astar:
        count, hits = is_collision_check(q_astar, obstacles_noisy, obstacle_speeds, theta_astar)
        if count > 0:
            print("Collision detected with obstacle Astar:", hits)
            collision_counter_astar += count
        for rect in rect_obstacles:
            if point_in_rect(q_astar, rect):
                print("Collision detected with rectangle Astar:", rect)
                collision_counter_astar += 1

    # =======================================================================
    # 8) PLOTTING
    # =======================================================================
    arr_rrt = np.array(path_data_rrt)
    path_line_rrt.set_data(arr_rrt[:, 0], arr_rrt[:, 1])
    robot_dot_rrt.set_data([q_rrt[0]], [q_rrt[1]])

    arr_astar = np.array(path_data_astar)
    path_line_astar.set_data(arr_astar[:, 0], arr_astar[:, 1])
    robot_dot_astar.set_data([q_astar[0]], [q_astar[1]])

    true_scatter.set_offsets(obstacles_true)
    noisy_scatter.set_offsets(obstacles_noisy)

    # Robot bodies: drawn only in ellipse mode. In point mode theta is None,
    # so Ellipse(angle=None) would raise an error anyway.
    for rp in robot_patches:
        rp.remove()
    robot_patches.clear()
    if not cfg.ROBOT_IS_POINT:
        for q_rob, th_rob, col in ((q_rrt, theta_rrt, 'red'), (q_astar, theta_astar, 'blue')):
            body = Ellipse(xy=(q_rob[0], q_rob[1]),
                           width=2 * cfg.ROBOT_A, height=2 * cfg.ROBOT_B,
                           angle=th_rob if th_rob is not None else 0.0,
                           edgecolor=col, facecolor=col, alpha=0.55, linewidth=1.5)
            ax.add_patch(body)
            robot_patches.append(body)

    for e in ellipse_patches:
        e.remove()
    ellipse_patches.clear()
    for i, obs in enumerate(obstacles_true):
        vx, vy = obstacle_speeds[i]
        vmag = np.sqrt(vx ** 2 + vy ** 2)
        theta = np.degrees(np.arctan2(vy, vx))
        a = min(cfg.ELLIPSE_A_BASE[i] + cfg.ELLIPSE_ALPHA * vmag, cfg.ELLIPSE_A_MAX)
        b = min(cfg.ELLIPSE_B_BASE[i] + cfg.ELLIPSE_BETA * vmag, cfg.ELLIPSE_B_MAX)

        ellipse = Ellipse(xy=(obs[0], obs[1]), width=2 * a, height=2 * b, angle=theta,
                          edgecolor='black', facecolor='cyan', alpha=0.15,
                          linestyle='--', linewidth=1.2)
        ax.add_patch(ellipse)
        ellipse_patches.append(ellipse)

    for r in rect_patches:
        r.remove()
    rect_patches.clear()
    for x, y, w, h in rect_obstacles:
        rect = plt.Rectangle((x, y), w, h, fill=False, linewidth=2)
        ax.add_patch(rect)
        rect_patches.append(rect)

    for er in expanded_rect_patches:
        er.remove()
    expanded_rect_patches.clear()
    for x, y, w, h in expanded_rects:
        rect2 = plt.Rectangle((x, y), w, h, fill=False, linewidth=1.5,
                              edgecolor='orange', linestyle='--')
        ax.add_patch(rect2)
        expanded_rect_patches.append(rect2)

    print(f"Time: {time/100} s.")

    mystates.update({
        "q_rrt": q_rrt, "q_astar": q_astar, "obstacle_speeds": obstacle_speeds,
        "theta_rrt": theta_rrt, "theta_astar": theta_astar,
        "robot_patches": robot_patches,
        "ani": ani, "time": time, "q_goal_final": q_goal_final,
        "obstacles_true": obstacles_true, "rectangle_speeds": rectangle_speeds,
        "rect_obstacles": rect_obstacles, "obstacles_noisy": obstacles_noisy,
        "sigma": sigma, "v_robot": v_robot,
        "path_data_rrt": path_data_rrt, "path_data_astar": path_data_astar,
        "expanded_rects": expanded_rects, "eps_expanded_rects": eps_expanded_rects,
        "full_geometric_path_rrt": full_geometric_path_rrt,
        "full_geometric_path_astar": full_geometric_path_astar,
        "rrt": rrt,
        "total_distance_rrt": total_distance_rrt, "total_distance_astar": total_distance_astar,
        "collision_counter_rrt": collision_counter_rrt,
        "collision_counter_astar": collision_counter_astar,
        "done": done, "done_rrt": done_rrt, "done_astar": done_astar,
        "finish_counter_rrt": finish_counter_rrt, "finish_counter_astar": finish_counter_astar,
    })
    return mystates