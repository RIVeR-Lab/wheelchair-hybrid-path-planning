"""
astar_planner.py
=================
A* search over a fixed-step grid of successors.

Two variants (unchanged from the original damla_Astar.py):
  - astar():        global search that must visit every waypoint before the
                     goal (bitmask over visited waypoints). Not currently
                     called by the live simulation, kept for completeness.
  - astar_local():   short-horizon local search used every simulation frame
                     by simulation_update.py to step the A* robot.

Collision checking against the elliptical (dynamic) obstacles used to be a
~30-line block re-typed inside this file AND inside rrt_planner_main.py.
It now calls geometry_utils.ellipse_signed_distance() with the sizes coming
from scenario_config, so there is exactly one implementation.
"""

import heapq
import math
import numpy as np

import scenario_config as cfg
from geometry_utils import ellipse_dims, ellipse_signed_distance, point_in_rect


class Node:
    def __init__(self, state, parent=None, g=0, h=0):
        self.state = state
        self.parent = parent
        self.g = g  # cost from start to this node
        self.h = h  # heuristic estimate to goal

    def f(self):
        return self.g + self.h


# ---------------------------------------------------------------------------
# Collision checks (dynamic ellipses + static rectangles)
# ---------------------------------------------------------------------------

# def is_collision_free(neighbor, obstacles_noisy, obstacle_speeds):
#     """True if `neighbor` (x, y) is outside every elliptical obstacle."""
#     a_arr, b_arr, _ = ellipse_dims(
#         obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
#         cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
#     )
#     for i, obs in enumerate(obstacles_noisy):
#         if ellipse_signed_distance(neighbor, obs, a_arr[i], b_arr[i]) < 0:
#             return False
#     return True

# def is_collision_free(neighbor, obstacles_noisy, obstacle_speeds):
#     """True if `neighbor` (x, y) is outside every elliptical obstacle."""
#     a_arr, b_arr, th_arr = ellipse_dims(
#         obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
#         cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
#     )
#     for i, obs in enumerate(obstacles_noisy):
#         if ellipse_signed_distance(neighbor, obs, a_arr[i], b_arr[i], th_arr[i]) < 0:
#             return False
#     return True

def is_collision_free(neighbor, obstacles_noisy, obstacle_speeds, robot_theta_deg=None):
    """
    True if the ROBOT placed at `neighbor` (x, y) clears every elliptical
    obstacle.
 
    `robot_theta_deg`: the robot's heading. Given, the robot is treated as its
    real ellipse (cfg.ROBOT_A x cfg.ROBOT_B) instead of a point, so candidate
    cells where its BODY would hit a human are rejected. None -> point robot
    (the behaviour before the robot was given a body).
    """
    a_arr, b_arr, th_arr = ellipse_dims(
        obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
        cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
    )
    if robot_theta_deg is None:
        a_r, b_r, th_r = 0.0, 0.0, 0.0
    else:
        a_r, b_r, th_r = cfg.ROBOT_A, cfg.ROBOT_B, robot_theta_deg
 
    for i, obs in enumerate(obstacles_noisy):
        if ellipse_signed_distance(neighbor, obs, a_arr[i], b_arr[i], th_arr[i],
                                   a_r, b_r, th_r) < 0:
            return False
    return True


# def is_collision_free_rect(neighbor, rect_obstacles):
#     """True if `neighbor` (x, y) is outside every rectangular obstacle."""
#     return not any(point_in_rect(neighbor, rect) for rect in rect_obstacles)

def is_collision_free_rect(neighbor, rect_obstacles, robot_theta_deg=None):
    """
    True if the ROBOT placed at `neighbor` (x, y) clears every rectangular
    obstacle (the parked vehicles).
 
    The robot is handled by GROWING each rectangle by the robot's radius and
    testing its centre - the standard configuration-space trick. Growing by
    cfg.ROBOT_A (the LARGER semi-axis) is the worst case, so it is safe
    whichever way the robot happens to be pointing; that is why the heading
    itself is not used here. Being orientation-aware would buy at most
    ROBOT_A - ROBOT_B = 0.1 m, not worth the extra per-edge geometry.
 
    `robot_theta_deg=None` -> point robot, i.e. only the centre must stay out
    of the real rectangle. That was the behaviour before the robot had a body,
    and it let the robot's body sink halfway into a truck.
    """
    clearance = 0.0 if robot_theta_deg is None else cfg.ROBOT_A
    if clearance <= 0.0:
        return not any(point_in_rect(neighbor, rect) for rect in rect_obstacles)
 
    for x, y, w, h in rect_obstacles:
        grown = [x - clearance, y - clearance, w + 2 * clearance, h + 2 * clearance]
        if point_in_rect(neighbor, grown):
            return False
    return True


def is_edge_collision_free(p1, p2,
                           obstacles_noisy, obstacle_speeds,
                           rect_obstacles,
                           robot_theta_deg=None,
                           resolution=0.1):
    """
    Check the entire motion segment from p1 to p2.

    This is important for extended-neighborhood A*, where a successor can be
    more than one grid cell away. Both endpoints may be collision-free even
    though the segment between them intersects an obstacle.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    dist = np.linalg.norm(p2 - p1)

    # Sample the edge with approximately `resolution` metres between checks.
    n_samples = max(2, int(np.ceil(dist / resolution)) + 1)

    for t in np.linspace(0.0, 1.0, n_samples):
        p = tuple(p1 + t * (p2 - p1))

        # Dynamic elliptical obstacles
        if not is_collision_free(
            p,
            obstacles_noisy,
            obstacle_speeds,
            robot_theta_deg
        ):
            return False

        # Static rectangular obstacles
        if not is_collision_free_rect(
            p,
            rect_obstacles,
            robot_theta_deg
        ):
            return False

    return True

# ---------------------------------------------------------------------------
# Pushing a point out of collision
#
# Copy of RRTPlanner._push_out_of_collision(), adapted to A*: this module
# works with plain (x, y) tuples instead of Point objects, and steps by the
# A* grid step instead of the RRT step_size. Same idea, same F direction.
#
# Without this, a target that lands inside a human's ellipse makes astar_local
# unsatisfiable: `h < tolerance` never fires, so the search only ends when the
# open list drains - i.e. after expanding EVERY cell in the bounds box (~500 ms
# instead of ~9 ms). RRT never had this problem because plan_path() has been
# pushing both its start and its goal out of collision all along.
# ---------------------------------------------------------------------------
 
# def push_out_of_collision(q, rect_obstacles, obstacles_noisy, obstacle_speeds,
#                           F, step, max_iter=20):
#     """If `q` starts out inside an obstacle, nudge it along F (the APF force) until free."""
#     q = np.array(q, dtype=float)
#     F = np.asarray(F, dtype=float)
#     normF = np.linalg.norm(F)
#     direction = F / normF if normF >= 1e-8 else np.zeros_like(F)
 
#     for _ in range(max_iter):
#         free = (is_collision_free(tuple(q), obstacles_noisy, obstacle_speeds)
#                 and is_collision_free_rect(tuple(q), rect_obstacles))
#         if free:
#             return tuple(q)
#         q = q + step * direction
 
#     final_free = (is_collision_free(tuple(q), obstacles_noisy, obstacle_speeds)
#                   and is_collision_free_rect(tuple(q), rect_obstacles))
#     if not final_free:
#         print("Warning: Could not fully escape obstacle after max_iter.")
#     return tuple(q)

 
def push_out_of_collision(q, rect_obstacles, obstacles_noisy, obstacle_speeds,
                          F, step, max_iter=20, robot_theta_deg=None):
    """If `q` starts out inside an obstacle, nudge it along F (the APF force) until free."""
    q = np.array(q, dtype=float)
    F = np.asarray(F, dtype=float)
    normF = np.linalg.norm(F)
    direction = F / normF if normF >= 1e-8 else np.zeros_like(F)
 
    for _ in range(max_iter):
        free = (is_collision_free(tuple(q), obstacles_noisy, obstacle_speeds, robot_theta_deg)
                and is_collision_free_rect(tuple(q), rect_obstacles, robot_theta_deg))
        if free:
            return tuple(q)
        q = q + step * direction
 
    final_free = (is_collision_free(tuple(q), obstacles_noisy, obstacle_speeds, robot_theta_deg)
                  and is_collision_free_rect(tuple(q), rect_obstacles, robot_theta_deg))
    if not final_free:
        print("Warning: Could not fully escape obstacle after max_iter A*.")
        return None
    return tuple(q)


# ---------------------------------------------------------------------------
# Heuristic + successor generation
# ---------------------------------------------------------------------------

def euclidean_distance(state, goal_state):
    return np.linalg.norm(np.array(goal_state) - np.array(state))


# --- OLD VERSION: fixed 8 neighbours, no direction cost -------------------------
# def successors(state, bounds, step=0.5):
#     """8-connected grid neighbors within `bounds`, scaled by `step`."""
#     x, y = state
#     moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
#     x_min, x_max, y_min, y_max = bounds
#     result = []
#     for dx, dy in moves:
#         dx_s, dy_s = dx * step, dy * step
#         new_x, new_y = x + dx_s, y + dy_s
#         if x_min <= new_x < x_max and y_min <= new_y < y_max:
#             cost = math.sqrt(dx_s ** 2 + dy_s ** 2) if (dx_s and dy_s) else step
#             result.append(((new_x, new_y), cost))
#     return result


def successors(state, bounds, step=0.5, incoming_dir=None, back_cost=0.0,
               side_cost=0.0, neighborhood=1):
    """
    Grid neighbours within `bounds`, scaled by `step`.

    neighborhood: 1 -> 8 neighbours (one cell away). 2 -> 24 neighbours (two
        cells away included). A larger neighbourhood lets A* jump further, and
        in more directions, in a single move - which makes planning an
        L-shaped manoeuvre through a narrow gap much easier.

    DIRECTIONAL COST (only when `incoming_dir` is given): "forward / sideways /
    backward" is measured against how this node was ENTERED (momentum), NOT
    against the goal. incoming_dir = the direction we arrived here from the
    parent. Moving on in the same direction is forward (no penalty), a right
    angle is sideways (side_cost), reversing is backward (back_cost). In other
    words: doubling back on yourself is expensive.

    Backwards-compatible: called as successors(state, bounds, step) it behaves
    exactly like the old 8-neighbour version (except that straight moves now
    cost the true Euclidean distance, which is the same number).
    """
    x, y = state
    moves = [(dx, dy) for dx in range(-neighborhood, neighborhood + 1)
             for dy in range(-neighborhood, neighborhood + 1)
             if not (dx == 0 and dy == 0)]
    x_min, x_max, y_min, y_max = bounds
    result = []

    idir = None
    if incoming_dir is not None:
        idn = np.linalg.norm(incoming_dir)
        if idn > 1e-9:
            idir = np.array(incoming_dir) / idn

    for dx, dy in moves:
        dx_s, dy_s = dx * step, dy * step
        new_x, new_y = x + dx_s, y + dy_s
        if x_min <= new_x < x_max and y_min <= new_y < y_max:
            cost = math.sqrt(dx_s ** 2 + dy_s ** 2)  # true Euclidean distance
            if idir is not None and (back_cost > 0.0 or side_cost > 0.0):
                mv = np.array([dx_s, dy_s])
                mvn = np.linalg.norm(mv)
                if mvn > 1e-9:
                    cos_ang = np.dot(mv / mvn, idir)  # 1=forward, 0=sideways, -1=backward
                    if cos_ang >= 0.0:
                        penalty = side_cost * (1.0 - cos_ang)
                    else:
                        penalty = side_cost + (back_cost - side_cost) * (-cos_ang)
                    cost += penalty * step
            result.append(((new_x, new_y), cost))
    return result


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def astar(start_state, goal_state, heuristic_func, successors_func,
          obstacles_noisy, obstacle_speeds, rect_obstacles, waypoints):
    """
    Global A* that must touch every waypoint (bitmask) before reaching goal.
    Not used by the live RRT+A* simulation - kept for standalone testing.
    """
    tolerance = 1
    open_list = []
    closed_set = set()
    g_score = {}

    n_wp = len(waypoints)
    start_key = (start_state, 0)
    start_node = Node(state=start_key, g=0, h=heuristic_func(start_state, goal_state))
    heapq.heappush(open_list, (start_node.f(), id(start_node), start_node))
    g_score[start_key] = start_node.g

    while open_list:
        _, _, current_node = heapq.heappop(open_list)
        state, mask = current_node.state
        all_visited = (mask == (1 << n_wp) - 1)
        at_goal = heuristic_func(state, goal_state) < tolerance

        if all_visited and at_goal:
            path = []
            while current_node:
                path.append(current_node.state[0])
                current_node = current_node.parent
            return path[::-1]

        closed_set.add(current_node.state)

        for successor_state, cost in successors_func(state, bounds=(-50, 50, -50, 50), step=1.0):
            neighbor_state = tuple(successor_state)
            new_mask = mask
            for i, wp in enumerate(waypoints):
                if heuristic_func(neighbor_state, wp) < tolerance:
                    new_mask |= (1 << i)

            new_key = (neighbor_state, new_mask)
            if new_key in closed_set:
                continue
            if not is_collision_free_rect(neighbor_state, rect_obstacles):
                continue

            tentative_g = g_score[current_node.state] + cost
            if (new_key not in g_score) or (tentative_g < g_score[new_key]):
                g_score[new_key] = tentative_g
                full_mask = (1 << n_wp) - 1
                if new_mask != full_mask:
                    remaining = [heuristic_func(neighbor_state, wp)
                                 for i, wp in enumerate(waypoints) if not (new_mask & (1 << i))]
                    h = min(remaining) if remaining else 0
                else:
                    h = heuristic_func(neighbor_state, goal_state)

                successor_node = Node(state=new_key, parent=current_node, g=tentative_g, h=h)
                heapq.heappush(open_list, (successor_node.f(), id(successor_node), successor_node))

    return None


# def astar_local(start_state, goal_state, heuristic_func, successors_func,
#                  obstacles_noisy, obstacle_speeds, rect_obstacles, bounds, step,
#                  back_cost=0.0, side_cost=0.0, neighborhood=1):
#     """Short-horizon A* used every simulation frame to step the robot."""
#     tolerance = 0.5
#     open_list = []
#     closed_set = set()
#     g_score = {}

#     start_node = Node(state=start_state, g=0, h=heuristic_func(start_state, goal_state))
#     heapq.heappush(open_list, (start_node.f(), id(start_node), start_node))
#     g_score[start_state] = 0

#     while open_list:
#         _, _, current_node = heapq.heappop(open_list)
#         state = current_node.state

#         if heuristic_func(state, goal_state) < tolerance:
#             path = []
#             while current_node:
#                 path.append(current_node.state)
#                 current_node = current_node.parent
#             return path[::-1]

#         closed_set.add(state)

#         # Direction we arrived at this node from - used for the momentum penalty.
#         if current_node.parent is not None:
#             incoming_dir = np.array(state) - np.array(current_node.parent.state)
#         else:
#             incoming_dir = None

#         for successor_state, cost in successors_func(state, bounds, step,
#                                                      incoming_dir=incoming_dir,
#                                                      back_cost=back_cost,
#                                                      side_cost=side_cost,
#                                                      neighborhood=neighborhood):
#             neighbor_state = tuple(successor_state)
#             if neighbor_state in closed_set:
#                 continue
#             if not is_collision_free(neighbor_state, obstacles_noisy, obstacle_speeds):
#                 continue
#             if not is_collision_free_rect(neighbor_state, rect_obstacles):
#                 continue

#             tentative_g = g_score[state] + cost
#             if (neighbor_state not in g_score) or (tentative_g < g_score[neighbor_state]):
#                 g_score[neighbor_state] = tentative_g
#                 h = heuristic_func(neighbor_state, goal_state)
#                 successor_node = Node(state=neighbor_state, parent=current_node, g=tentative_g, h=h)
#                 heapq.heappush(open_list, (successor_node.f(), id(successor_node), successor_node))

#     return None

# def astar_local(start_state, goal_state, heuristic_func, successors_func,
#                  obstacles_noisy, obstacle_speeds, rect_obstacles, bounds, step,
#                  back_cost=0.0, side_cost=0.0, neighborhood=1, F=None):
#     """Short-horizon A* used every simulation frame to step the robot."""
#     tolerance = 0.5
 
#     # Same two lines RRTPlanner.plan_path() opens with: get both ends out of
#     # collision before searching. Skipped when F is not supplied (F=None),
#     # so older call sites keep working unchanged.
#     if F is not None:
#         start_state = push_out_of_collision(start_state, rect_obstacles, obstacles_noisy,
#                                             obstacle_speeds, F, step)
#         goal_state = push_out_of_collision(goal_state, rect_obstacles, obstacles_noisy,
#                                            obstacle_speeds, F, step)
#         # A pushed point can land outside the search box; widen the box so the
#         # grid still covers both ends (successors() drops out-of-bounds cells).
#         x_min, x_max, y_min, y_max = bounds
#         xs = (x_min, x_max, start_state[0], goal_state[0])
#         ys = (y_min, y_max, start_state[1], goal_state[1])
#         bounds = (min(xs) - step, max(xs) + step, min(ys) - step, max(ys) + step)
 
#     open_list = []
#     closed_set = set()
#     g_score = {}
 
#     start_node = Node(state=start_state, g=0, h=heuristic_func(start_state, goal_state))
#     heapq.heappush(open_list, (start_node.f(), id(start_node), start_node))
#     g_score[start_state] = 0
 
#     while open_list:
#         _, _, current_node = heapq.heappop(open_list)
#         state = current_node.state
 
#         if heuristic_func(state, goal_state) < tolerance:
#             path = []
#             while current_node:
#                 path.append(current_node.state)
#                 current_node = current_node.parent
#             return path[::-1]
 
#         closed_set.add(state)
 
#         # Direction we arrived at this node from - used for the momentum penalty.
#         if current_node.parent is not None:
#             incoming_dir = np.array(state) - np.array(current_node.parent.state)
#         else:
#             incoming_dir = None
 
#         for successor_state, cost in successors_func(state, bounds, step,
#                                                      incoming_dir=incoming_dir,
#                                                      back_cost=back_cost,
#                                                      side_cost=side_cost,
#                                                      neighborhood=neighborhood):
#             neighbor_state = tuple(successor_state)
#             if neighbor_state in closed_set:
#                 continue
#             if not is_collision_free(neighbor_state, obstacles_noisy, obstacle_speeds):
#                 continue
#             if not is_collision_free_rect(neighbor_state, rect_obstacles):
#                 continue
 
#             tentative_g = g_score[state] + cost
#             if (neighbor_state not in g_score) or (tentative_g < g_score[neighbor_state]):
#                 g_score[neighbor_state] = tentative_g
#                 h = heuristic_func(neighbor_state, goal_state)
#                 successor_node = Node(state=neighbor_state, parent=current_node, g=tentative_g, h=h)
#                 heapq.heappush(open_list, (successor_node.f(), id(successor_node), successor_node))
 
#     return None

def astar_local(start_state, goal_state, heuristic_func, successors_func,
                 obstacles_noisy, obstacle_speeds, rect_obstacles, bounds, step,
                 back_cost=0.0, side_cost=0.0, neighborhood=1, F=None,
                 robot_theta_deg=None):
    """Short-horizon A* used every simulation frame to step the robot."""
    tolerance = 0.5
 
    # Same two lines RRTPlanner.plan_path() opens with: get both ends out of
    # collision before searching. Skipped when F is not supplied (F=None),
    # so older call sites keep working unchanged.
    if F is not None:
        start_state = push_out_of_collision(start_state, rect_obstacles, obstacles_noisy,
                                            obstacle_speeds, F, step,
                                            robot_theta_deg=robot_theta_deg)
        if start_state is None:
            print("A*: start could not be made collision-free.")
            return None
        goal_state = push_out_of_collision(goal_state, rect_obstacles, obstacles_noisy,
                                           obstacle_speeds, F, step,
                                           robot_theta_deg=robot_theta_deg)
        if goal_state is None:
            print("A*: local goal is blocked. Waiting for next frame.")
            return None
        # A pushed point can land outside the search box; widen the box so the
        # grid still covers both ends (successors() drops out-of-bounds cells).
        x_min, x_max, y_min, y_max = bounds
        xs = (x_min, x_max, start_state[0], goal_state[0])
        ys = (y_min, y_max, start_state[1], goal_state[1])
        bounds = (min(xs) - step, max(xs) + step, min(ys) - step, max(ys) + step)


    open_list = []
    closed_set = set()
    g_score = {}
 
    start_node = Node(state=start_state, g=0, h=heuristic_func(start_state, goal_state))
    heapq.heappush(open_list, (start_node.f(), id(start_node), start_node))
    g_score[start_state] = 0
 
    while open_list:
        _, _, current_node = heapq.heappop(open_list)
        state = current_node.state
 
        if heuristic_func(state, goal_state) < tolerance:
            path = []
            while current_node:
                path.append(current_node.state)
                current_node = current_node.parent
            return path[::-1]
 
        closed_set.add(state)
 
        # Direction we arrived at this node from - used for the momentum penalty.
        if current_node.parent is not None:
            incoming_dir = np.array(state) - np.array(current_node.parent.state)
        else:
            incoming_dir = None
 
        for successor_state, cost in successors_func(state, bounds, step,
                                                     incoming_dir=incoming_dir,
                                                     back_cost=back_cost,
                                                     side_cost=side_cost,
                                                     neighborhood=neighborhood):
            neighbor_state = tuple(successor_state)

            if neighbor_state in closed_set:
                continue

            if not is_edge_collision_free(
                state,
                neighbor_state,
                obstacles_noisy,
                obstacle_speeds,
                rect_obstacles,
                robot_theta_deg
            ):
                continue
 
            tentative_g = g_score[state] + cost
            if (neighbor_state not in g_score) or (tentative_g < g_score[neighbor_state]):
                g_score[neighbor_state] = tentative_g
                h = heuristic_func(neighbor_state, goal_state)
                successor_node = Node(state=neighbor_state, parent=current_node, g=tentative_g, h=h)
                heapq.heappush(open_list, (successor_node.f(), id(successor_node), successor_node))
 
    return None