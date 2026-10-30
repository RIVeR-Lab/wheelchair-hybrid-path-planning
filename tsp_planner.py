"""
tsp_planner.py
==============
Global waypoint-ordering planner:
  1. bestPath(): for every pair of nodes (start, waypoints, goal), find the
     shortest *rectangle-avoiding* route by hugging rectangle corners
     (gotoCorner3 / check_rectHit).
  2. PSO_TSP(): given the pairwise weight matrix from (1), find the best
     visiting ORDER of all waypoints (classic TSP), solved with a small
     particle-swarm optimizer.
  3. build_full_geometric_path(): stitches the per-pair corner routes from
     (1) together, in the order found by (2), into one polyline.

This is a straight move of TSP_main.py into the new module layout - the
algorithm itself is unchanged. The only difference is that the generic
geometry helpers (line_mb, point_in_rect, computeRectangleCircumcircle,
calculateDistance) now come from geometry_utils.py instead of being
redefined here (they used to be duplicated again in damla_Astar.py and
rrt_planner_main.py).
"""

import random
import numpy as np

from geometry_utils import (
    rectangle_corners_center,
    line_mb,
    computeRectangleCircumcircle,
    point_to_line_distance,
    point_in_rect,
    calculateDistance,
)


# ===========================================================================
# CORNER ROUTING (shortest rectangle-avoiding path between two fixed points)
# ===========================================================================

def check_rectHit(line_store, rect_obstacles, expanded_rects):
    """Checks whether a line intersects with any rectangle."""
    line_store_hit = {}
    p1 = np.array(line_store["p1"])
    p2 = np.array(line_store["p2"])
    p2_goal = np.array(line_store["p2_goal"])
    eq = line_store["equation"]

    true_hit_rects = []
    for rect, erect in zip(rect_obstacles, expanded_rects):
        eps = 0.015
        center, radius = computeRectangleCircumcircle(rect)
        d = point_to_line_distance(eq, center)
        if d >= radius + eps:
            continue

        hit_this_rect = False
        for t in np.linspace(0, 1, 50, endpoint=False)[1:]:
            p = p2 + t * (p2_goal - p2)
            if point_in_rect(p, erect):
                hit_this_rect = True
                break
        if hit_this_rect:
            true_hit_rects.append(rect)

    if len(true_hit_rects) > 0:
        line_store_hit = {
            "p1_before": line_store["p1_before"],
            "p1": p1, "p2": p2, "p2_goal": p2_goal,
            "hit_rects": true_hit_rects,
            "weight": line_store["weight"],
            "equation": eq,
        }
    else:
        line_store_hit = {
            "p1_before": line_store["p1_before"],
            "p1": p1, "p2": p2, "p2_goal": p2_goal,
            "hit_rects": 0,
            "weight": line_store["weight"],
            "equation": eq,
        }
    return line_store_hit


def gotoCorner3(visited, myblue_line, goal, rect_obstacles, expanded_rects, eps_expanded_rects):
    """Recursively routes around rectangle corners until the goal is reached."""
    myblue_line = check_rectHit(myblue_line, rect_obstacles, expanded_rects)
    valid_lines2 = []
    p1 = myblue_line["p1"]
    p2 = myblue_line["p2"]
    p2_goal = myblue_line["p2_goal"]
    p1_before = myblue_line["p1_before"]
    hit_rects = myblue_line["hit_rects"]

    if hit_rects == 0:
        entry = {
            "p1_before": np.vstack([p1_before, p2, p2_goal]),
            "p1": p2, "p2": p2_goal, "p2_goal": p2_goal,
            "hit_rects": hit_rects,
            "equation": line_mb(p2, p2_goal),
            "weight": myblue_line["weight"] + calculateDistance(p2, p2_goal),
        }
        valid_lines2.append(entry)
        goal.append(entry)
        return valid_lines2, goal

    if len(hit_rects) == 1:
        chosen_rect = hit_rects[0]
    else:
        dmin = float("inf")
        chosen_rect = None
        for rect in hit_rects:
            c = np.array(rectangle_corners_center(rect)[4])
            d = np.linalg.norm(c - p2)
            if d < dmin:
                dmin = d
                chosen_rect = rect

    idx = rect_obstacles.index(chosen_rect)
    chosen_expanded = expanded_rects[idx]
    chosen_expanded2 = eps_expanded_rects[idx]
    corners = rectangle_corners_center(chosen_expanded)[:-1]  # drop the center

    candidate_lines = []
    for corner in corners:
        candidate_lines.append({
            "p1": np.array(p2),
            "p2": np.array(corner),
            "p2_goal": p2_goal,
            "hit_rects": hit_rects,
            "weight": myblue_line["weight"] + calculateDistance(p2, corner),
            "p1_before": np.vstack([np.array(myblue_line["p1_before"]), np.array(p2)]),
            "equation": line_mb(corner, p2_goal),
        })

    for line in candidate_lines:
        p1_line = np.array(line["p1"])
        p2_line = np.array(line["p2"])
        enters_expanded = False
        for t in np.linspace(0, 1, 50, endpoint=False)[1:]:
            p = p1_line + t * (p2_line - p1_line)
            if point_in_rect(p, chosen_expanded2):
                enters_expanded = True
                break
        if not enters_expanded:
            valid_lines2.append(line)

    valid_lines2 = [line for line in valid_lines2
                    if not any(np.allclose(line["p2"], v) for v in visited)]

    visited_brother = visited.copy()
    valid_lines3 = []
    for line in valid_lines2:
        visited_brother.append(line["p2"])
        dummy_validlines3 = gotoCorner3(visited_brother, line, goal, rect_obstacles, expanded_rects, eps_expanded_rects)
        if dummy_validlines3:
            valid_lines3.append(dummy_validlines3[0])

    return valid_lines3, goal


def bestPath(waypoints, q, q_goal, rect_obstacles, expanded_rects, eps_expanded_rects):
    """
    Builds the full pairwise "shortest rectangle-avoiding route" matrix
    between start, every waypoint, and the final goal.
    """
    nodes = [tuple(q)]
    nodes.extend(tuple(w) for w in waypoints)
    nodes.append(tuple(q_goal))
    N = len(nodes)

    traveller_sm = np.empty((N, N))
    route_sm = np.empty((N, N), dtype=object)

    for i, p1 in enumerate(nodes):
        for j, p2 in enumerate(nodes):
            if i == j:
                continue

            eq = line_mb(p1, p2)
            line_store = {
                "p1": p1, "p2": p1, "equation": eq,
                "p1_before": p1, "weight": 0, "p2_goal": p2, "hit_rects": 0,
            }

            goal = []
            visited = [line_store["p2"]]
            gotoCorner3(visited, line_store, goal, rect_obstacles, expanded_rects, eps_expanded_rects)

            weight_list = [item["weight"] for item in goal]
            min_weight = min(weight_list)
            traveller_sm[i, j] = min_weight

            best_item = next(item for item in goal if item["weight"] == min_weight)
            route_sm[i, j] = best_item["p1_before"]

    return traveller_sm, route_sm


# ===========================================================================
# WAYPOINT ORDERING (TSP solved with a small particle-swarm optimizer)
# ===========================================================================

def build_tsp_indices(q, q_goal, waypoints):
    nodes = [tuple(q)]
    nodes.extend(tuple(w) for w in waypoints)
    nodes.append(tuple(q_goal))
    N = len(nodes)
    START = 0
    END = N - 1
    WAYPOINTS = [i for i in range(N) if i not in (START, END)]
    return N, START, END, WAYPOINTS, nodes


def random_path(START, END, WAYPOINTS):
    mid = WAYPOINTS[:]
    random.shuffle(mid)
    return [START] + mid + [END]


def fitness(path, traveller_sm):
    return sum(traveller_sm[a, b] for a, b in zip(path[:-1], path[1:]))


def get_swaps(p1, p2):
    swaps = []
    temp = p1[:]
    for i in range(1, len(p1) - 1):
        if temp[i] != p2[i]:
            j = temp.index(p2[i])
            swaps.append((i, j))
            temp[i], temp[j] = temp[j], temp[i]
    return swaps


def apply_swaps(path, swaps, prob=0.5):
    new = path[:]
    for i, j in swaps:
        if random.random() < prob:
            new[i], new[j] = new[j], new[i]
    return new


def PSO_TSP(traveller_sm, START, END, WAYPOINTS, n_particles=30, n_iter=200, w=0.4, c1=1.5, c2=1.5):
    particles = [random_path(START, END, WAYPOINTS) for _ in range(n_particles)]

    pbest = particles[:]
    pbest_cost = [fitness(p, traveller_sm) for p in particles]

    gbest_idx = int(np.argmin(pbest_cost))
    gbest = pbest[gbest_idx][:]
    gbest_cost = pbest_cost[gbest_idx]

    velocities = [[] for _ in range(n_particles)]

    for _ in range(n_iter):
        for i in range(n_particles):
            v_inertia = velocities[i]
            v_pbest = get_swaps(particles[i], pbest[i])
            v_gbest = get_swaps(particles[i], gbest)

            new_velocity = []
            new_velocity += [s for s in v_inertia if random.random() < w]
            new_velocity += [s for s in v_pbest if random.random() < c1]
            new_velocity += [s for s in v_gbest if random.random() < c2]
            velocities[i] = new_velocity

            new_path = apply_swaps(particles[i], new_velocity, prob=1.0)
            particles[i] = new_path

            cost = fitness(new_path, traveller_sm)
            if cost < pbest_cost[i]:
                pbest[i] = new_path
                pbest_cost[i] = cost
                if cost < gbest_cost:
                    gbest = new_path
                    gbest_cost = cost

    return gbest, gbest_cost


def build_full_geometric_path(best_path, route_sm):
    """Reconstructs the full geometric path from the PSO's node-order output."""
    full_geometric_path = []
    for a1, b1 in zip(best_path[:-1], best_path[1:]):
        segment = route_sm[a1, b1]
        if segment is None or len(segment) == 0:
            continue
        if len(full_geometric_path) == 0:
            full_geometric_path.extend(segment)
        else:
            full_geometric_path.extend(segment[2:])  # skip the repeated point
    return np.array(full_geometric_path)

# ===========================================================================
# NO-WAYPOINT SHORTCUT: direct start -> goal corner-wrap
#
# The Van-Ramp scenario has no stations, so there is nothing to order: only
# start -> goal. Building the whole NxN TSP matrix would be wasted work. This function
# calls the same corner-routing logic (gotoCorner3 / check_rectHit) for a single segment,
# so it is cheap enough to be called every simulation frame from the robot's LIVE
# position.
# ===========================================================================

def direct_corner_path(start, goal, rect_obstacles, expanded_rects, eps_expanded_rects):
    """
    Shortest rectangle-avoiding route directly from start to goal.

    Returns None if no valid route could be found this call (can happen when
    `start` lands almost exactly on a buffer-zone boundary - possible now that
    this is called every simulation frame from the robot's live, APF-driven
    position, unlike the one-shot waypoint version). Callers should fall back
    to the previous frame's path rather than crashing.
    """
    eq = line_mb(start, goal)
    line_store = {
        "p1": tuple(start), "p2": tuple(start), "equation": eq,
        "p1_before": tuple(start), "weight": 0, "p2_goal": tuple(goal), "hit_rects": 0,
    }
    goal_list = []
    visited = [line_store["p2"]]
    gotoCorner3(visited, line_store, goal_list, rect_obstacles, expanded_rects, eps_expanded_rects)
    if not goal_list:
        return None
    best = min(goal_list, key=lambda item: item["weight"])
    return np.array(best["p1_before"])