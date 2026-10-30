"""
forces.py
=========
Artificial Potential Field (APF) forces and the small helpers that go with
them (polyline projection, waypoint bookkeeping, animation reset).

Every function here used to exist as three near-identical copies (one in
APF_Astar.py, one in APF5.py, one in APF_RRT_Astar.py), each with its own
re-typed obstacle-size block. This is now the one and only copy; the
size/scenario data comes from scenario_config, and the ellipse math comes
from geometry_utils.
"""

import numpy as np

import scenario_config as cfg
from geometry_utils import (
    calculateDistance, computeRectangleCircumcircle,
    ellipse_dims, ellipse_signed_distance,
)


def _robot_dims(robot_theta_deg):
    """
    The robot's own ellipse, as the (a_r, b_r, theta_r) triple that
    ellipse_signed_distance() expects.
 
    robot_theta_deg = None means "treat the robot as a point", which reproduces
    the behaviour from before the robot had a body. Pass the robot's heading
    (degrees, from its direction of travel) to use its real footprint.
    """
    if robot_theta_deg is None:
        return 0.0, 0.0, 0.0
    return cfg.ROBOT_A, cfg.ROBOT_B, robot_theta_deg


def _ellipse_dims_now(obstacle_speeds):
    """Shorthand: current (a, b, theta) arrays for the active scenario."""
    return ellipse_dims(
        obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
        cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
    )


# ===========================================================================
# Animation reset / waypoint bookkeeping
# ===========================================================================

def init(path_line_rrt, path_line_astar, robot_dot_rrt, robot_dot_astar,
         true_scatter, noisy_scatter, goal_dot):
    """FuncAnimation init_func: clears all artists before frame 0."""
    path_line_rrt.set_data([], [])
    robot_dot_rrt.set_data([], [])
    path_line_astar.set_data([], [])
    robot_dot_astar.set_data([], [])
    true_scatter.set_offsets(np.empty((0, 2)))
    noisy_scatter.set_offsets(np.empty((0, 2)))
    return path_line_rrt, path_line_astar, robot_dot_rrt, robot_dot_astar, true_scatter, noisy_scatter, goal_dot


def remove_visited_waypoints(waypoints, visited_goals, tol=1.0):
    """Drops waypoints that are within `tol` of an already-visited goal."""
    if visited_goals is None or len(visited_goals) == 0:
        return waypoints
    visited = np.array(visited_goals)
    keep_mask = np.ones(len(waypoints), dtype=bool)
    for i, wp in enumerate(waypoints):
        dists = np.linalg.norm(visited - wp, axis=1)
        if np.min(dists) < tol:
            keep_mask[i] = False
    return waypoints[keep_mask]


def extract_polyline(full_geometric_path, waypoints):
    """Reduces the full TSP geometric path down to start + stations + goal."""
    polyline = [full_geometric_path[0], full_geometric_path[0]]
    for p in full_geometric_path:
        for wp in waypoints:
            if np.array_equal(p, wp):
                polyline.append(p)
    polyline.append(full_geometric_path[-1])
    return np.array(polyline)


# ===========================================================================
# Global-path tracking (pulls the robot back onto the TSP polyline)
# ===========================================================================

def closest_point_and_tangent_on_polyline(q, full_geometric_path, q_goal, flag=1):
    """
    Finds the closest point on the global path to `q`, and the unit tangent
    direction of that segment (oriented toward `q_goal` if flag == 1).
    """
    P = np.array(full_geometric_path)
    best_d = float("inf")
    best_p = None
    best_t_hat = None

    for i in range(len(P) - 1):
        A, B = P[i], P[i + 1]
        AB = B - A
        AQ = q - A
        AB2 = np.linalg.norm(AB) ** 2
        if AB2 < 1e-12:
            continue

        t_clamped = max(0.0, min(1.0, float(np.dot(AQ, AB) / AB2)))
        p = A + t_clamped * AB
        d = calculateDistance(q, p)

        if d < best_d:
            best_d = d
            best_p = p
            best_t_hat = AB / np.linalg.norm(AB)

    if best_p is None:  # degenerate path fallback
        best_p = P[0].copy()
        best_t_hat = np.array([1.0, 0.0])

    if q_goal is not None and flag == 1:
        to_goal = q_goal - q
        if np.dot(best_t_hat, to_goal) < 0:
            best_t_hat = -best_t_hat

    return best_p, best_t_hat


def pull_tangent_force(q, p, t_hat):
    # In Van-Ramp these were 3.5 / 15.0: there the global path was recomputed
    # every frame, so there was no need to stick tightly to the path. Here the path
    # is fixed (TSP/PSO output), so the OLD values are back.
    k_pull, k_tan = cfg.K_PULL, cfg. K_TAN      # Van-Ramp: k_pull=3.5, k_tan=15.0
    return -k_pull * (q - p) + k_tan * t_hat


# ===========================================================================
# APF forces
# ===========================================================================

def attractive_force(q, q_goal):
    k_att = cfg. K_ATT                    # Van-Ramp: 100.0 (same)
    return -k_att * (q - q_goal) / np.linalg.norm(q - q_goal)


# def repulsive_force(q, obstacles_noisy, obstacle_speeds):
#     a_arr, b_arr, _ = _ellipse_dims_now(obstacle_speeds)
#     d0 = 10.0                         # Van-Ramp: D0_HUMAN = 10.0 (same)

#     F_rep_total = np.array([0.0, 0.0])
#     for i, obs in enumerate(obstacles_noisy):
#         dE = ellipse_signed_distance(q, obs, a_arr[i], b_arr[i])
#         if dE < d0:
#             # Van-Ramp: F_HUMAN_FAR=0.04, F_HUMAN_NEAR=400.0,
#             #           HUMAN_NEAR_THRESHOLD=0.5 -> all three are the same
#             F_mag = 0.04 if dE >= 0.5 else 400.0
#             grad_Dq = (q - obs) / np.linalg.norm(q - obs)
#             F_rep_total = F_rep_total + F_mag * grad_Dq
#     return F_rep_total

# def repulsive_force(q, obstacles_noisy, obstacle_speeds):
#     a_arr, b_arr, th_arr = _ellipse_dims_now(obstacle_speeds)
#     d0 = cfg.D0_HUMAN
 
#     F_rep_total = np.array([0.0, 0.0])
#     for i, obs in enumerate(obstacles_noisy):
#         dE = ellipse_signed_distance(q, obs, a_arr[i], b_arr[i], th_arr[i])
#         if dE < d0:
#             F_mag = (cfg.F_HUMAN_FAR if dE >= cfg.HUMAN_NEAR_THRESHOLD
#                      else cfg.F_HUMAN_NEAR)
#             grad_Dq = (q - obs) / np.linalg.norm(q - obs)
#             F_rep_total = F_rep_total + F_mag * grad_Dq
#     return F_rep_total

def repulsive_force(q, obstacles_noisy, obstacle_speeds, robot_theta_deg=None, t_hat=None):
    """
    Push away from the humans (elliptical obstacles).
 
    `robot_theta_deg`: the robot's heading. Given, the distances below are
    measured from the robot's own BODY rather than from its centre, so it is
    pushed away a little earlier. None -> point robot (old behaviour).
    """
    a_arr, b_arr, th_arr = _ellipse_dims_now(obstacle_speeds)
    a_r, b_r, th_r = _robot_dims(robot_theta_deg)
    d0 = cfg.D0_HUMAN
 
    F_rep_total = np.array([0.0, 0.0])
    for i, obs in enumerate(obstacles_noisy):
        dE = ellipse_signed_distance(q, obs, a_arr[i], b_arr[i], th_arr[i],
                                     a_r, b_r, th_r)
        if dE < d0:
            F_mag = (cfg.F_HUMAN_FAR if dE >= cfg.HUMAN_NEAR_THRESHOLD
                     else cfg.F_HUMAN_NEAR)
            radial = (q - obs) / np.linalg.norm(q - obs)

            k = getattr(cfg, "HUMAN_VORTEX_K", 0.0)
            if t_hat is not None and k > 0.0:
                # Tangential direction: the radial direction rotated by 90 degrees. There
                # are two sides; we pick the one facing the same way as the path tangent,
                # i.e., the one that keeps the robot moving FORWARD along the route.
                perp = np.array([-radial[1], radial[0]])
                if np.dot(perp, t_hat) < 0:
                    perp = -perp
                direction = (1.0 - k) * radial + k * perp
                n = np.linalg.norm(direction)
                direction = direction / n if n > 1e-9 else radial
            else:
                direction = radial

            F_rep_total = F_rep_total + F_mag * direction
    return F_rep_total


# --- OLD VERSION (circumcircle) - kept for reference --------------------------
# It reduced each rectangle to the CIRCLE enclosing it. The vehicles in this scenario
# are long and thin ([-40,-30,12,3] -> radius ~6.2 m, while its short side is 1.5 m),
# so the circle covered far more than the actual body: the robot was pushed away before
# reaching the vehicle, and the gap between two vehicles was falsely closed. Also, when q
# got very close to the centre, dE -> 0 and 1/dE^2 blew up.
#
# def repulsive_force_rectangles(q, rect_obstacles):
#     k_rep_rectangle, d0 = 50.0, 20.0
#     F_rep_total_rectangle = np.array([0.0, 0.0])
#     for obs in rect_obstacles:
#         center, radius = computeRectangleCircumcircle(obs)
#         center = np.array(center)
#         dE = np.linalg.norm(q - center) - radius
#         if dE < d0:
#             F_mag = k_rep_rectangle * (1 / dE - 1 / d0) * (1 / dE ** 2)
#             grad_Dq = (q - center) / (dE + 1e-12)
#             F_rep_total_rectangle = F_rep_total_rectangle + F_mag * grad_Dq
#     return F_rep_total_rectangle


def _rect_signed_distance_dir(q, rect, buffer, mode="nearest_edge"):
    """
    Signed distance from `q` to the edge of `rect` grown by `buffer`, plus the
    outward push direction.

      dE > 0  -> q is OUTSIDE the (grown) rectangle
      dE <= 0 -> q is INSIDE it

    mode="nearest_edge": push straight out through the closest edge. Correct
        for long thin obstacles - a robot beside a truck gets pushed sideways,
        not diagonally toward the truck's far end.
    mode="center":       push away from the rectangle's centre (the Van-Ramp
        variant; can trap the robot laterally against a long edge).
    """
    x, y, w, h = rect
    x_min, x_max = x - buffer, x + w + buffer
    y_min, y_max = y - buffer, y + h + buffer
    cx, cy = x + w / 2.0, y + h / 2.0  # centre is unaffected by the buffer

    dx = max(x_min - q[0], 0.0, q[0] - x_max)
    dy = max(y_min - q[1], 0.0, q[1] - y_max)
    outside = np.hypot(dx, dy)

    if outside > 0:
        dE = outside
    else:
        d_left = q[0] - x_min
        d_right = x_max - q[0]
        d_bottom = q[1] - y_min
        d_top = y_max - q[1]
        dE = -min(d_left, d_right, d_bottom, d_top)

    if mode == "center":
        diff = q - np.array([cx, cy])
        norm = np.linalg.norm(diff)
        return dE, (diff / norm if norm > 1e-9 else np.array([1.0, 0.0]))

    # --- nearest_edge ---
    if outside > 0:
        # direction from the closest point ON the box toward q
        nearest = np.array([min(max(q[0], x_min), x_max),
                            min(max(q[1], y_min), y_max)])
        diff = q - nearest
        norm = np.linalg.norm(diff)
        return dE, (diff / norm if norm > 1e-9 else np.array([1.0, 0.0]))

    # inside: straight out through whichever edge is closest
    d_left = q[0] - x_min
    d_right = x_max - q[0]
    d_bottom = q[1] - y_min
    d_top = y_max - q[1]
    dmin = min(d_left, d_right, d_bottom, d_top)
    if dmin == d_left:
        return dE, np.array([-1.0, 0.0])
    if dmin == d_right:
        return dE, np.array([1.0, 0.0])
    if dmin == d_bottom:
        return dE, np.array([0.0, -1.0])
    return dE, np.array([0.0, 1.0])


# def repulsive_force_rectangles(q, rect_obstacles):
#     """
#     Push away from the rectangles (vehicles), using the TRUE distance to the
#     nearest edge instead of the circumscribed-circle approximation.

#     The buffer is applied INSIDE this function (cfg.BUFFER), so callers always
#     pass the real rect_obstacles - the robot is pushed back before it even
#     enters the buffer zone.

#       - outside the grown box (dE > 0): the classic 1/dE^2 law.
#       - inside it (dE <= 0): a large constant, cfg.F_REP_RECT_INSIDE.
#     """
#     k_rep_rectangle, d0 = cfg.K_REP_RECT, cfg.D0_RECT
#     mode = getattr(cfg, "RECT_FORCE_DIR", "nearest_edge")

#     F_rep_total_rectangle = np.array([0.0, 0.0])
#     for obs in rect_obstacles:
#         dE, direction = _rect_signed_distance_dir(q, obs, buffer=cfg.BUFFER, mode=mode)
#         if dE <= 0:
#             F_rep_total_rectangle = F_rep_total_rectangle + cfg.F_REP_RECT_INSIDE * direction
#         elif dE < d0:
#             F_mag = k_rep_rectangle * (1 / dE - 1 / d0) * (1 / dE ** 2)
#             F_rep_total_rectangle = F_rep_total_rectangle + F_mag * direction
#     return F_rep_total_rectangle


def repulsive_force_rectangles(q, rect_obstacles):
    """
    Push away from the rectangles (vehicles), using the TRUE distance to the
    nearest edge instead of the circumscribed-circle approximation.
 
    The buffer is applied INSIDE this function, so callers always pass the real
    rect_obstacles - the robot is pushed back before it even enters the buffer
    zone.
 
      - outside the grown box (dE > 0): the classic 1/dE^2 law.
      - inside it (dE <= 0): a large constant, cfg.F_REP_RECT_INSIDE.
 
    The buffer is cfg.BUFFER + cfg.ROBOT_A: the safety margin PLUS the robot's
    own radius, so distances are measured from the robot's BODY instead of its
    centre. cfg.BUFFER therefore keeps its original meaning - "the robot's body
    stays at least BUFFER metres clear of the vehicle" - now that the robot has
    a body. ROBOT_A (the larger semi-axis) is the worst case, so this is safe
    whichever way the robot is pointing.

    The buffer here is cfg.ROBOT_A alone (or cfg.BUFFER when the robot is a
    point): the zero line sits exactly where the robot's BODY would touch the
    vehicle. cfg.BUFFER is deliberately NOT added on top - it is the global
    path's corner offset and must stay OUTSIDE this zero line. Otherwise the
    path pulls the robot into the constant-500 region and it stalls at every
    corner, which is what used to happen.
    """
    k_rep_rectangle, d0 = cfg.K_REP_RECT, cfg.D0_RECT
    mode = getattr(cfg, "RECT_FORCE_DIR", "nearest_edge")
    #buffer = cfg.BUFFER + cfg.ROBOT_A/2
    #buffer =  cfg.ROBOT_A
    buffer = cfg.ROBOT_A if not cfg.ROBOT_IS_POINT else cfg.BUFFER/4

 
    F_rep_total_rectangle = np.array([0.0, 0.0])
    for obs in rect_obstacles:
        dE, direction = _rect_signed_distance_dir(q, obs, buffer=buffer, mode=mode)
        if dE <= 0:
            F_rep_total_rectangle = F_rep_total_rectangle + cfg.F_REP_RECT_INSIDE * direction
        elif dE < d0:
            F_mag = k_rep_rectangle * (1 / dE - 1 / d0) * (1 / dE ** 2)
            F_rep_total_rectangle = F_rep_total_rectangle + F_mag * direction
    return F_rep_total_rectangle


# def potential(q, q_goal, obstacles_noisy, obstacle_speeds):
#     k_att, k_rep, d0 = 10.0, 10.0, 10.0   # Van-Ramp: same
#     a_arr, b_arr, _ = _ellipse_dims_now(obstacle_speeds)

#     U_att = 0.5 * k_att * np.linalg.norm(q - q_goal) ** 2
#     U_rep_total = 0.0
#     for i, obs in enumerate(obstacles_noisy):
#         dE = max(ellipse_signed_distance(q, obs, a_arr[i], b_arr[i]), 1e-6)
#         if dE < d0:
#             U_rep_total += 0.5 * k_rep * (1 / dE - 1 / d0) ** 2
#     return U_att + U_rep_total


 
# def potential(q, q_goal, obstacles_noisy, obstacle_speeds):
#     k_att, k_rep, d0 = cfg.POT_K_ATT, cfg.POT_K_REP, cfg.D0_HUMAN
#     a_arr, b_arr, th_arr = _ellipse_dims_now(obstacle_speeds)
 
#     U_att = 0.5 * k_att * np.linalg.norm(q - q_goal) ** 2
#     U_rep_total = 0.0
#     for i, obs in enumerate(obstacles_noisy):
#         dE = max(ellipse_signed_distance(q, obs, a_arr[i], b_arr[i], th_arr[i]), 1e-6)
#         if dE < d0:
#             U_rep_total += 0.5 * k_rep * (1 / dE - 1 / d0) ** 2
#     return U_att + U_rep_total

def potential(q, q_goal, obstacles_noisy, obstacle_speeds, robot_theta_deg=None):
    k_att, k_rep, d0 = cfg.POT_K_ATT, cfg.POT_K_REP, cfg.D0_HUMAN
    a_arr, b_arr, th_arr = _ellipse_dims_now(obstacle_speeds)
    a_r, b_r, th_r = _robot_dims(robot_theta_deg)
 
    U_att = 0.5 * k_att * np.linalg.norm(q - q_goal) ** 2
    U_rep_total = 0.0
    for i, obs in enumerate(obstacles_noisy):
        dE = max(ellipse_signed_distance(q, obs, a_arr[i], b_arr[i], th_arr[i],
                                         a_r, b_r, th_r), 1e-6)
        if dE < d0:
            U_rep_total += 0.5 * k_rep * (1 / dE - 1 / d0) ** 2
    return U_att + U_rep_total


# def total_force(q, q_goal, obstacles_noisy, obstacle_speeds, rect_obstacles):
#     return (attractive_force(q, q_goal)
#             + repulsive_force(q, obstacles_noisy, obstacle_speeds)
#             + repulsive_force_rectangles(q, rect_obstacles))

def total_force(q, q_goal, obstacles_noisy, obstacle_speeds, rect_obstacles,
                robot_theta_deg=None, t_hat=None):
    return (attractive_force(q, q_goal)
            + repulsive_force(q, obstacles_noisy, obstacle_speeds, robot_theta_deg, t_hat)
            + repulsive_force_rectangles(q, rect_obstacles))

# ===========================================================================
# Obstacle motion model
# ===========================================================================

def apply_stochastic_maneuver(speeds, maneuver_prob=0.25, magnitude_sigma=0.05, turn_sigma=0.02):
    """
    Adds small continuous jitter, slight directional drift, and occasional
    large maneuvers to a set of 2D velocities. Used for both the elliptical
    obstacles (maneuver_prob=0.25) and the rectangles (maneuver_prob=0.5).
    """
    new_speeds = speeds.copy()
    for i in range(len(new_speeds)):
        vx, vy = new_speeds[i]
        vmag = np.sqrt(vx ** 2 + vy ** 2)

        scale = np.clip(np.random.normal(1, magnitude_sigma), 0.85, 1.15)
        vmag = np.clip(vmag * scale, cfg.VMAG_MIN, cfg.VMAG_MAX)

        theta = np.arctan2(vy, vx) + np.random.normal(0, turn_sigma)
        if np.random.rand() < maneuver_prob:
            theta += np.random.uniform(-np.pi / 2, np.pi / 2)

        new_speeds[i] = [vmag * np.cos(theta), vmag * np.sin(theta)]
    return new_speeds


def apply_stochastic_maneuver_rectangles(rectangle_speeds, maneuver_prob=0.5,
                                          magnitude_sigma=0.05, turn_sigma=0.02):
    return apply_stochastic_maneuver(rectangle_speeds, maneuver_prob, magnitude_sigma, turn_sigma)



def resample_speed_magnitudes(speeds, vmin, vmax):
    """
    Redraw each obstacle's speed MAGNITUDE uniformly from [vmin, vmax],
    keeping its current direction.
 
    Called every HUMAN_SPEED_RESAMPLE_PERIOD frames, so the magnitude is
    piecewise constant: a human walks at one speed for two seconds, then
    picks a new one. Drawing every frame instead would be white noise -
    it averages out over the frame rate (dt = 0.01 s), so the trajectory
    would look identical to a constant mean speed while the ellipse just
    flickers.
    """
    speeds = np.asarray(speeds, dtype=float)
    mag = np.linalg.norm(speeds, axis=1)
    new_mag = np.random.uniform(vmin, vmax, size=len(speeds))
 
    out = speeds.copy()
    ok = mag > 1e-9
    out[ok] = speeds[ok] * (new_mag[ok] / mag[ok])[:, None]
    if np.any(~ok):  # a stopped obstacle has no direction - pick one at random
        ang = np.random.uniform(0, 2 * np.pi, size=int((~ok).sum()))
        out[~ok] = np.stack([np.cos(ang), np.sin(ang)], axis=1) * new_mag[~ok][:, None]
    return out
 
 

# ===========================================================================
# Collision reporting (for scoring, not for planning)
# ===========================================================================

# def is_collision_check(q, obstacles_noisy, obstacle_speeds):
#     """Returns (num_ellipses_hit, [indices]) for the given position."""
#     a_arr, b_arr, _ = _ellipse_dims_now(obstacle_speeds)
#     hits = []
#     for i, obs in enumerate(obstacles_noisy):
#         if ellipse_signed_distance(q, obs, a_arr[i], b_arr[i]) < 0:
#             hits.append(i)
#     return len(hits), hits

# def is_collision_check(q, obstacles_noisy, obstacle_speeds):
#     """Returns (num_ellipses_hit, [indices]) for the given position."""
#     a_arr, b_arr, th_arr = _ellipse_dims_now(obstacle_speeds)
#     hits = []
#     for i, obs in enumerate(obstacles_noisy):
#         if ellipse_signed_distance(q, obs, a_arr[i], b_arr[i], th_arr[i]) < 0:
#             hits.append(i)
#     return len(hits), hits

def is_collision_check(q, obstacles_noisy, obstacle_speeds, robot_theta_deg=None):
    """
    Returns (num_ellipses_hit, [indices]) for the given position.
 
    This is what feeds the reported collision counter, so `robot_theta_deg`
    matters: given, a collision is counted when the robot's BODY overlaps a
    human, not merely when its centre does.
    """
    a_arr, b_arr, th_arr = _ellipse_dims_now(obstacle_speeds)
    a_r, b_r, th_r = _robot_dims(robot_theta_deg)
    hits = []
    for i, obs in enumerate(obstacles_noisy):
        if ellipse_signed_distance(q, obs, a_arr[i], b_arr[i], th_arr[i],
                                   a_r, b_r, th_r) < 0:
            hits.append(i)
    return len(hits), hits
 