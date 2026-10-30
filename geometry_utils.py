"""
geometry_utils.py
==================
Generic 2D geometry helpers used by every planner in this project
(TSP, RRT, A*, APF force fields).

IMPORTANT: this file must never depend on a specific obstacle scenario.
If you find yourself adding "crowded" / "extra crowded" data here,
it belongs in scenario_config.py instead.

This module replaces ~8 near-identical copies of the same math that used
to be pasted into TSP_main.py, damla_Astar.py, rrt_planner_main.py and
APF_RRT_Astar.py (one copy per function, per file).
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# Basic point / distance helpers
# ---------------------------------------------------------------------------

def calculateDistance(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.linalg.norm(a - b)


# ---------------------------------------------------------------------------
# Rectangle helpers
# ---------------------------------------------------------------------------

def rectangle_corners_center(rect):
    """rect = [x, y, w, h]  ->  [bottom-left, bottom-right, top-right, top-left, center]"""
    x, y, w, h = rect
    return [
        (x, y),
        (x + w, y),
        (x + w, y + h),
        (x, y + h),
        (x + w / 2, y + h / 2),
    ]


def computeRectangleCircumcircle(rect):
    """Smallest circle that fully contains the rectangle."""
    corners = rectangle_corners_center(rect)
    center = corners[4]
    w, h = rect[2], rect[3]
    radius = math.sqrt((w / 2) ** 2 + (h / 2) ** 2)
    return center, radius


def point_in_rect(pt, rect):
    X, Y = pt[0], pt[1]
    x, y, w, h = rect
    return (x <= X <= x + w) and (y <= Y <= y + h)


def compute_expanded_rects(rect_obstacles, buffer=1.0):
    """
    rect_obstacles: (N,4) array-like [x, y, w, h]
    buffer: safety margin (meters)
    """
    rect_obstacles = np.array(rect_obstacles, dtype=float)
    expanded = np.zeros_like(rect_obstacles)
    expanded[:, 0] = rect_obstacles[:, 0] - buffer
    expanded[:, 1] = rect_obstacles[:, 1] - buffer
    expanded[:, 2] = rect_obstacles[:, 2] + 2 * buffer
    expanded[:, 3] = rect_obstacles[:, 3] + 2 * buffer
    return expanded


# ---------------------------------------------------------------------------
# Line-equation helpers (used by the TSP corner-routing logic)
# ---------------------------------------------------------------------------

def line_mb(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
    if x2 == x1:
        return ("vertical", float(round(x1, 2)))       # x = x1
    if y2 == y1:
        return ("horizontal", float(round(y1, 2)))      # y = y1
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return ("normal", float(round(m, 2)), float(round(b, 2)))  # y = m x + b


def eq_to_abc(eq):
    # eq: ('normal', m, b) or ('vertical', x0) or ('horizontal', y0)
    typ = eq[0]
    if typ == "normal":
        m, b = eq[1], eq[2]
        return (m, -1.0, -b)
    if typ == "vertical":
        x0 = eq[1]
        return (1.0, 0.0, x0)
    if typ == "horizontal":
        y0 = eq[1]
        return (0.0, 1.0, y0)
    raise ValueError(f"Unknown equation type: {eq}")


def point_to_line_distance(eq, p):
    a, b, c = eq_to_abc(eq)
    c = -c
    x0, y0 = p
    return abs(a * x0 + b * y0 + c) / math.sqrt(a * a + b * b)


# ---------------------------------------------------------------------------
# Elliptical (dynamic) obstacle geometry
#
# This is THE function that used to be re-typed, sizes-array-and-all,
# inside: repulsive_force(), potential(), is_collision_check() (APF_Astar /
# APF5 / APF_RRT_Astar - once each), is_collision_free() (damla_Astar) and
# RRTPlanner._is_collision_free() (rrt_planner_main). Six copies -> one.
# ---------------------------------------------------------------------------

def ellipse_dims(obstacle_speeds, a_base, b_base, alpha, beta, a_max, b_max):
    """
    Given the current obstacle speeds and the scenario's static base sizes,
    return per-obstacle (a, b, theta_deg): semi-major axis, semi-minor axis
    and orientation. Faster obstacles get a longer "safety teardrop" in
    their direction of travel, clamped to (a_max, b_max).
    """
    obstacle_speeds = np.asarray(obstacle_speeds, dtype=float)
    vx = obstacle_speeds[:, 0]
    vy = obstacle_speeds[:, 1]
    vmag = np.sqrt(vx ** 2 + vy ** 2)
    theta = np.degrees(np.arctan2(vy, vx))

    a = np.minimum(a_base + alpha * vmag, a_max)
    b = np.minimum(b_base + beta * vmag, b_max)
    return a, b, theta


# def ellipse_signed_distance(point_xy, obstacle_xy, a_i, b_i):
#     """
#     Distance of `point_xy` from the boundary of one elliptical obstacle,
#     in the obstacle's own scaled coordinates.

#       dE < 0  -> point is INSIDE the ellipse (collision)
#       dE == 0 -> point is exactly on the boundary
#       dE > 0  -> point is outside
#     """
#     eps = 1e-12
#     qx = (point_xy[0] - obstacle_xy[0]) / (a_i + eps)
#     qy = (point_xy[1] - obstacle_xy[1]) / (b_i + eps)
#     return math.sqrt(qx ** 2 + qy ** 2) - 1.0

# def ellipse_signed_distance(point_xy, obstacle_xy, a_i, b_i, theta_deg=0.0):
#     eps = 1e-12
#     dx = point_xy[0] - obstacle_xy[0]
#     dy = point_xy[1] - obstacle_xy[1]

#     c = math.cos(math.radians(theta_deg))      # <-- new
#     s = math.sin(math.radians(theta_deg))      # <-- new
#     dxr =  dx * c + dy * s                     # <-- new
#     dyr = -dx * s + dy * c                     # <-- new

#     qx = dxr / (a_i + eps)
#     qy = dyr / (b_i + eps)
#     return math.sqrt(qx**2 + qy**2) - 1.0

# def point_in_any_ellipse(point_xy, obstacles_xy, obstacle_speeds,
#                           a_base, b_base, alpha, beta, a_max, b_max):
#     """Returns (collided: bool, colliding_indices: list[int])."""
#     a_arr, b_arr, _ = ellipse_dims(obstacle_speeds, a_base, b_base, alpha, beta, a_max, b_max)
#     hits = []
#     for i, obs in enumerate(obstacles_xy):
#         if ellipse_signed_distance(point_xy, obs, a_arr[i], b_arr[i]) < 0:
#             hits.append(i)
#     return len(hits) > 0, hits

def ellipse_radius_along(a, b, theta_deg, phi):
    """
    Boundary radius of an ellipse in world direction `phi` (radians).
 
    From the ellipse equation with the ray x = r*cos(psi), y = r*sin(psi):
 
        r(psi) = 1 / sqrt( (cos(psi)/a)^2 + (sin(psi)/b)^2 )
 
    where psi = phi - theta is the direction measured from the ellipse's OWN
    long axis. r = a when the ray runs along the long axis, r = b when it is
    perpendicular. Because cos and sin are squared, the sign of psi does not
    matter - the ellipse is symmetric.
 
    All arguments broadcast, so this works elementwise on arrays.
    """
    psi = phi - np.radians(theta_deg)
    return 1.0 / np.sqrt((np.cos(psi) / a) ** 2 + (np.sin(psi) / b) ** 2)
 
def ellipse_signed_distance(point_xy, obstacle_xy, a_i, b_i, theta_deg=0.0,
                            a_r=0.0, b_r=0.0, theta_r_deg=0.0):
    """
    Signed distance between an obstacle ellipse and the ROBOT, measured along
    the line joining their centres.
 
      dE < 0  -> the two bodies overlap (collision)
      dE == 0 -> they touch exactly
      dE > 0  -> clear
 
    How it works. Two ellipses can only touch along the line joining their
    centres, so only their extent ALONG THAT LINE matters:
 
        d   = distance between the two centres
        phi = direction of that line (world frame)
        r_obs = obstacle's boundary radius in direction phi
        r_rob = robot's    boundary radius in direction phi
 
    They touch when d == r_obs + r_rob, so
 
        dE = d / (r_obs + r_rob) - 1
 
    The division (rather than a subtraction) keeps dE dimensionless and keeps
    the old thresholds meaningful: cfg.D0_HUMAN and cfg.HUMAN_NEAR_THRESHOLD
    are expressed on this ratio scale. Subtracting instead would give metres,
    which reads better but would need both constants retuned.
 
    Each radius uses its OWN body's orientation: r(psi) with psi = phi - theta,
    because the extent of an ellipse depends on the direction measured from
    its own long axis. `theta_deg` is the obstacle's heading, `theta_r_deg` the
    robot's.
 
    ROBOT AS A POINT: with a_r = 0 (the default) r_rob is 0 and this reduces to
    d / r_obs - 1, exactly what the function returned before the robot was
    given a body. Callers that do not pass the robot arguments are unchanged.
 
    NOTE: summing the two radial radii is exact for circles and an
    approximation for ellipses - two ellipses can clear along the centre line
    yet still overlap slightly elsewhere. The robot is nearly round
    (0.5 x 0.4), so the error here is millimetric. The same criterion is used
    in separate_ellipses(), so the whole project stays consistent.
    """
    dx = point_xy[0] - obstacle_xy[0]
    dy = point_xy[1] - obstacle_xy[1]
 
    d = math.hypot(dx, dy)
    if d < 1e-12:
        return -1.0            # dead centre: deepest possible overlap
 
    phi = math.atan2(dy, dx)
    r_obs = ellipse_radius_along(a_i, b_i, theta_deg, phi)
    r_rob = ellipse_radius_along(a_r, b_r, theta_r_deg, phi) if a_r > 0.0 else 0.0
 
    return d / (r_obs + r_rob) - 1.0


def point_in_any_ellipse(point_xy, obstacles_xy, obstacle_speeds,
                          a_base, b_base, alpha, beta, a_max, b_max):
    """Returns (collided: bool, colliding_indices: list[int])."""
    a_arr, b_arr, th_arr = ellipse_dims(obstacle_speeds, a_base, b_base, alpha, beta, a_max, b_max)
    hits = []
    for i, obs in enumerate(obstacles_xy):
        if ellipse_signed_distance(point_xy, obs, a_arr[i], b_arr[i], th_arr[i]) < 0:
            hits.append(i)
    return len(hits) > 0, hits


# ---------------------------------------------------------------------------
# Keeping dynamic (ellipse) obstacles out of the solid rectangles
#
# Humans walk with a random-maneuver model, so nothing stops them from
# strolling straight into a parked truck. This pushes such a point back out
# through the NEAREST edge.
# ---------------------------------------------------------------------------

def push_point_out_of_rect(point, rect, clearance, margin):
    """
    If `point` lies inside `rect` (grown by `clearance`), push it out through
    the nearest edge, `margin` beyond it. Otherwise return it unchanged.

    `clearance`: radius of the body sitting at `point`. Humans are ELLIPSES,
    not points, so keeping only the centre outside the box is not enough -
    passing the ellipse's (largest) radius as clearance keeps the ellipse
    BODY out of the rectangle too. Pass 0.0 to only keep the centre out.
    """
    x, y, w, h = rect
    x_min, x_max = x - clearance, x + w + clearance
    y_min, y_max = y - clearance, y + h + clearance
    px, py = point[0], point[1]

    if not (x_min <= px <= x_max and y_min <= py <= y_max):
        return point  # already outside the (grown) box

    d_left = px - x_min
    d_right = x_max - px
    d_bottom = py - y_min
    d_top = y_max - py
    dmin = min(d_left, d_right, d_bottom, d_top)

    if dmin == d_left:
        return np.array([x_min - margin, py])
    elif dmin == d_right:
        return np.array([x_max + margin, py])
    elif dmin == d_bottom:
        return np.array([px, y_min - margin])
    else:
        return np.array([px, y_max + margin])


# ---------------------------------------------------------------------------
# Keeping dynamic obstacles out of EACH OTHER
#
# Real people avoid one another without being told to. The random-manoeuvre
# motion model has no notion of other humans, so they walk straight through
# each other - this puts that behaviour back.
#
# The criterion is the ellipses' own geometry, so it needs no invented
# "body radius": for the direction joining two centres, each ellipse
# contributes its OWN boundary radius in that direction. Two people walking
# side by side may come close (narrow sides facing); two walking head-on
# separate earlier (long axes facing).
# ---------------------------------------------------------------------------
# def ellipse_radius_along(a, b, theta_deg, phi):
#     """
#     Boundary radius of an ellipse in world direction `phi` (radians).
 
#     From the ellipse equation with the ray x = r*cos(psi), y = r*sin(psi):
 
#         r(psi) = 1 / sqrt( (cos(psi)/a)^2 + (sin(psi)/b)^2 )
 
#     where psi = phi - theta is the direction measured from the ellipse's OWN
#     long axis. r = a when the ray runs along the long axis, r = b when it is
#     perpendicular. Because cos and sin are squared, the sign of psi does not
#     matter - the ellipse is symmetric.
 
#     All arguments broadcast, so this works elementwise on arrays.
#     """
#     psi = phi - np.radians(theta_deg)
#     return 1.0 / np.sqrt((np.cos(psi) / a) ** 2 + (np.sin(psi) / b) ** 2)
 
def separate_ellipses(points, a_arr, b_arr, theta_deg_arr, factor=1.15, strength=0.5):
    """
    Push apart any pair of elliptical obstacles that gets too close.
 
    For every pair, the required centre distance is
 
        d_start = factor * ( r_i(phi) + r_j(phi) )
 
    with phi the direction joining the two centres. `factor` = 1.0 means the
    push starts exactly when the two ellipses touch; > 1.0 adds a personal
    space, so they start giving way slightly before contact. The push grows
    linearly as they close in, and is exactly zero beyond d_start - distant
    obstacles contribute nothing, so no separate neighbour radius is needed.
 
    Each of the pair moves half the correction, in opposite directions along
    the line joining them. `strength` (0..1) is how much of that correction
    lands in one frame: 1.0 resolves it immediately (visibly jumpy), lower
    values spread it over a few frames.
 
    Because r() depends on speed and heading, the personal space is
    automatically larger for someone walking fast and narrower when they are
    approached from the side. Vectorised over all pairs.
    """
    P = np.asarray(points, dtype=float)
    n = len(P)
    if n < 2:
        return P
 
    a = np.asarray(a_arr, dtype=float)
    b = np.asarray(b_arr, dtype=float)
    th = np.asarray(theta_deg_arr, dtype=float)
 
    diff = P[:, None, :] - P[None, :, :]          # diff[i, j] = P_i - P_j
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)                # ignore self-pairs
    phi = np.arctan2(diff[:, :, 1], diff[:, :, 0])
 
    r_i = ellipse_radius_along(a[:, None], b[:, None], th[:, None], phi)
    r_j = ellipse_radius_along(a[None, :], b[None, :], th[None, :], phi)
 
    overlap = np.maximum(factor * (r_i + r_j) - dist, 0.0)
    if not np.any(overlap > 0):
        return P
 
    unit = diff / np.maximum(dist, 1e-9)[:, :, None]   # from j toward i
    correction = 0.5 * strength * (overlap[:, :, None] * unit).sum(axis=1)
    return P + correction