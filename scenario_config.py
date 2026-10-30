"""
scenario_config.py
===================
SINGLE SOURCE: simplified single-truck scenario, at the scale of the OLD 30x30
map. Changing this file = changing the scenario.

Map: a single rectangular obstacle ("truck"), NO waypoints/stations.
The global path (start->goal) is recomputed at every simulation step from
the robot's current position (no TSP/PSO, single-segment corner routing).

Dynamic obstacles: 4 "humans" (ellipses). Each human has TWO centres:
the true one and one corrupted by MoCap noise (noisy).

All numerical values are restored to their versions in the OLD ~100-unit / 30x30 map
(force coefficients, ellipse sizes, d0 values, step sizes) - as
requested.
"""

# The robot was turned into an ellipse, and the buffer of the extended rectangles was widened (buffer + robot_a).
# Since the rectangle repulsive force starts at robot_a, the robot can enter the extended rectangle. 
# The RRT and A* parameters were made equal.
import numpy as np


# ===========================================================================
# 1) MAP LIMITS (Van-Ramp: for plotting and the A* bounds)
# ===========================================================================
CAGE_XLIM = (-50, 50)
CAGE_YLIM = (-50, 50)


# ===========================================================================
# 2) TWO VANS + START / GOAL
# ===========================================================================
TRUCK1 = [-20.0, -2.0, 30.0, 12.0]    # y:  -2 ..  10
TRUCK2 = [-20.0, -22.0, 30.0, 12.0]   # y: -22 .. -10
RECT_OBSTACLES = [TRUCK1, TRUCK2]

Q_START = np.array([-15.0, -5.0])     # in the corridor between the two vans
Q_GOAL_FINAL = np.array([15.0, 5.0])  # on the right, level with the upper van
# With this combination the straight line CROSSES the van -> corner routing is triggered.

V_ROBOT = 30.0
SIGMA = 0.1  # 10 cm position uncertainty on the noisy obstacle readings


# ===========================================================================
# 3) STATIC ENVIRONMENT (rectangular obstacles + waypoints/stations)
#    Identical across all scenarios in the original code, so it lives here
#    once instead of being redefined in every APF_*.py file.
# ===========================================================================
ROBOT_IS_POINT = False      # True -> point robot, False -> elliptical body

ROBOT_A = 1.0  # semi-axis along the direction of motion (m) #2.0
ROBOT_B = 0.5  # semi-axis perpendicular to it (m) #1.0
#BUFFER = 1.0 + ROBOT_A  # safety margin of the rectangles (m) - module level, because
               # repulsive_force_rectangles() also reads this value.
               # A point robot has no body padding: BUFFER must be a pure safety margin.
_ROBOT_PAD = 0.0 if ROBOT_IS_POINT else ROBOT_A
BUFFER = 1.0 + _ROBOT_PAD
EPS = 0.001    # micro-shrinking for eps_expanded_rects


def init_environment():
    """Two vans + their expanded (buffered) versions. NO waypoints."""
    expanded_rects = [[x - BUFFER, y - BUFFER, w + 2 * BUFFER, h + 2 * BUFFER]
                      for x, y, w, h in RECT_OBSTACLES]
    eps_expanded_rects = [[x + EPS, y + EPS, w - 2 * EPS, h - 2 * EPS]
                          for x, y, w, h in expanded_rects]
    return RECT_OBSTACLES, expanded_rects, eps_expanded_rects


RECT_OBSTACLES, EXPANDED_RECTS, EPS_EXPANDED_RECTS = init_environment()
RECTANGLE_SPEEDS = np.zeros((len(RECT_OBSTACLES), 2))


# ===========================================================================
# 3) HUMANS (4 dynamic elliptical obstacles)
# ===========================================================================
# 4 humans spread ALONG the start(-15,-5) -> corner(11,-3) -> goal(15,0) line.
# Since the truck's expanded box extends down to y=-3, I placed the humans on the
# lower leg of the route (in the y<-3 band) and on the right leg after the corner.
# HUMANS_TRUE_DEFAULT = np.array([
#     [-7.0, -4.3],
#     [ 1.0, -5.9],
#     [ 8.0, -6.4],
#     [13.0, -1.4],
# ])

# # Speeds (consistent with the old *80-scaled speed logic, medium speed)
# HUMAN_SPEEDS_DEFAULT = np.array([
#     [-0.1,  0.1],
#     [ 0.2,  0.1],
#     [-0.2,  0.2],
#     [ 0.1, -0.1],
# ]) * 80

# HUMANS_TRUE_DEFAULT = np.array([
#     [-12.0, -6.0],
#     [ -9.0, -4.0],
#     [ -6.0, -5.5],
#     [ -3.0, -3.5],
#     [  0.0, -5.0],
#     [  3.0, -3.2],
#     [  6.0, -4.8],
#     [  9.0, -3.0],
#     [ 11.5, -1.5],
#     [ 13.0, -0.5],
#     [  7.5,  -5.0],
#     [ 15.0,  3.5],
#     [-22.0, -15.0],
#     [-10.0, -25.0]
# ])

# # Speeds (consistent with the old *80-scaled speed logic). Must have the SAME LENGTH as HUMANS.
# HUMAN_SPEEDS_DEFAULT = np.array([
#     [-0.1,  0.1],
#     [ 0.2,  0.1],
#     [-0.2,  0.2],
#     [ 0.1, -0.1],
#     [-0.1,  0.1],
#     [ 0.2,  0.1],
#     [-0.2,  0.2],
#     [ 0.1, -0.1],
#     [-0.15, 0.1],
#     [ 0.1,  0.15],
#     [-0.2, -0.1],
#     [ 0.15, 0.2],
#     [-0.2, -0.1],
#     [ 0.15, 0.2]
# ]) * 80

# ===========================================================================
# 3) HUMAN (1 elliptical obstacle swinging back and forth ON the GLOBAL PATH)
# ===========================================================================
# The swing axis is NOT written by hand - it is DERIVED from the first segment of the global path.
# In the previous version _A/_B were written by hand and belonged to the route with BUFFER=1.0;
# when ROBOT_IS_POINT=False was set, the route shifted but the axis stayed where it was,
# and the human started passing 0.9 m beside the path.
from tsp_planner import direct_corner_path as _dcp

_path0 = _dcp(Q_START, Q_GOAL_FINAL, RECT_OBSTACLES, EXPANDED_RECTS, EPS_EXPANDED_RECTS)
if _path0 is None or len(_path0) < 3:
    raise ValueError("Global path could not be computed - cannot set up the swing axis.")

_A = np.asarray(_path0[1], dtype=float)    # start of the robot
_B = np.asarray(_path0[2], dtype=float)    # first actual corner
_seg_dir = (_B - _A) / np.linalg.norm(_B - _A)
_mid = (_A + _B) / 2.0

HUMAN_WALK_SPEED = 24.5    #8.0# constant walking speed along the swing
SWING_HALF = 10.0          # goes back and forth +/- this many metres from the middle
SWING_A = _mid - _seg_dir * SWING_HALF     # rear end
SWING_B = _mid + _seg_dir * SWING_HALF     # front end
HUMAN_SWING_MODE = True

# The human starts exactly at the MIDDLE of the segment - not a hand-written number.
HUMANS_TRUE_DEFAULT = _mid.reshape(1, 2).copy()

HUMAN_SPEEDS_DEFAULT = np.array([_seg_dir * HUMAN_WALK_SPEED])

_SIZES = np.ones(len(HUMANS_TRUE_DEFAULT))   # per-person size factor
_OBSTACLES_TRUE_DEFAULT = HUMANS_TRUE_DEFAULT.astype(float)
_OBSTACLE_SPEEDS_DEFAULT = HUMAN_SPEEDS_DEFAULT.astype(float)

# ===========================================================================
# 3) HUMANS (4 freely walking dynamic elliptical obstacles)
# ===========================================================================
# Swing mode OFF: the humans walk freely with apply_stochastic_maneuver, and
# the speed magnitude is resampled within [VMAG_MIN, VMAG_MAX] according to
# HUMAN_SPEED_MODE. The ellipse sizes therefore grow and shrink with speed -
# the same behaviour as in the station-based scenario.
#
# Positions: spread ALONG the start -> first corner line. Since the expanded
# boxes of the vans extend down to y=-3, they stand on the lower leg of the route
# (in the y < -3 band) and on the right leg after the corner.
# HUMAN_SWING_MODE = False

# HUMANS_TRUE_DEFAULT = np.array([
#     [-7.0, -4.3],
#     [ 1.0, -5.9],
#     [ 8.0, -6.4],
#     [13.0, -1.4],
# ])

# # Speeds (old *80-scaled logic). vmag: 11.3 / 17.9 / 22.6 / 11.3
# HUMAN_SPEEDS_DEFAULT = np.array([
#     [-0.1,  0.1],
#     [ 0.2,  0.1],
#     [-0.2,  0.2],
#     [ 0.1, -0.1],
# ]) * 80

# # Per-person size factor: ELLIPSE_A_BASE = ELLIPSE_A0 * _SIZES
# # If they were all 1.0, the four humans would have the same size.
# _SIZES = np.array([1.2, 0.8, 1.5, 1.0])

# _OBSTACLES_TRUE_DEFAULT = HUMANS_TRUE_DEFAULT.astype(float)
# _OBSTACLE_SPEEDS_DEFAULT = HUMAN_SPEEDS_DEFAULT.astype(float)

# Ellipse shape parameters (same for every scenario)
# ELLIPSE_A0 = 2.0     # base major axis (along velocity direction)
# ELLIPSE_B0 = 1.0     # base minor axis (perpendicular to velocity)
# ELLIPSE_ALPHA = 0.2  # major-axis growth with speed
# ELLIPSE_BETA = 0.1   # minor-axis growth with speed
# ELLIPSE_A_MAX = 3.0 
# ELLIPSE_B_MAX = 1.5 

ELLIPSE_A0 = 0.5     # base major axis (along velocity direction)
ELLIPSE_B0 = 0.4     # base minor axis (perpendicular to velocity)
# ELLIPSE_ALPHA = 0.2  # major-axis growth with speed
# ELLIPSE_BETA = 0.1  # minor-axis growth with speed
ELLIPSE_ALPHA = 0.1   # station-based repo and earlier van-ramp: 0.2
ELLIPSE_BETA = 0.05   # station-based repo and earlier van-ramp: 0.1
ELLIPSE_A_MAX = 3.0 
ELLIPSE_B_MAX = 1.5 

ELLIPSE_A_BASE = ELLIPSE_A0 * _SIZES
ELLIPSE_B_BASE = ELLIPSE_B0 * _SIZES

VMAG_MIN = 5.0
VMAG_MAX = 24.5

HUMAN_SPEED_MODE = "resample" #off/resample
HUMAN_SPEED_RESAMPLE_PERIOD = 200    # 1 second

# ===========================================================================
# 5) RECTANGLE (VEHICLE) REPULSIVE FORCE
#    These numbers used to be hard-coded inside forces.repulsive_force_rectangles().
#    Since the force is now computed from the TRUE edge distance instead of the
#    circumcircle, the constant applied "while inside" also lives here.
# ===========================================================================
K_REP_RECT = 50.0          # former k_rep_rectangle (unchanged)
D0_RECT = 20               # former d0 (unchanged)
F_REP_RECT_INSIDE = 500.0  # constant push if the robot enters the (buffered) rectangle

# Push DIRECTION. It sets only the direction, not the magnitude. Both versions live in
# forces.py; this line selects which one is used - change it whenever you like:
#
#   "center"       -> outward from the rectangle CENTRE. This is what we used in Van-Ramp.
#   "nearest_edge" -> perpendicular to the NEAREST EDGE, outward. For long, thin vehicles
#                     (like the 12x3 trucks in this scenario) the centre direction
#                     deviates strongly from the edge normal and can drag the robot
#                     sideways along the long edge; this option instead moves it
#                     away from the edge perpendicularly.
RECT_FORCE_DIR = "center"           # <- to change: "nearest_edge"

# Distance at which human centres are kept from the edge of the TRUE rectangle,
# so that humans do not walk into vehicles (applied every frame by push_point_out_of_rect).
# 0.0 -> only the CENTRE is kept outside; the ellipse body may overlap the vehicle.
# ELLIPSE_A_MAX -> the ellipse BODY cannot enter either. Since 3 m is larger than the 1 m BUFFER,
# humans cannot enter the expanded box either.
# NOTE: the initial coordinates of 9 humans were moved outside this band (see the
# "#N: previously ..." comments above); otherwise they would be thrown out of place at frame 0.
HUMAN_RECT_CLEARANCE = 1.0 #ELLIPSE_A_MAX   # =3.0, same as in Van-Ramp
HUMAN_RECT_PUSH_MARGIN = 0.3      # Van-Ramp: 0.3 (same)

N_MC = 1  # default number of Monte Carlo runs for the *_MCsim entry points


# ===========================================================================
# 7) APF FORCE CONSTANTS
#    These used to be inline in the functions in forces.py.
#    The Van-Ramp counterparts are given in the comments: only K_PULL and K_TAN differ, because
#    there the global path was recomputed every frame and there was no need to stick
#    tightly to the path. Here the path is fixed (TSP/PSO output).
# ===========================================================================
K_ATT = 100.0                # attractive force (toward the goal)  | Van-Ramp: 100.0
K_PULL = 15.0                # pull back toward the global path    | Van-Ramp: 3.5
K_TAN = 90.0        #60      # push along the global path tangent  | Van-Ramp: 15.0

D0_HUMAN = 10.0              # distance at which human repulsion starts   | Van-Ramp: 10.0
HUMAN_NEAR_THRESHOLD = 0.5   # dE that separates near from far            | Van-Ramp: 0.5
F_HUMAN_FAR = 0.04           # dE >= threshold -> repulsion magnitude      | Van-Ramp: 0.04
F_HUMAN_NEAR = 400.0         # dE <  threshold -> repulsion magnitude      | Van-Ramp: 400.0

# For forces.potential(). This function is currently NOT called from ANYWHERE -
# a leftover from the old code: a helper that computes the scalar value of the potential field.
# Its values are the same as in the old repo (10.0 / 10.0), and were the same in Van-Ramp too.
POT_K_ATT = 10.0
POT_K_REP = 10.0


# ===========================================================================
# 8) TIME + TOLERANCES
# ===========================================================================
DT = 0.01                    # simulation time step (s)       | Van-Ramp: 0.01
GOAL_TOLERANCE = 1.0         # a station/goal counts as "reached" within this distance
SUBGOAL_TOLERANCE = 1.5   # move on to the next one within this distance of an intermediate corner

# ===========================================================================
# 9) LOCAL PLANNER PARAMETERS (RRT / A*)
# ===========================================================================
RRT_STEP_SIZE = 0.3        # Van-Ramp: 0.3
RRT_MAX_ITERATIONS = 2000    # Van-Ramp: 2000
RRT_LOCAL_LOOKAHEAD = 1.0    #0.5# look-ahead distance in front of the robot (RRT side)

# --- local A* tuning ------------------------------------------------------
# The lookahead / box / step values are unchanged from the original code.
# What is new is the momentum-based direction cost and the wider neighbourhood.
ASTAR_LOCAL_LOOKAHEAD = 1.0  #1.0  # old L_astar           | Van-Ramp: 1.0
ASTAR_LOCAL_HALF_BOX = 5.0    # old q +/- 5           | Van-Ramp: 5.0 (same)
ASTAR_LOCAL_STEP = 0.3     #0.5   # old step              | Van-Ramp: 0.3
ASTAR_BACK_COST = 100.0       # backward-turn penalty | Van-Ramp: 100.0 (same)
ASTAR_SIDE_COST = 1.0         # sideways-turn penalty | Van-Ramp: 1.0 (same)
ASTAR_NEIGHBORHOOD = 2        # 1 = 8, 2 = 24 neighbours | Van-Ramp: 2 (same)




# ===========================================================================
# 6) VALIDATION: no human / start / goal / waypoint may lie INSIDE a solid
#    rectangle. So that a wrong scenario does not run silently, the module
#    raises an error immediately when it is imported.
# ===========================================================================
def _validate_no_overlap():
    from geometry_utils import point_in_rect

    for i, h in enumerate(_OBSTACLES_TRUE_DEFAULT):
        for rect in RECT_OBSTACLES:
            if point_in_rect(h, rect):
                raise ValueError(
                    f"Ellipse obstacle #{i} = {h.tolist()} is INSIDE rectangle {rect}. "
                    f"A human cannot be placed inside a solid obstacle."
                )

    # At the start, no human may be inside the clearance band - otherwise
    # push_point_out_of_rect would throw it out of place at frame 0.
    c = HUMAN_RECT_CLEARANCE
    if c > 0:
        for i, h in enumerate(_OBSTACLES_TRUE_DEFAULT):
            for x, y, w, hh in RECT_OBSTACLES:
                if (x - c <= h[0] <= x + w + c) and (y - c <= h[1] <= y + hh + c):
                    raise ValueError(
                        f"Ellipse obstacle #{i} = {h.tolist()} is within "
                        f"HUMAN_RECT_CLEARANCE ({c} m) of rectangle {[x, y, w, hh]}. "
                        f"Move the initial position outside the band."
                    )

    for name, pt in [("Q_START", Q_START), ("Q_GOAL_FINAL", Q_GOAL_FINAL)]:
        for rect in RECT_OBSTACLES:
            if point_in_rect(pt, rect):
                raise ValueError(f"{name} = {pt.tolist()} is INSIDE rectangle {rect}.")


_validate_no_overlap()


def new_scenario_state():
    """
    Fresh, independent copies of everything that the simulation mutates
    frame-by-frame (obstacle positions, noisy readings, ...).

    Call this once per simulation run instead of reusing shared module-level
    arrays, so consecutive Monte-Carlo runs don't leak state into each other.
    """
    obstacles_true = _OBSTACLES_TRUE_DEFAULT.copy()
    obstacle_speeds = _OBSTACLE_SPEEDS_DEFAULT.copy()
    obstacles_noisy = obstacles_true + np.random.normal(0, SIGMA, obstacles_true.shape)

    return {
        "obstacles_true": obstacles_true,
        "obstacle_speeds": obstacle_speeds,
        "obstacles_noisy": obstacles_noisy,
        "rect_obstacles": [row[:] for row in RECT_OBSTACLES],
        "expanded_rects": [row[:] for row in EXPANDED_RECTS],
        "eps_expanded_rects": [row[:] for row in EPS_EXPANDED_RECTS],
        "rectangle_speeds": RECTANGLE_SPEEDS.copy(),
    }

HUMAN_SEPARATION_FACTOR = 1.15
HUMAN_SEPARATION_STRENGTH = 0.5


# Vortex term: when the direction of human repulsion is purely RADIAL (straight away
# from the human) and the human is directly ahead, the total force points backward and the robot
# backs away. This coefficient sets how much of the push direction is TANGENTIAL - i.e.,
# "slide past" instead of "move away".
#   0.0 -> old behaviour (purely radial, backing away)
#   0.8 -> the robot curves around the human
#   1.0 -> pure sliding, no moving away at all
HUMAN_VORTEX_K = 0.8 #0.8