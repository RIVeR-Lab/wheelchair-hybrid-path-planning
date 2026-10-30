"""
scenario_config.py
===================
THIS is the only file you touch to switch between the "normal" /
"crowded" / "extra_crowded" test platforms.

Before this refactor, the same obstacle arrays (obstacles_true,
obstacle_speeds, sizes...) were copy-pasted - with slightly different
comment/uncomment states - into every single main_*.py / APF_*.py file
in the project. Change the scenario in one file, forget to change it in
another, and RRT ends up racing A* on two different maps without anyone
noticing.

Now every script imports its environment from here, so there is exactly
one switch:  -->  SCENARIO = "..."   below.
"""
# The robot was turned into an ellipse, and the buffer of the extended rectangles was widened (buffer + robot_a).
# Since the rectangle repulsive force starts at robot_a, the robot can enter the extended rectangle. 
# The RRT and A* parameters were made equal.
import numpy as np

# ===========================================================================
# 1) PICK THE SCENARIO
#    Options: "normal"  |  "crowded"  |  "extra_crowded"
#    (each one is a strict superset of the previous: extra_crowded =
#     crowded + more obstacles, crowded = normal + more obstacles)
# ===========================================================================
SCENARIO = "crowded"

_VALID_SCENARIOS = ("normal", "crowded", "extra_crowded")
if SCENARIO not in _VALID_SCENARIOS:
    raise ValueError(f"Unknown SCENARIO '{SCENARIO}', pick one of {_VALID_SCENARIOS}")


# ===========================================================================
# 2) START / GOAL / ROBOT
# ===========================================================================
Q_START = np.array([-40.0, -40.0])
Q_GOAL_FINAL = np.array([20.0, 10.0])
V_ROBOT = 30.0
SIGMA = 0.1  # 10 cm position uncertainty on the noisy obstacle readings


# ===========================================================================
# 3) STATIC ENVIRONMENT (rectangular obstacles + waypoints/stations)
#    Identical across all scenarios in the original code, so it lives here
#    once instead of being redefined in every APF_*.py file.
# ===========================================================================
ROBOT_IS_POINT = True      # True -> point robot, False -> elliptical body

ROBOT_A = 1.0  # semi-axis along the direction of motion (m) #2.0
ROBOT_B = 0.5  # semi-axis perpendicular to it (m) #1.0
#BUFFER = 1.0 + ROBOT_A  # safety margin of the rectangles (m) - module level, because
               # repulsive_force_rectangles() also reads this value.
               # A point robot has no body padding: BUFFER must be a pure safety margin.
_ROBOT_PAD = 0.0 if ROBOT_IS_POINT else ROBOT_A
BUFFER = 1.0 + _ROBOT_PAD
EPS = 0.001    # micro-shrinking for eps_expanded_rects


def init_environment():
    """Rectangular obstacles, their safety-buffered copies, and waypoints."""

    # x_min, y_min, width, height
    rect_obstacles = [
        [-40, -30, 12, 3],   # truck: narrow and long
        [20, -35, 6, 3],     # van / minibus
        [-45, 15, 10, 4],    # large vehicle
        [5, 25, 3, 2],       # bicycle / small vehicle
        [-6, -6.5, 12, 3],   # truck
        [-13.5, -23.0, 12, 6],
    ]

    expanded_rects = [[x - BUFFER, y - BUFFER, w + 2 * BUFFER, h + 2 * BUFFER]
                       for x, y, w, h in rect_obstacles]

    # Derived from expanded_rects (previously written by hand as "-1 + eps"
    # assuming buffer=1; it now adapts automatically if BUFFER changes).
    eps_expanded_rects = [[x + EPS, y + EPS, w - 2 * EPS, h - 2 * EPS]
                           for x, y, w, h in expanded_rects]

    waypoints = np.array([
        [-30, -35],
        [25, -40],
        [-48, 20],
        [7, 30],
        [15, -2],
        [0, 5],
        [-10, 0],
        [-20, -20],
    ])

    return rect_obstacles, expanded_rects, eps_expanded_rects, waypoints


def init_environment_waypoints():
    """Just the waypoints, e.g. for replanning mid-simulation."""
    return init_environment()[3]


RECT_OBSTACLES, EXPANDED_RECTS, EPS_EXPANDED_RECTS, WAYPOINTS = init_environment()

# The rectangles CAN move in the simulation (rectangle_speeds), but by
# default they are stationary - flip the * 0 below to * 1 (or your own
# scale) if you want moving rectangles again.
RECTANGLE_SPEEDS = np.array([
    [-0.1, 0.1], [-0.2, 0.2], [0.1, 0.2], [-0.2, -0.1], [0.1, -0.1], [-0.1, 0.1],
]) * 0


# ===========================================================================
# 4) ELLIPTICAL (DYNAMIC) OBSTACLES
#    Built up in layers: normal -> +crowded -> +extra_crowded.
#    Each layer below is IDENTICAL to the arrays that used to live inline
#    (with comment/uncomment) in computeTSP.py / main*.py / APF_*.py.
# ===========================================================================

# --- layer 0: "normal" (16 obstacles) --------------------------------------
_OBS_NORMAL = np.array([
    [-18.0, -10.0], [18, -20], [18, 8], [22, 26], [23, 15], [-23, 15], [5, 5],
    [-44, -34], [15, -10], [10, 5], [-30, 0], [-20, -20], [0, 0], [-35, 3],  # #7: previously [-40, -30]
    [-26, -34], [2, -10],                                                    # #14: previously [-26, -27]
])
_SPEEDS_NORMAL = np.array([
    [-0.1, 0.1], [-0.2, 0.2], [0.1, 0.2], [-0.2, -0.1], [0.1, -0.1], [-0.1, 0.1],
    [0.2, 0.1], [-0.1, 0.1], [-0.2, 0.1], [-0.2, 0.2], [-0.2, 0.2], [-0.2, 0.2],
    [-0.2, 0.2], [0.2, 0.1], [-0.1, 0.1], [-0.2, 0.1],
])
_SIZES_NORMAL = np.array([1.2, 1.5, 1.0, 1.3, 0.8, 1.6, 1.1, 1.0,
                           1.2, 1.8, 2.0, 1.8, 1.9, 1.4, 1.5, 1.8])

# --- layer 1: "crowded" adds 8 more obstacles (16 -> 24) -------------------
_OBS_CROWDED_ADD = np.array([
    [11, -12], [-3, 0], [-45, 0], [-23, -25], [8, 10], [-35, 10], [-21, -17], [21, -10],
    # ^ #17: previously [-3, -3]      ^ #19: previously [-25, -25]   ^ #21: previously [-35, 13]
])
_SPEEDS_CROWDED_ADD = np.array([
    [-0.1, 0.1], [-0.2, 0.2], [0.1, 0.2], [-0.2, -0.1], [0.1, -0.1], [-0.1, 0.1], [0.2, 0.1], [-0.1, 0.1],
])
_SIZES_CROWDED_ADD = np.array([1.2, 1.5, 1.0, 1.3, 0.8, 1.6, 1.1, 1.0])

# --- layer 2: "extra_crowded" adds 32 more obstacles (24 -> 56) ------------
_OBS_EXTRA_SCATTER = np.array([
    [-10, -5], [-12, 4], [-8, 8], [-6, -12], [-4, 15],
    [2, 12], [4, -11], [6, 18], [8, -15], [12, 6],        # #30: previously [4, -8]
    [-14, -12], [-16, 10], [-20, 5], [-22, -8], [-24, 12],  # #34: previously [-14, -14]
    [14, 14], [16, -6], [20, 2], [24, -12], [26, 8],
])
_OBS_CLUSTER_1 = np.array([
    [-22, -22], [-21, -19], [-19, -23], [-18, -21], [-23, -18], [-20, -24],
])
_OBS_CLUSTER_2 = np.array([
    [18, -42], [21, -41], [23, -41], [19, -41], [24, -39], [17, -40],
    # ^ #51: previously [21, -38]              ^ #53: previously [19, -37]
])
_OBS_EXTRA_ADD = np.vstack((_OBS_EXTRA_SCATTER, _OBS_CLUSTER_1, _OBS_CLUSTER_2))

_SPEEDS_EXTRA_SCATTER = np.array([
    [-0.1, 0.1], [-0.2, 0.2], [0.1, 0.2], [-0.2, -0.1], [0.1, -0.1],
    [-0.1, 0.1], [0.2, 0.1], [-0.1, 0.1], [-0.2, 0.1], [-0.2, 0.2],
    [0.1, -0.2], [-0.2, 0.1], [0.2, -0.1], [-0.1, -0.2], [0.1, 0.1],
    [-0.2, 0.2], [0.1, -0.1], [-0.1, 0.2], [0.2, -0.2], [-0.2, 0.1],
])
_SPEEDS_CLUSTER = np.array([
    [-0.1, 0.1], [-0.2, 0.2], [0.1, 0.2], [-0.2, -0.1], [0.1, -0.1], [-0.1, 0.1],
    [0.2, 0.1], [-0.1, 0.1], [-0.2, 0.1], [-0.2, 0.2], [0.1, -0.2], [-0.2, 0.1],
])
_SPEEDS_EXTRA_ADD = np.vstack((_SPEEDS_EXTRA_SCATTER, _SPEEDS_CLUSTER))

_SIZES_EXTRA_SCATTER = np.array([
    1.3, 1.7, 1.1, 1.4, 0.9, 1.6, 1.2, 1.0, 1.5, 1.8,
    2.0, 1.7, 1.3, 1.6, 1.2, 0.9, 1.4, 1.1, 1.9, 1.5,
])
_SIZES_CLUSTER = np.array([1.6, 1.4, 1.8, 1.5, 1.7, 1.3, 1.9, 1.5, 1.6, 1.8, 1.4, 1.7])
_SIZES_EXTRA_ADD = np.concatenate((_SIZES_EXTRA_SCATTER, _SIZES_CLUSTER))



def _build_scenario(scenario):
    """Stack the layers cumulatively depending on which scenario is picked."""
    obstacles = _OBS_NORMAL
    speeds = _SPEEDS_NORMAL
    sizes = _SIZES_NORMAL

    if scenario in ("crowded", "extra_crowded"):
        obstacles = np.vstack((obstacles, _OBS_CROWDED_ADD))
        speeds = np.vstack((speeds, _SPEEDS_CROWDED_ADD))
        sizes = np.concatenate((sizes, _SIZES_CROWDED_ADD))

    if scenario == "extra_crowded":
        obstacles = np.vstack((obstacles, _OBS_EXTRA_ADD))
        speeds = np.vstack((speeds, _SPEEDS_EXTRA_ADD))
        sizes = np.concatenate((sizes, _SIZES_EXTRA_ADD))

    return obstacles.astype(float), speeds.astype(float) * 80.0, sizes


_OBSTACLES_TRUE_DEFAULT, _OBSTACLE_SPEEDS_DEFAULT, _SIZES = _build_scenario(SCENARIO)

# Ellipse shape parameters (same for every scenario)
# ELLIPSE_A0 = 2.0     # base major axis (along velocity direction)
# ELLIPSE_B0 = 1.0     # base minor axis (perpendicular to velocity)
# ELLIPSE_ALPHA = 0.2  # major-axis growth with speed
# ELLIPSE_BETA = 0.1   # minor-axis growth with speed
# ELLIPSE_A_MAX = 3.0 
# ELLIPSE_B_MAX = 1.5 

ELLIPSE_A0 = 0.5     # base major axis (along velocity direction)
ELLIPSE_B0 = 0.4     # base minor axis (perpendicular to velocity)
ELLIPSE_ALPHA = 0.2  # major-axis growth with speed
ELLIPSE_BETA = 0.1  # minor-axis growth with speed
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
HUMAN_RECT_CLEARANCE = ELLIPSE_A_MAX   # =3.0, same as in Van-Ramp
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
REPLAN_PERIOD = 1000         # global replan with PSO every this many frames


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
# 10) PSO PARAMETERS (all of them are here)
#     There are two separate uses:
#     - OFFLINE: compute_tsp_path.py, runs once, heavy settings.
#     - REPLAN : simulation_update.py, runs every REPLAN_PERIOD frames,
#                light settings so that it does not freeze the animation.
# ===========================================================================
PSO_OFFLINE_PARTICLES = 250
PSO_OFFLINE_ITERS = 5000
PSO_OFFLINE_RUNS = 10        # how many times to run, to pick the best one

PSO_REPLAN_PARTICLES = 500
PSO_REPLAN_ITERS = 300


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

    for i, wp in enumerate(WAYPOINTS):
        for rect in RECT_OBSTACLES:
            if point_in_rect(wp, rect):
                raise ValueError(f"WAYPOINTS[{i}] = {wp.tolist()} is INSIDE rectangle {rect}.")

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
        "waypoints": WAYPOINTS.copy(),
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