"""
rrt_planner.py
==============
RRT (Rapidly-exploring Random Tree) path planner, with goal biasing,
moving-average smoothing, and a "push out of collision" step for when the
robot's local target itself started out of collision.

The elliptical-obstacle collision check used to be re-typed here as well as
in damla_Astar.py (and again three more times inside APF_RRT_Astar.py) - it
now comes from geometry_utils.ellipse_signed_distance() using the sizes
from scenario_config, so there is exactly one implementation.
"""

import random
from typing import List, Optional

import numpy as np

import scenario_config as cfg
from geometry_utils import (
    ellipse_dims, ellipse_signed_distance, point_in_rect,
    computeRectangleCircumcircle, point_to_line_distance, line_mb,
)
from point import Point


class RRTNode:
    def __init__(self, position: Point, parent=None):
        self.position = position
        self.parent = parent


class RRTPlanner:
    """
    1. Randomly sample points in the workspace (10% goal-biased).
    2. Find the nearest node in the tree to the sampled point.
    3. Extend the tree toward it by `step_size`.
    4. Keep the extension if it's collision-free (ellipses + rectangles).
    5. Repeat until close enough to the goal, then try connecting directly.
    """

    # def __init__(self, step_size: float = 0.15, max_iterations: int = 3000,
    #              goal_threshold: float = 0.3, safety_margin: float = 0.2):
    #     self.step_size = step_size
    #     self.max_iterations = max_iterations
    #     self.goal_threshold = goal_threshold
    #     self.safety_margin = safety_margin

    def __init__(self, step_size: float = 0.15, max_iterations: int = 3000,
                 goal_threshold: float = 0.3, safety_margin: float = 0.2,
                 # -- non-uniform sampling ------------------------------------
                 use_grid_sampling: bool = True,
                 grid_half_box: float = 5.0,
                 grid_cell: float = 0.5,
                 temperature: float = 1.0,
                 p_goal_bias: float = 0.10,
                 p_uniform: float = 0.15,
                 soft_occupancy: bool = False,
                 sigma_pos: float = None,
                 clear_d_safe: float = 0.5,
                 clear_k: float = 0.3,
                 crowd_sigma: float = 3.0,
                 crowd_lambda: float = 1.0,
                 dir_tau: float = 0.1,
                 dir_sigma: float = 1.5,
                 goal_decay: float = 5.0):
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_threshold = goal_threshold
        self.safety_margin = safety_margin
 
        # Sampling-distribution knobs. With use_grid_sampling=False the planner
        # falls back to the original uniform behaviour exactly, so the two can
        # be compared without touching anything else.
        self.use_grid_sampling = use_grid_sampling
        self.grid_half_box = grid_half_box
        self.grid_cell = grid_cell
        self.temperature = temperature
        self.p_goal_bias = p_goal_bias
        self.p_uniform = p_uniform
        self.soft_occupancy = soft_occupancy
        self.sigma_pos = cfg.SIGMA if sigma_pos is None else sigma_pos
        self.clear_d_safe = clear_d_safe
        self.clear_k = clear_k
        self.crowd_sigma = crowd_sigma
        self.crowd_lambda = crowd_lambda
        self.dir_tau = dir_tau
        self.dir_sigma = dir_sigma
        self.goal_decay = goal_decay
 
        # Filled in by _build_sampling_grid(), kept for plotting the heatmap.
        self.last_grid = None

    # -- collision checks ---------------------------------------------------

    # def _is_collision_free(self, point: Point, obstacles_noisy: np.ndarray,
    #                         obstacle_speeds: np.ndarray) -> bool:
    #     a_arr, b_arr, _ = ellipse_dims(
    #         obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
    #         cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
    #     )
    #     for i, obs in enumerate(obstacles_noisy):
    #         if ellipse_signed_distance((point.x, point.y), obs, a_arr[i], b_arr[i]) < 0:
    #             return False
    #     return True


    # def _is_collision_free(self, point: Point, obstacles_noisy: np.ndarray,
    #                         obstacle_speeds: np.ndarray) -> bool:
    #     a_arr, b_arr, th_arr = ellipse_dims(
    #         obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
    #         cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
    #     )
    #     for i, obs in enumerate(obstacles_noisy):
    #         if ellipse_signed_distance((point.x, point.y), obs, a_arr[i], b_arr[i], th_arr[i]) < 0:
    #             return False
    #     return True

    def _is_collision_free(self, point: Point, obstacles_noisy: np.ndarray,
                            obstacle_speeds: np.ndarray,
                            robot_theta_deg=None) -> bool:
        """
        True if the ROBOT placed at `point` clears every elliptical obstacle.
 
        `robot_theta_deg`: the robot's heading. Given, the robot is its real
        ellipse (cfg.ROBOT_A x cfg.ROBOT_B) instead of a point. None -> point
        robot (old behaviour).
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
            if ellipse_signed_distance((point.x, point.y), obs, a_arr[i], b_arr[i],
                                       th_arr[i], a_r, b_r, th_r) < 0:
                return False
        return True

    # def _is_collision_free_rect(self, point: Point, rect_obstacles: List) -> bool:
    #     return not any(point_in_rect((point.x, point.y), rect) for rect in rect_obstacles)

    def _is_collision_free_rect(self, point: Point, rect_obstacles: List,
                                 robot_theta_deg=None) -> bool:
        """
        True if the ROBOT placed at `point` clears every rectangle.
 
        Same trick as astar_planner.is_collision_free_rect(): grow each
        rectangle by cfg.ROBOT_A (the worst-case radius, so it is safe for any
        heading) and test the centre. None -> point robot, the old behaviour.
        """
        clearance = 0.0 if robot_theta_deg is None else cfg.ROBOT_A
        if clearance <= 0.0:
            return not any(point_in_rect((point.x, point.y), rect) for rect in rect_obstacles)
 
        for x, y, w, h in rect_obstacles:
            grown = [x - clearance, y - clearance, w + 2 * clearance, h + 2 * clearance]
            if point_in_rect((point.x, point.y), grown):
                return False
        return True
    

    # def _is_path_clear(self, p1: Point, p2: Point, obstacles_noisy: np.ndarray,
    #                     obstacle_speeds: np.ndarray) -> bool:
    #     """Samples along the p1->p2 segment and checks each for ellipse collisions."""
    #     dist = p1.distance_to(p2)
    #     num_samples = max(10, int(dist / 0.05))
    #     for t in np.linspace(0, 1, num_samples):
    #         check_point = Point(p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y))
    #         if not self._is_collision_free(check_point, obstacles_noisy, obstacle_speeds):
    #             return False
    #     return True

    def _is_path_clear(self, p1: Point, p2: Point, obstacles_noisy: np.ndarray,
                        obstacle_speeds: np.ndarray, robot_theta_deg=None) -> bool:
        """Samples along the p1->p2 segment and checks each for ellipse collisions."""
        dist = p1.distance_to(p2)
        num_samples = max(10, int(dist / 0.05))
        for t in np.linspace(0, 1, num_samples):
            check_point = Point(p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y))
            if not self._is_collision_free(check_point, obstacles_noisy, obstacle_speeds,
                                           robot_theta_deg):
                return False
        return True
    

    # def _is_path_clear_rect(self, p1: Point, p2: Point, rect_obstacles: List,
    #                          expanded_rects: List) -> bool:
    #     """Samples along the p1->p2 segment and checks each for rectangle collisions."""
    #     p1_coord = np.array([p1.x, p1.y])
    #     p2_coord = np.array([p2.x, p2.y])
    #     eq = line_mb(p1_coord, p2_coord)

    #     for rect, erect in zip(rect_obstacles, expanded_rects):
    #         eps = 0.015
    #         center, radius = computeRectangleCircumcircle(rect)
    #         d = point_to_line_distance(eq, center)
    #         if d >= radius + eps:
    #             continue
    #         for t in np.linspace(0, 1, 50):
    #             check_point = Point(p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y))
    #             if not self._is_collision_free_rect(check_point, [rect]):
    #                 return False
    #     return True

    def _is_path_clear_rect(self, p1: Point, p2: Point, rect_obstacles: List,
                             expanded_rects: List, robot_theta_deg=None) -> bool:
        """Samples along the p1->p2 segment and checks each for rectangle collisions."""
        p1_coord = np.array([p1.x, p1.y])
        p2_coord = np.array([p2.x, p2.y])
        eq = line_mb(p1_coord, p2_coord)
 
        # The early-out must not be smaller than what the real test covers:
        # _is_collision_free_rect() grows each rectangle by cfg.ROBOT_A, so the
        # circumcircle needs the same allowance. Without it a vehicle the
        # robot's BODY would hit could be skipped here as "far away".
        clearance = 0.0 if robot_theta_deg is None else cfg.ROBOT_A
        for rect, erect in zip(rect_obstacles, expanded_rects):
            eps = 0.015
            center, radius = computeRectangleCircumcircle(rect)
            d = point_to_line_distance(eq, center)
            if d >= radius + clearance + eps:
                continue
            for t in np.linspace(0, 1, 50):
                check_point = Point(p1.x + t * (p2.x - p1.x), p1.y + t * (p2.y - p1.y))
                if not self._is_collision_free_rect(check_point, [rect], robot_theta_deg):
                    return False
        return True
    
    # -- tree mechanics -------------------------------------------------------

    def _find_nearest(self, tree: List[RRTNode], point: Point) -> RRTNode:
        nearest = tree[0]
        min_dist = nearest.position.distance_to(point)
        for node in tree[1:]:
            dist = node.position.distance_to(point)
            if dist < min_dist:
                min_dist = dist
                nearest = node
        return nearest

    def _steer(self, from_node: RRTNode, to_point: Point) -> Point:
        dist = from_node.position.distance_to(to_point)
        if dist <= self.step_size:
            return Point(to_point.x, to_point.y)
        dx = (to_point.x - from_node.position.x) / dist * self.step_size
        dy = (to_point.y - from_node.position.y) / dist * self.step_size
        return Point(from_node.position.x + dx, from_node.position.y + dy)

    # def _push_out_of_collision(self, q: Point, rect_obstacles: List, obstacles_noisy: np.ndarray,
    #                             obstacle_speeds: np.ndarray, F: np.ndarray, max_iter=20) -> Point:
    #     """If `q` starts out inside an obstacle, nudge it along F (the APF force) until free."""
    #     normF = np.linalg.norm(F)
    #     direction = F / normF if normF >= 1e-8 else np.zeros_like(F)

    #     for _ in range(max_iter):
    #         free = (self._is_collision_free(q, obstacles_noisy, obstacle_speeds)
    #                 and self._is_collision_free_rect(q, rect_obstacles))
    #         if free:
    #             return q
    #         q = Point(q.x + self.step_size * direction[0], q.y + self.step_size * direction[1])

    #     final_free = (self._is_collision_free(q, obstacles_noisy, obstacle_speeds)
    #                   and self._is_collision_free_rect(q, rect_obstacles))
    #     if not final_free:
    #         print("Warning: Could not fully escape obstacle after max_iter.")
    #     return q

    def _push_out_of_collision(self, q: Point, rect_obstacles: List, obstacles_noisy: np.ndarray,
                                obstacle_speeds: np.ndarray, F: np.ndarray, max_iter=20,
                                robot_theta_deg=None) -> Point:
        """If `q` starts out inside an obstacle, nudge it along F (the APF force) until free."""
        normF = np.linalg.norm(F)
        direction = F / normF if normF >= 1e-8 else np.zeros_like(F)
 
        for _ in range(max_iter):
            free = (self._is_collision_free(q, obstacles_noisy, obstacle_speeds, robot_theta_deg)
                    and self._is_collision_free_rect(q, rect_obstacles, robot_theta_deg))
            if free:
                return q
            q = Point(q.x + self.step_size * direction[0], q.y + self.step_size * direction[1])
 
        final_free = (self._is_collision_free(q, obstacles_noisy, obstacle_speeds, robot_theta_deg)
                      and self._is_collision_free_rect(q, rect_obstacles, robot_theta_deg))
        if not final_free:
            print("Warning: Could not fully escape obstacle after max_iter RRT.")
        return q

    # -- main entry point -----------------------------------------------------
    # -- sampling distribution ------------------------------------------------
 
    def _ellipse_frame(self, obstacle_speeds: np.ndarray):
        """
        Semi-axes and heading of every obstacle ellipse.
 
        The semi-axes come from geometry_utils.ellipse_dims(), exactly the same
        call the collision checks use, so the grid and the collision test never
        disagree about how big an obstacle is.
 
        The heading is recomputed here from obstacle_speeds via arctan2 instead
        of using the th_arr that ellipse_dims returns. Reason: the grid needs
        the angle in radians to build its own rotation, and recomputing it is
        unambiguous. ellipse_dims orients the ellipse along the velocity, so
        this is the same angle either way.
        """
        a_arr, b_arr, _ = ellipse_dims(
            obstacle_speeds, cfg.ELLIPSE_A_BASE, cfg.ELLIPSE_B_BASE,
            cfg.ELLIPSE_ALPHA, cfg.ELLIPSE_BETA, cfg.ELLIPSE_A_MAX, cfg.ELLIPSE_B_MAX,
        )
        vx = obstacle_speeds[:, 0]
        vy = obstacle_speeds[:, 1]
        theta = np.arctan2(vy, vx)
        # A stationary obstacle has no heading; arctan2(0,0)=0 is harmless
        # because a circle-ish ellipse does not care about its rotation.
        return np.asarray(a_arr, float), np.asarray(b_arr, float), theta
 
    def _build_sampling_grid(self, centre: Point, local_goal: Point,
                             obstacles_noisy: np.ndarray, obstacle_speeds: np.ndarray,
                             rect_obstacles: List, bounds_box: tuple,
                             robot_theta_deg=None):
        """
        Build the per-cell sampling weights over a local window around `centre`.
 
        Called ONCE per plan_path(), not once per iteration. Returns a dict, or
        None when no cell is usable (caller then falls back to uniform).
 
        Five weight terms, all in [0, 1], combined in log space:
          occupancy  - is the cell inside an obstacle
          clearance  - how far the cell is from the nearest obstacle boundary
          crowding   - how many obstacles are nearby, not just the closest one
          direction  - where the obstacles will be dir_tau seconds from now
          goal       - how close the cell is to the local goal
        """
        x_min, x_max, y_min, y_max = bounds_box
        h = self.grid_half_box
        wx_min = max(x_min, centre.x - h)
        wx_max = min(x_max, centre.x + h)
        wy_min = max(y_min, centre.y - h)
        wy_max = min(y_max, centre.y + h)
        if wx_max - wx_min < self.grid_cell or wy_max - wy_min < self.grid_cell:
            return None
 
        # The robot's own body. The sampling grid must forbid the SAME region
        # the collision checks forbid: otherwise cells where the robot does not
        # actually fit get sampled, and every such sample is thrown away again
        # by _is_path_clear() - wasted iterations.
        r_rob = 0.0 if robot_theta_deg is None else cfg.ROBOT_A

        nx = max(1, int(np.ceil((wx_max - wx_min) / self.grid_cell)))
        ny = max(1, int(np.ceil((wy_max - wy_min) / self.grid_cell)))
        xs = wx_min + (np.arange(nx) + 0.5) * self.grid_cell
        ys = wy_min + (np.arange(ny) + 0.5) * self.grid_cell
        X, Y = np.meshgrid(xs, ys, indexing="xy")          # (ny, nx)
 
        a_arr, b_arr, theta = self._ellipse_frame(obstacle_speeds)
        px = obstacles_noisy[:, 0]
        py = obstacles_noisy[:, 1]
 
        # (ny, nx, N) offsets from every cell centre to every obstacle centre
        dx = X[:, :, None] - px[None, None, :]
        dy = Y[:, :, None] - py[None, None, :]
 
        cos_t = np.cos(theta)[None, None, :]
        sin_t = np.sin(theta)[None, None, :]
        xr = dx * cos_t + dy * sin_t
        yr = -dx * sin_t + dy * cos_t
 
        # Normalised ellipse radius: q < 1 means inside.
        q = (xr / a_arr[None, None, :]) ** 2 + (yr / b_arr[None, None, :]) ** 2
        # Approximate signed distance to the ellipse boundary. This is a cheap
        # monotone stand-in, NOT the exact distance - the exact one lives in
        # geometry_utils and is still what the collision checks call. The grid
        # only needs "further is better", so the approximation is enough.
        d_signed = (np.sqrt(q) - 1.0) * np.minimum(a_arr, b_arr)[None, None, :]
 
        blocked = np.any(d_signed < r_rob, axis=2)
 
        if self.soft_occupancy:
            # Obstacle centres are noisy (cfg.SIGMA). Probability the cell is
            # clear of each obstacle, multiplied over obstacles. At SIGMA=0.1
            # against 1.5-3 m ellipses this is nearly binary anyway.
            p_free = 1.0 / (1.0 + np.exp(-d_signed / max(self.sigma_pos, 1e-6)))
            w_occ = np.prod(p_free, axis=2)
        else:
            w_occ = np.ones((ny, nx))
 
        d_min = np.min(d_signed, axis=2)
        # clear_d_safe is now how far the robot's BODY should stay clear of an
        # obstacle, not how far its centre should - so it no longer has to be
        # retuned when ROBOT_A changes.
        w_clear = 1.0 / (1.0 + np.exp(-((d_min - r_rob) - self.clear_d_safe) / self.clear_k))
 
        dist2 = dx ** 2 + dy ** 2
        crowd = np.sum(np.exp(-dist2 / (self.crowd_sigma ** 2)), axis=2)
        w_crowd = np.exp(-self.crowd_lambda * crowd)
 
        # Where each obstacle will be dir_tau seconds from now.
        fx = px + obstacle_speeds[:, 0] * self.dir_tau
        fy = py + obstacle_speeds[:, 1] * self.dir_tau
        fdx = X[:, :, None] - fx[None, None, :]
        fdy = Y[:, :, None] - fy[None, None, :]
        fdist2 = fdx ** 2 + fdy ** 2
        w_dir = np.prod(1.0 - np.exp(-fdist2 / (self.dir_sigma ** 2)), axis=2)
 
        goal_dist = np.sqrt((X - local_goal.x) ** 2 + (Y - local_goal.y) ** 2)
        w_goal = np.exp(-goal_dist / max(self.goal_decay, 1e-6))
 
        for rx, ry, rw, rh in rect_obstacles:
            blocked |= ((X >= rx - r_rob) & (X <= rx + rw + r_rob)
                        & (Y >= ry - r_rob) & (Y <= ry + rh + r_rob))
 
        eps = 1e-12
        log_w = (np.log(w_occ + eps) + np.log(w_clear + eps) + np.log(w_crowd + eps)
                 + np.log(w_dir + eps) + np.log(w_goal + eps))
        log_w = log_w / max(self.temperature, 1e-6)
        log_w[blocked] = -np.inf
 
        if not np.isfinite(log_w).any():
            return None
        log_w -= np.max(log_w[np.isfinite(log_w)])
        w = np.exp(log_w)
        total = w.sum()
        if not np.isfinite(total) or total <= 0.0:
            return None
 
        grid = {"probs": (w / total).ravel(), "xs": xs, "ys": ys, "nx": nx, "ny": ny,
                "cell": self.grid_cell, "weights": w / total}
        self.last_grid = grid
        return grid
 
    def _sample_from_grid(self, grid) -> Point:
        """Draw a cell proportional to its weight, then jitter inside the cell."""
        idx = np.random.choice(grid["probs"].size, p=grid["probs"])
        row, col = divmod(idx, grid["nx"])
        half = 0.5 * grid["cell"]
        # Jitter keeps the samples continuous - without it every sample would
        # land on one of nx*ny fixed points and the tree would snap to a lattice.
        return Point(grid["xs"][col] + np.random.uniform(-half, half),
                     grid["ys"][row] + np.random.uniform(-half, half))


    def plan_path(self, start: Point, goal: Point, obstacles_noisy: np.ndarray, rect_obstacles: List,
                  obstacle_speeds: np.ndarray, F: np.ndarray, expanded_rects: List,
                  bounds: Optional[tuple] = None,
                  robot_theta_deg=None) -> Optional[List[Point]]:
 
        start = self._push_out_of_collision(start, rect_obstacles, obstacles_noisy,
                                            obstacle_speeds, F, robot_theta_deg=robot_theta_deg)
        goal = self._push_out_of_collision(goal, rect_obstacles, obstacles_noisy,
                                           obstacle_speeds, F, robot_theta_deg=robot_theta_deg)

        # NEW (added by Damla): to make it behave more like A*:
        # --- GREEDY DIRECT CONNECT ---
        # If the straight segment to the goal is clear, there is no need to grow a tree at all:
        # return [start, goal] directly. This is the greedy connect step of RRT-Connect.
        #
        # Why it is needed: plan_path builds a random tree FROM SCRATCH every frame,
        # and the robot only takes the FIRST step. Even when the area is completely empty,
        # that first step deviates in a random direction, and in a different one in the next frame -
        # the robot zigzags and the path gets unnecessarily long. A* does not have
        # this problem, because h() pushes it directly toward the goal.
        if (self._is_path_clear(start, goal, obstacles_noisy, obstacle_speeds, robot_theta_deg)
                and self._is_path_clear_rect(start, goal, rect_obstacles, expanded_rects,
                                             robot_theta_deg)):
            return [start, goal]
        # END OF THE NEW PART.

        root = RRTNode(start)
        tree = [root]
 
        if bounds:
            x_min, x_max, y_min, y_max = bounds
        else:
            margin = 10
            all_x = [start.x, goal.x]
            all_y = [start.y, goal.y]
            x_min, x_max = min(all_x) - margin, max(all_x) + margin
            y_min, y_max = min(all_y) - margin, max(all_y) + margin
 
        # TWO-STEP EXTENSION
        # Instead of one step toward one random sample, take TWO independent
        # random steps: nearest -> mid -> new. Both segments must be clear or
        # the whole two-step jump is discarded. Because the second sample is
        # drawn independently of the first, the tree grows with L-shaped kinks
        # rather than straight spokes - which is what gets it around a corner
        # and through a narrow gap.
        # Sampling distribution: built ONCE here, read 'max_iterations' times
        # inside the loop below. The obstacles move between simulation frames,
        # so it is rebuilt on every plan_path() call - but never per iteration.
        grid = None
        if self.use_grid_sampling:
            centre = Point(0.5 * (start.x + goal.x), 0.5 * (start.y + goal.y))
            grid = self._build_sampling_grid(
                centre, goal, obstacles_noisy, obstacle_speeds,
                rect_obstacles, (x_min, x_max, y_min, y_max), robot_theta_deg)
 
        p_goal = self.p_goal_bias
        p_unif = p_goal + self.p_uniform
 
        for _ in range(self.max_iterations):
            # --- step 1: from the nearest node in the tree toward a sampled point
            #   r < 0.10          -> the goal itself   (the original goal bias)
            #   0.10 <= r < 0.25  -> pure uniform      (keeps the planner
            #                        probabilistically complete even if the
            #                        weights are wrong)
            #   r >= 0.25         -> drawn from the weighted grid
            r = random.random()
            if r < p_goal:
                random_point1 = goal
            elif r < p_unif or grid is None:
                random_point1 = Point(random.uniform(x_min, x_max),
                                      random.uniform(y_min, y_max))
            else:
                random_point1 = self._sample_from_grid(grid)
            nearest = self._find_nearest(tree, random_point1)
            mid_point = self._steer(nearest, random_point1)
 
            if not (self._is_path_clear(nearest.position, mid_point, obstacles_noisy,
                                        obstacle_speeds, robot_theta_deg)
                    and self._is_path_clear_rect(nearest.position, mid_point, rect_obstacles,
                                                 expanded_rects, robot_theta_deg)):
                continue  # step 1 blocked -> discard, resample
 
            # --- step 2: from the mid point toward a NEW, independent random point
            # Deliberately left UNIFORM. If both samples came from the same
            # weighted grid they would be correlated, both steps would point the
            # same way, and the L-shaped kinks that let the tree turn corners
            # would collapse back into straight spokes.
            random_point2 = goal if random.random() < 0.1 else Point(
                random.uniform(x_min, x_max), random.uniform(y_min, y_max))
            new_point = self._steer(RRTNode(mid_point), random_point2)
 
            if not (self._is_path_clear(mid_point, new_point, obstacles_noisy,
                                        obstacle_speeds, robot_theta_deg)
                    and self._is_path_clear_rect(mid_point, new_point, rect_obstacles,
                                                 expanded_rects, robot_theta_deg)):
                continue  # step 2 blocked -> discard the whole two-step jump
 
            # both clear: chain them into the tree (nearest -> mid -> new)
            mid_node = RRTNode(mid_point, nearest)
            tree.append(mid_node)
            new_node = RRTNode(new_point, mid_node)
            tree.append(new_node)
 
            if new_point.distance_to(goal) <= self.goal_threshold:
                if (self._is_path_clear(new_point, goal, obstacles_noisy,
                                            obstacle_speeds, robot_theta_deg)
                        and self._is_path_clear_rect(new_point, goal, rect_obstacles,
                                                     expanded_rects, robot_theta_deg)):
                    goal_node = RRTNode(goal, new_node)
                    tree.append(goal_node)
 
                    path = []
                    node = goal_node
                    while node:
                        path.append(node.position)
                        node = node.parent
                    path.reverse()
                    return path
 
        return None  # no path found within max_iterations

    # def plan_path(self, start: Point, goal: Point, obstacles_noisy: np.ndarray, rect_obstacles: List,
    #               obstacle_speeds: np.ndarray, F: np.ndarray, expanded_rects: List,
    #               bounds: Optional[tuple] = None) -> Optional[List[Point]]:

    #     start = self._push_out_of_collision(start, rect_obstacles, obstacles_noisy, obstacle_speeds, F)
    #     goal = self._push_out_of_collision(goal, rect_obstacles, obstacles_noisy, obstacle_speeds, F)

    #     root = RRTNode(start)
    #     tree = [root]

    #     if bounds:
    #         x_min, x_max, y_min, y_max = bounds
    #     else:
    #         margin = 10
    #         all_x = [start.x, goal.x]
    #         all_y = [start.y, goal.y]
    #         x_min, x_max = min(all_x) - margin, max(all_x) + margin
    #         y_min, y_max = min(all_y) - margin, max(all_y) + margin

    #     # TWO-STEP EXTENSION
    #     # Instead of one step toward one random sample, take TWO independent
    #     # random steps: nearest -> mid -> new. Both segments must be clear or
    #     # the whole two-step jump is discarded. Because the second sample is
    #     # drawn independently of the first, the tree grows with L-shaped kinks
    #     # rather than straight spokes - which is what gets it around a corner
    #     # and through a narrow gap.
    #     for _ in range(self.max_iterations):
    #         # --- step 1: from the nearest node in the tree toward a random point
    #         random_point1 = goal if random.random() < 0.1 else Point(
    #             random.uniform(x_min, x_max), random.uniform(y_min, y_max))
    #         nearest = self._find_nearest(tree, random_point1)
    #         mid_point = self._steer(nearest, random_point1)

    #         if not (self._is_path_clear(nearest.position, mid_point, obstacles_noisy, obstacle_speeds)
    #                 and self._is_path_clear_rect(nearest.position, mid_point, rect_obstacles, expanded_rects)):
    #             continue  # step 1 blocked -> discard, resample

    #         # --- step 2: from the mid point toward a NEW, independent random point
    #         random_point2 = goal if random.random() < 0.1 else Point(
    #             random.uniform(x_min, x_max), random.uniform(y_min, y_max))
    #         new_point = self._steer(RRTNode(mid_point), random_point2)

    #         if not (self._is_path_clear(mid_point, new_point, obstacles_noisy, obstacle_speeds)
    #                 and self._is_path_clear_rect(mid_point, new_point, rect_obstacles, expanded_rects)):
    #             continue  # step 2 blocked -> discard the whole two-step jump

    #         # both clear: chain them into the tree (nearest -> mid -> new)
    #         mid_node = RRTNode(mid_point, nearest)
    #         tree.append(mid_node)
    #         new_node = RRTNode(new_point, mid_node)
    #         tree.append(new_node)

    #         if new_point.distance_to(goal) <= self.goal_threshold:
    #             if (self._is_path_clear(new_point, goal, obstacles_noisy, obstacle_speeds)
    #                     and self._is_path_clear_rect(new_point, goal, rect_obstacles, expanded_rects)):
    #                 goal_node = RRTNode(goal, new_node)
    #                 tree.append(goal_node)

    #                 path = []
    #                 node = goal_node
    #                 while node:
    #                     path.append(node.position)
    #                     node = node.parent
    #                 path.reverse()
    #                 return path

    #     return None  # no path found within max_iterations

    # def plan_path(self, start: Point, goal: Point, obstacles_noisy: np.ndarray, rect_obstacles: List,
    #               obstacle_speeds: np.ndarray, F: np.ndarray, expanded_rects: List,
    #               bounds: Optional[tuple] = None,
    #               robot_theta_deg=None) -> Optional[List[Point]]:
 
    #     start = self._push_out_of_collision(start, rect_obstacles, obstacles_noisy,
    #                                         obstacle_speeds, F, robot_theta_deg=robot_theta_deg)
    #     goal = self._push_out_of_collision(goal, rect_obstacles, obstacles_noisy,
    #                                        obstacle_speeds, F, robot_theta_deg=robot_theta_deg)
 
    #     root = RRTNode(start)
    #     tree = [root]
 
    #     if bounds:
    #         x_min, x_max, y_min, y_max = bounds
    #     else:
    #         margin = 10
    #         all_x = [start.x, goal.x]
    #         all_y = [start.y, goal.y]
    #         x_min, x_max = min(all_x) - margin, max(all_x) + margin
    #         y_min, y_max = min(all_y) - margin, max(all_y) + margin
 
    #     # TWO-STEP EXTENSION
    #     # Instead of one step toward one random sample, take TWO independent
    #     # random steps: nearest -> mid -> new. Both segments must be clear or
    #     # the whole two-step jump is discarded. Because the second sample is
    #     # drawn independently of the first, the tree grows with L-shaped kinks
    #     # rather than straight spokes - which is what gets it around a corner
    #     # and through a narrow gap.
    #     for _ in range(self.max_iterations):
    #         # --- step 1: from the nearest node in the tree toward a random point
    #         random_point1 = goal if random.random() < 0.1 else Point(
    #             random.uniform(x_min, x_max), random.uniform(y_min, y_max))
    #         nearest = self._find_nearest(tree, random_point1)
    #         mid_point = self._steer(nearest, random_point1)
 
    #         if not (self._is_path_clear(nearest.position, mid_point, obstacles_noisy, obstacle_speeds, robot_theta_deg)
    #                 and self._is_path_clear_rect(nearest.position, mid_point, rect_obstacles, expanded_rects)):
    #             continue  # step 1 blocked -> discard, resample
 
    #         # --- step 2: from the mid point toward a NEW, independent random point
    #         random_point2 = goal if random.random() < 0.1 else Point(
    #             random.uniform(x_min, x_max), random.uniform(y_min, y_max))
    #         new_point = self._steer(RRTNode(mid_point), random_point2)
 
    #         if not (self._is_path_clear(mid_point, new_point, obstacles_noisy, obstacle_speeds, robot_theta_deg)
    #                 and self._is_path_clear_rect(mid_point, new_point, rect_obstacles, expanded_rects)):
    #             continue  # step 2 blocked -> discard the whole two-step jump
 
    #         # both clear: chain them into the tree (nearest -> mid -> new)
    #         mid_node = RRTNode(mid_point, nearest)
    #         tree.append(mid_node)
    #         new_node = RRTNode(new_point, mid_node)
    #         tree.append(new_node)
 
    #         if new_point.distance_to(goal) <= self.goal_threshold:
    #             if (self._is_path_clear(new_point, goal, obstacles_noisy, obstacle_speeds, robot_theta_deg)
    #                     and self._is_path_clear_rect(new_point, goal, rect_obstacles, expanded_rects)):
    #                 goal_node = RRTNode(goal, new_node)
    #                 tree.append(goal_node)
 
    #                 path = []
    #                 node = goal_node
    #                 while node:
    #                     path.append(node.position)
    #                     node = node.parent
    #                 path.reverse()
    #                 return path
 
    #     return None  # no path found within max_iterations

    def smooth_moving_average(self, path):
        pts = np.array([[p.x, p.y] for p in path])
        smoothed = pts.copy()
        for i in range(1, len(pts) - 2): #for i in range(1, len(pts) - 1):
            #smoothed[i] = 0.4 * pts[i - 1] + 0.2 * pts[i] + 0.4 * pts[i + 1]
            smoothed[i] = 0.4 * pts[i - 1] + 0.3 * pts[i] + 0.2 * pts[i + 1] +  0.1 * pts[i + 2]
        return [Point(x, y) for x, y in smoothed]
