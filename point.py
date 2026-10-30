"""
point.py
========
Tiny 2D point used by the RRT planner (and anywhere else that wants an
(x, y) with a .distance_to() helper instead of a bare numpy array).

Extracted from TSP_Rachel.py, which also contained an unused
GlobalPlanner/Obstacle experiment - only Point was ever actually imported
by the rest of the project, so that's all that moved here. TSP_Rachel.py
itself is not part of the active pipeline anymore.
"""

import math


class Point:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def distance_to(self, other: "Point") -> float:
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)

    def to_tuple(self):
        return (self.x, self.y)

    def __repr__(self):
        return f"Point({self.x:.3f}, {self.y:.3f})"
