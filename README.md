# Hybrid PF–RRT/A* Path Planning for an Autonomous Wheelchair: Van-Ramp Scenario

Simulation code for hybrid path planning of an autonomous wheelchair in environments with static and dynamic obstacles, developed under the RAMMP project at the RIVeR Lab, Northeastern University.

This branch (`van-ramp`) contains the **Van-Ramp scenario**, a simulation-to-real accessibility case study: two vans are parked side by side, and the wheelchair travels through the passage between them toward a ramp while avoiding a pedestrian. The **station-based multi-goal scenario** is in the [`main`](../../tree/main) branch.

Unlike the station-based scenario, there are no stations to order, so no TSP is solved. Instead, the global path is a direct corner-routing path from the wheelchair's current position to the goal around the expanded vans, **recomputed online at every time step**. A Potential Field (PF) transfers this global path information to the local planners, an enhanced RRT and a modified A*, which are run side by side as **PF–RRT** and **PF–A\***.

- Paper: *A Hybrid Multi-Goal Path Planning Framework for Powered Wheelchairs in Dynamic Environments: From Simulation to Real-World Validation* (under review)
- Project website: https://river-lab.github.io/AutonomousWheelchair/

## Requirements

- Python 3.8 or newer
- numpy, matplotlib

```bash
pip install -r requirements.txt
```

## Repository structure

| File | Description |
|---|---|
| `scenario_config.py` | **Single place to configure the simulation**: robot model, vans, pedestrian, and all parameters |
| `preview_global_path.py` | Plots the initial global path for a quick preview |
| `main_sim_TSP_PF_RRT_Astar.py` | Entry point: runs PF–RRT and PF–A* over Monte Carlo trials |
| `run_simulation.py` | Figure setup and driver for a single simulation run |
| `simulation_update.py` | Per-frame update: online global path, pedestrian motion, PF forces, local planning, collision counting, plotting |
| `tsp_planner.py` | Corner routing around the expanded vans (`direct_corner_path`) |
| `rrt_planner.py` | Enhanced RRT (greedy direct connection, two-step tree extension, environment-aware sampling) |
| `astar_planner.py` | Modified A* (24-neighborhood, direction-dependent motion cost) |
| `forces.py` | Potential field forces (attractive, repulsive, tangent, pull) |
| `geometry_utils.py` | Shared 2D geometry helpers (rectangles, ellipses, distances) |
| `point.py` | Small 2D point class used by the RRT |

## How to run

All settings are in `scenario_config.py`; no other file needs to be edited.

### 1. Choose the robot model

```python
ROBOT_IS_POINT = False   # True -> point robot, False -> elliptical robot
```

### 2. (Optional) Preview the global path

```bash
python preview_global_path.py
```

This saves `global_path_preview.pdf`, which shows the initial global path from the start to the goal around the expanded vans. It is for preview only: the simulation does not read this file, since the global path is recomputed online at every time step. Pedestrians are intentionally not drawn, because the global path only avoids the vans; pedestrians are handled by the PF and the local planners.

### 3. Choose the pedestrian behavior

By default, a single pedestrian swings back and forth along the global path at a constant speed:

```python
HUMAN_SWING_MODE = True
```

An alternative scenario with four freely walking pedestrians is also provided in Section 3 of `scenario_config.py`. To use it, comment out the single-pedestrian block and uncomment the four-pedestrian block, including `HUMAN_SWING_MODE = False`.

### 4. Run the simulation

Set the number of Monte Carlo trials in `scenario_config.py`:

```python
N_MC = 10
```

Then run:

```bash
python main_sim_TSP_PF_RRT_Astar.py
```

By default, each run is animated live (`enable_animation=True` in `main_sim_TSP_PF_RRT_Astar.py`). Setting it to `False` runs the simulations without opening a window.

## Outputs

At the end of each run, the final frame is saved as

```
sim_result_rrt_<cost_rrt>_astar_<cost_astar>_<YYYYMMDD_HHMMSS>.png
```

and the average distance traveled, number of collisions, and cost of both methods over all trials are printed to the console.

The **cost** of a run is

```
cost = total distance traveled + 100 × number of collisions
```

Collisions are counted at every time step, based on the noisy obstacle positions perceived by the wheelchair. Hence, a single encounter that lasts several time steps is counted as multiple collisions, and the number reflects the duration of contact rather than the number of distinct collision events.

For reference, the initial global path in this scenario is 36.5 m long.

## Citation

The paper is currently under review. Citation information will be added after publication.

## Acknowledgements

This research was funded, in part, by the Advanced Research Projects Agency for Health (ARPA-H) Agreement No. 140D042590012. The views and conclusions contained in this repository are those of the authors and should not be interpreted as representing the official policies, either expressed or implied, of the U.S. Government.

## License

This project is licensed under the MIT License; see [`LICENSE`](LICENSE).
