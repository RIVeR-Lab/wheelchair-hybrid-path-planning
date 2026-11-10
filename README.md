# Hybrid TSP–PF–RRT/A* Path Planning for an Autonomous Wheelchair

Simulation code for hybrid multi-goal path planning of an autonomous wheelchair in environments with static and dynamic obstacles, developed under the RAMMP project at the RIVeR Lab, Northeastern University.

The global visiting order of the stations is computed by solving a Traveling Salesman Problem (TSP) with Particle Swarm Optimization (PSO). A Potential Field (PF) transfers the global path information to two local planners, an enhanced RRT and a modified A*, which avoid rectangular static obstacles and elliptical dynamic obstacles (pedestrians). The two resulting methods, **TSP–PF–RRT** and **TSP–PF–A\***, are run side by side and compared over Monte Carlo simulations.

This branch (`main`) contains the **station-based scenario**. The **Van-Ramp scenario** is in the [`van-ramp`](../../tree/van-ramp) branch.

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
| `scenario_config.py` | **Single place to configure the simulation**: scenario, robot model, obstacles, and all parameters |
| `compute_tsp_path.py` | Computes the global TSP path (solved with PSO) and saves it |
| `main_sim_TSP_PF_RRT_Astar.py` | Entry point: runs TSP–PF–RRT and TSP–PF–A* over Monte Carlo trials |
| `run_simulation.py` | Figure setup and driver for a single simulation run |
| `simulation_update.py` | Per-frame update: obstacle motion, PF forces, local planning, collision counting, plotting |
| `tsp_planner.py` | Corner routing around the expanded rectangles, PSO-based TSP solver |
| `rrt_planner.py` | Enhanced RRT (greedy direct connection, two-step tree extension, environment-aware sampling) |
| `astar_planner.py` | Modified A* (24-neighborhood, direction-dependent motion cost) |
| `forces.py` | Potential field forces (attractive, repulsive, tangent, pull) |
| `geometry_utils.py` | Shared 2D geometry helpers (rectangles, ellipses, distances) |
| `point.py` | Small 2D point class used by the RRT |
| `tsp_path.npy`, `tsp_polyline.npy` | Precomputed global path (see step 1 below) |

## How to run

All settings are in `scenario_config.py`; no other file needs to be edited.

### 1. Choose the robot model and compute the global path

Set the robot model in `scenario_config.py`:

```python
ROBOT_IS_POINT = True    # True -> point robot, False -> elliptical robot
```

Then compute the global TSP path:

```bash
python compute_tsp_path.py
```

This saves three files:

- `tsp_path.npy`: the global path, loaded by the simulation
- `tsp_polyline.npy`: the global path polyline, loaded by the simulation
- `TSP_path.pdf`: a visualization of the global path

> **Note:** `compute_tsp_path.py` must be run again every time `ROBOT_IS_POINT` is changed, since the safety margin around the static obstacles, and therefore the global path, depends on the robot model.

### 2. Choose the scenario

Set the environment in `scenario_config.py`:

```python
SCENARIO = "normal"      # "normal" | "crowded" | "extra_crowded"
```

| Scenario | Dynamic obstacles | Used with |
|---|---|---|
| `normal` | 16 | point and elliptical robot |
| `crowded` | 24 | point and elliptical robot |
| `extra_crowded` | 56 | point robot only |

Each scenario contains all dynamic obstacles of the previous one. All scenarios have six static rectangular obstacles.

### 3. Run the simulation

Set the number of Monte Carlo trials in `scenario_config.py` (10 trials are used in the paper):

```python
N_MC = 10
```

Then run:

```bash
python main_sim_TSP_PF_RRT_Astar.py
```

By default, each run is animated live (`enable_animation=True` in `main_sim_TSP_PF_RRT_Astar.py`). Setting it to `False` runs the simulations without opening a window, which is faster for Monte Carlo batches.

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

For reference, the global path obtained by the TSP is 271.9 m long.

## Citation

The paper is currently under review. Citation information will be added after publication.

## Acknowledgements

This research was funded, in part, by the Advanced Research Projects Agency for Health (ARPA-H) Agreement No. 140D042590012. The views and conclusions contained in this repository are those of the authors and should not be interpreted as representing the official policies, either expressed or implied, of the U.S. Government.

## License

This project is licensed under the MIT License; see [`LICENSE`](LICENSE).
