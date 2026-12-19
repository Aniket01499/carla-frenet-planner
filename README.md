# CARLA Frenet Planner

This is a personal sandbox project I put together to test two things in CARLA 0.9.13: a Frenet-frame local trajectory planner and a custom Fiala tire vehicle dynamics model running inside the simulator loop.

It is an experimental prototype, not production autonomous driving software. Everything runs against a local CARLA server with ground-truth simulator data.

## What is actually implemented

There are two separate pieces running together in the main loop:

**1. Custom Vehicle Dynamics Override**
Instead of letting CARLA's built-in physics move the ego vehicle, the script disables CARLA physics on the ego actor. Control inputs from CARLA's Traffic Manager autopilot (throttle, steer, brake) are intercepted, passed into `vehicle_dynamics.py`, and integrated using a dynamic bicycle model with a nonlinear Fiala tire model. The resulting pose and velocity are pushed back to CARLA each tick using `set_transform` and `set_target_velocity`.

**2. Frenet Local Planner (Visualization Mode)**
`global_planner.py`, `frenet_math.py`, `trajectory_generator.py`, and `cost_function.py` implement a local planner in Frenet coordinates:
- Cartesian to Frenet conversion along a reference waypoint path
- Candidate trajectory sampling in `(s, d)` space
- Cost evaluation based on collision distance, jerk/comfort, speed tracking, and lane centering
- Selection of the lowest-cost trajectory

Right now the planner runs in visualization mode. It reads ground-truth positions of other actors from CARLA, computes candidate paths, and draws the selected path as debug points in the simulator. It is not yet wired into the control loop (the Traffic Manager still provides the base control input to the dynamics model).

## Files

- `ego_camera.py` - Single entry point. Starts the simulation loop, sensors, vehicle dynamics override, and planner debug view.
- `vehicle_dynamics.py` - Dynamic bicycle model with Fiala tire forces and Euler integration.
- `global_planner.py` - Reference path and waypoint tracking setup.
- `frenet_math.py` - Cartesian/Frenet coordinate transforms and waypoint projection.
- `trajectory_generator.py` - Candidate trajectory generation in Frenet space.
- `cost_function.py` - Trajectory scoring (collision, jerk, speed, lane offset).
- `control.py` - Pure Pursuit and basic speed control helpers (not active in the main loop).
- `sensor_manager.py`, `sensor_config.py`, `sensor_visualization.py`, `multi_sensor_viewer.py` - Camera and sensor setup/display utilities.
- `calibration.py` - Sensor/camera helper parameters.
- `sensor_manager_test.py` - Standalone test script where the environment versions are noted.

## Requirements

Tested on Python 3.8 with CARLA 0.9.13 on Ubuntu Linux.

- CARLA 0.9.13 server
- CARLA Python API (`carla` egg matching 0.9.13)
- `numpy`
- `opencv-python`

Install the Python packages:
```bash
pip install numpy opencv-python
