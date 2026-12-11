# Level 1 Engineering Questionnaire — Answers

1. **Language & Routing Approach**:
   I chose **Python** (`mode: "command"` in `candidate/atlas.config.json`) using `AtlasClient` from `sdk/python/atlas_client.py` for consistency with Level 3 computer vision. The controller reads object, destination, and obstacle poses dynamically via `scan_environment()` and `get_object_pose("EM-01")`, then plans collision-free joint-space trajectories by checking the direct segment with `check_collision()` and, if blocked, searching over candidate 3D elevated and lateral/radial waypoints (1-waypoint and 2-waypoint paths) to select the shortest collision-free joint-space path.

2. **Physical Limits & Swept Collisions**:
   **Swept link and carried-box collision checking** (`check_collision({ fromJoints, toJoints })`) mattered most. A collision-free endpoint does not guarantee a collision-free trajectory, and when carrying `EM-01` (`0.07 × 0.07 × 0.08 m`), the carried box and all arm links must clear obstacles like the `0.42 m` barrier, `0.88 m` tall pillar, and inner equipment rack.

3. **Fault & Uncertainty Recovery**:
   In `soak_test_fault`, `close_gripper()` returns `GRIPPER_SLIP_FAULT` on the first attempt and `inspect_gripper()` shows `holdingObjectId: None`. The controller handles this by calling `open_gripper()`, re-reading `get_object_pose("EM-01")`, retreating and re-descending to the updated pose, and retrying `close_gripper()` without adding any artificial XY bias under the `±10 mm` bounded sensor noise.

4. **Custom Scenario & Verification**:
   I added `candidate/experiments/custom_dual_obstacle.json` combining a tall central pillar (`0.85 m`) and an offset side guard (`0.40 m`). An obstacle layout that could still break this controller is a narrow maze-like corridor requiring more than two intermediate waypoints or non-top-down approach orientations. I personally verified all 5 public scenarios (`baseline` twice for determinism, `obstacle_barrier`, `obstacle_pillar_shifted`, `obstacle_inner_block`, `soak_test_fault`) and the official `npm run validate -- --level 1` run.
