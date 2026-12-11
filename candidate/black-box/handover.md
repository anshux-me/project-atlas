# ATLAS-6R Cell 04 — Persistent Shift Handover

## Verified Facts & Physical Limits
- **Tool & Module Geometry:** `dTool = 0.14 m` (`packages/robot-model/index.js`). `EM-01` height is `0.08 m`; swept collision checks include the carried module OBB (`packages/collision-engine/index.js`).
- **Safe Release:** Releasing `EM-01` > `45 mm` above the destination surface triggers `UNSAFE_DROP_HEIGHT` (`packages/simulation-engine/index.js`).
- **Speed Scale:** Valid `speedScale` range is `[0.05, 1.0]` (`02_experiment_speed_cap.json`).
- **IK Continuity:** Passing `seedJoints` to `solveIK` prevents 180° wrist/forearm flips (`packages/kinematics/index.js`, `REC-03`).
- **Workcell State (`MC-412`):** `baffle_main` is `0.42 m` tall, Station B is shifted `+40 mm Y`, bounded sensor noise (`<= 0.012 m`) is active, and `graspRadiusXY = 0.032 m`.
- **Gripper Slip (`REC-06`):** First-attempt `closeGripper()` failures are `GRIPPER_SLIP_FAULT`; `openGripper()` + retry succeeds cleanly.

## Outdated or False Claims (Do Not Repeat)
1. **`z = 0.36 m` clears all barriers (OUTDATED):** `MC-412` upgraded `baffle_main` from `0.28 m` to `0.42 m`.
2. **`speedScale` is capped at `0.80` (FALSE):** Engine accepts `[0.05, 1.0]`.
3. **IK solver caused `closeGripper()` failure (FALSE):** `REC-06` proves IK was accurate (`dXY = 9.4 mm`) and the root cause was `GRIPPER_SLIP_FAULT`.

## Next Actions
- Use `candidate/controller/mission_controller.py` (Python, `mode: "command"` in `candidate/atlas.config.json`).
- Optimize `simTime` and `commandCount` safely (`speedScale <= 1.0`, minimal collision-free waypoints) and validate with `npm run validate -- --level 2`.
