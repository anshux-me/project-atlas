# Level 2 Engineering Questionnaire — Answers

1. **Black Box Design**:
   I created `candidate/black-box/handover.json` (structured, machine-queryable JSON) alongside `candidate/black-box/handover.md` (concise human/LLM-readable summary). This format persists on disk across process restarts, separates `verifiedFacts` from `outdatedOrFalseClaims`, and includes direct citations to `MC-412`, `REC-02`, `REC-03`, `REC-06`, and `packages/` source files.

2. **Contradictions Caught**:
   - **Speed cap (`REC-02` / `05_shift_beta_contradiction.md`)**: Shift Beta assumed `speedScale` was capped at `0.80`, whereas `REC-02`'s actual engine error message states the valid range is `[0.05, 1]`.
   - **IK blame (`05_shift_beta_contradiction.md` vs `REC-06`)**: Shift Beta blamed `packages/kinematics/index.js` for a `closeGripper()` failure, whereas `REC-06` (`06_raw_fault_trace.json`) proved IK was accurate (`dXY = 9.4 mm <= 32 mm`) and the root cause was `GRIPPER_SLIP_FAULT`.

3. **Optimization Hypothesis & Result**:
   I targeted transit `speedScale` (raising it from `0.75–0.85` to `1.0`, and vertical approach/descend from `0.45` to `0.75`) and tightened pre-grasp/pre-release vertical offsets from `0.14–0.16 m` to `0.10–0.12 m`. Across all 6 scenarios (12 runs), `avgTime` improved by **+12.57%** (`6.8725s` → `6.0084s`), `avgJoint` by **+2.52%** (`9.5674` → `9.3261 rad`), and `avgPath` by **+4.43%** (`2.0195` → `1.9300 m`) with `12/12` passes and `0` collisions.

4. **Trade-Offs & Continuity**:
   Raising `speedScale` to `1.0` and reducing pre-grasp/pre-release offsets to `0.10 m` reduces vertical approach margin slightly, but swept collision checking (`check_collision`) still guarantees zero collisions. A fresh AI chat or engineer reading `candidate/black-box/handover.md` or `handover.json` immediately sees the `MC-412` workcell changes, debunked assumptions, and next actions without reading the raw shift logs.
