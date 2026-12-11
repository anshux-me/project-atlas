"""
PROJECT ATLAS — Level 1 Mission Controller (Python)

Implements dynamic perception, 3D collision-free joint-space trajectory planning,
and gripper slip fault recovery for the ATLAS-6R robot arm.
"""

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient  # noqa: E402


def _joint_dist(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _solve_ik_for_pose(
    client: AtlasClient, position: List[float], yaw: float, seed_joints: List[float]
) -> Optional[List[float]]:
    pose_res = client.create_top_down_pose(position, yaw)
    pose = pose_res.get("data", pose_res)
    res = client.solve_ik(pose, {"seedJoints": seed_joints})
    if not res.get("ok"):
        return None
    data = res["data"]
    if "joints" in data and data["joints"]:
        return data["joints"]
    if "branches" in data and data["branches"]:
        first = data["branches"][0]
        return first["joints"] if isinstance(first, dict) else first
    if "solutions" in data and data["solutions"]:
        return data["solutions"][0]
    return None


def _is_segment_clear(
    client: AtlasClient, from_joints: List[float], to_joints: List[float]
) -> bool:
    res = client.check_collision({"fromJoints": from_joints, "toJoints": to_joints})
    if not res.get("ok"):
        return False
    return not res["data"].get("colliding", True)


def _generate_candidate_waypoints(
    start_pos: List[float], goal_pos: List[float]
) -> List[List[float]]:
    """Generate 3D candidate intermediate waypoints for obstacle avoidance."""
    mid_x = 0.5 * (start_pos[0] + goal_pos[0])
    mid_y = 0.5 * (start_pos[1] + goal_pos[1])
    candidates: List[List[float]] = []

    # 1. Elevated over-the-top waypoints
    for z in (0.45, 0.58, 0.72, 0.85):
        candidates.append([mid_x, mid_y, z])
        candidates.append([start_pos[0], start_pos[1], z])
        candidates.append([goal_pos[0], goal_pos[1], z])

    # 2. Lateral / radial detours around obstacles (e.g. tall pillar or inner block)
    for z in (0.30, 0.45, 0.60, 0.72):
        for x in (0.15, 0.25, 0.38, 0.50, 0.62):
            for y in (-0.55, -0.36, -0.18, 0.0, 0.18, 0.36, 0.55):
                candidates.append([x, y, z])

    return candidates


def _plan_path(
    client: AtlasClient,
    start_joints: List[float],
    start_pos: List[float],
    goal_pos: List[float],
    goal_yaw: float,
) -> List[List[float]]:
    """Plan a collision-free joint-space path from start_joints to goal_pos."""
    goal_joints = _solve_ik_for_pose(client, goal_pos, goal_yaw, start_joints)
    if goal_joints is None:
        raise RuntimeError(f"IK failed for goal position {goal_pos} (yaw={goal_yaw:.3f})")

    # Direct path check
    if _is_segment_clear(client, start_joints, goal_joints):
        return [goal_joints]

    # Single-waypoint search
    candidates = _generate_candidate_waypoints(start_pos, goal_pos)
    best_path: Optional[List[List[float]]] = None
    best_cost = float("inf")

    valid_midpoints: List[Tuple[List[float], List[float], float]] = []
    for wp in candidates:
        wp_joints = _solve_ik_for_pose(client, wp, goal_yaw, start_joints)
        if wp_joints is None:
            continue
        if not _is_segment_clear(client, start_joints, wp_joints):
            continue
        cost_1 = _joint_dist(start_joints, wp_joints)
        valid_midpoints.append((wp, wp_joints, cost_1))

        # Re-solve goal IK seeded from wp_joints for branch consistency
        g_joints = _solve_ik_for_pose(client, goal_pos, goal_yaw, wp_joints) or goal_joints
        if _is_segment_clear(client, wp_joints, g_joints):
            total_cost = cost_1 + _joint_dist(wp_joints, g_joints)
            if total_cost < best_cost:
                best_cost = total_cost
                best_path = [wp_joints, g_joints]

    if best_path is not None:
        return best_path

    # Two-waypoint search if single-waypoint failed
    valid_midpoints.sort(key=lambda item: item[2] + _joint_dist(item[1], goal_joints))
    for _, wp1_j, c1 in valid_midpoints[:15]:
        for wp2, _, _ in valid_midpoints[:25]:
            wp2_j = _solve_ik_for_pose(client, wp2, goal_yaw, wp1_j)
            if wp2_j is None:
                continue
            if not _is_segment_clear(client, wp1_j, wp2_j):
                continue
            g_joints = _solve_ik_for_pose(client, goal_pos, goal_yaw, wp2_j) or goal_joints
            if _is_segment_clear(client, wp2_j, g_joints):
                total_cost = c1 + _joint_dist(wp1_j, wp2_j) + _joint_dist(wp2_j, g_joints)
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_path = [wp1_j, wp2_j, g_joints]

    if best_path is not None:
        return best_path

    raise RuntimeError(f"No collision-free path found from {start_pos} to {goal_pos}")


def _execute_path(
    client: AtlasClient, path: List[List[float]], speed_scale: float = 0.85
) -> None:
    if len(path) > 1:
        client.set_planned_path(path)
    for joints in path:
        res = client.move_joints(joints, {"speedScale": speed_scale})
        if not res.get("ok"):
            raise RuntimeError(f"move_joints failed: {res.get('code')} - {res.get('message')}")


def _move_to_safely(
    client: AtlasClient, goal_pos: List[float], goal_yaw: float, speed_scale: float = 0.85
) -> None:
    state = client.get_robot_state()["data"]
    start_joints = state["joints"]
    start_pos = state["endEffectorPose"]["position"]
    path = _plan_path(client, start_joints, start_pos, goal_pos, goal_yaw)
    _execute_path(client, path, speed_scale=speed_scale)


def _grasp_with_recovery(client: AtlasClient, object_id: str, max_attempts: int = 3) -> None:
    for attempt in range(1, max_attempts + 1):
        res = client.close_gripper()
        grip = client.inspect_gripper()["data"]
        if res.get("ok") and grip.get("holdingObjectId") == object_id:
            return

        print(
            f"[controller] Grasp attempt {attempt} failed "
            f"(code={res.get('code')}, holding={grip.get('holdingObjectId')}). Recovering..."
        )
        client.open_gripper()
        obj_pose = client.get_object_pose(object_id)["data"]
        pos = obj_pose["position"]
        yaw = obj_pose.get("yaw", 0.0)
        _move_to_safely(client, [pos[0], pos[1], pos[2] + 0.10], yaw, speed_scale=0.6)
        _move_to_safely(client, [pos[0], pos[1], pos[2]], yaw, speed_scale=0.4)

    raise RuntimeError(f"Failed to grasp {object_id} after {max_attempts} attempts")


def run_mission(client: AtlasClient) -> None:
    env = client.scan_environment()["data"]
    print(f"[controller] Starting scenario: {env['scenarioId']}")

    target_id = "EM-01"
    obj_pose = client.get_object_pose(target_id)["data"]
    obj_pos = obj_pose["position"]
    obj_yaw = obj_pose.get("yaw", 0.0)

    dest = env["destination"]
    dest_pos = dest["position"]
    dest_yaw = dest.get("yaw", obj_yaw)

    # 1. Move above object, then descend to grasp
    pre_grasp = [obj_pos[0], obj_pos[1], obj_pos[2] + 0.10]
    _move_to_safely(client, pre_grasp, obj_yaw, speed_scale=1.0)
    _move_to_safely(client, [obj_pos[0], obj_pos[1], obj_pos[2]], obj_yaw, speed_scale=0.75)

    # 2. Grasp with slip recovery
    _grasp_with_recovery(client, target_id)

    # 3. Retreat upward, then transport to pre-release above Station B
    _move_to_safely(client, [obj_pos[0], obj_pos[1], obj_pos[2] + 0.12], obj_yaw, speed_scale=1.0)
    release_z = dest_pos[2] + 0.015
    pre_release = [dest_pos[0], dest_pos[1], release_z + 0.10]
    _move_to_safely(client, pre_release, dest_yaw, speed_scale=1.0)

    # 4. Descend to safe release height and open gripper
    _move_to_safely(client, [dest_pos[0], dest_pos[1], release_z], dest_yaw, speed_scale=0.75)
    client.open_gripper()

    # 5. Retreat upward
    _move_to_safely(client, pre_release, dest_yaw, speed_scale=1.0)

    status = client.get_mission_status()["data"]
    print(f"[controller] Mission status: {status}")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        try:
            run_mission(atlas)
        except Exception as exc:
            print(f"[controller] ERROR: {exc}", flush=True)
            raise
