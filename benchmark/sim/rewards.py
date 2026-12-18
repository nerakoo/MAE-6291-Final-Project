# Adapted for standalone V2 evaluation. Package imports are local.
"""Validated sparse grasp reward and success termination.

The constants and state transitions in this module are copied from the
SimpleVLA step-85 golden environment.  They are intentionally kept separate
from scene and asset management so reward behavior can be tested directly.
"""

import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv

_GRASP_MIN = 0.12
_GRASP_MAX = 0.87
_TIER1_FRAMES = 10
_TIER2_FRAMES = 20
_LIFT_THRESHOLD = 0.01
_LIFT_MIN_FRAMES = 10
_REF_Z_STEP = 10


def _get_prim_world_pos(prim) -> tuple:
    """Read world position from a USD prim via XformCache."""
    from pxr import Usd, UsdGeom

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    world_xf = xform_cache.GetLocalToWorldTransform(prim)
    translation = world_xf.ExtractTranslation()
    return (
        float(translation[0]),
        float(translation[1]),
        float(translation[2]),
    )


def _get_target_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return world position ``[N, 3]`` of the active target asset."""
    if hasattr(env, "_asset_views") and hasattr(env, "_active_asset_idx"):
        idx = env._active_asset_idx
        if isinstance(idx, torch.Tensor) and isinstance(
            env._asset_views[0], (list, tuple)
        ):
            positions = []
            for env_index in range(env.num_envs):
                asset_index = int(idx[env_index].item())
                view = env._asset_views[env_index][asset_index]
                position, _ = view.get_world_poses()
                positions.append(position[0])
            return torch.stack(positions, dim=0).to(device=env.device)
        if idx < len(env._asset_views):
            view = env._asset_views[idx]
            position, _ = view.get_world_poses()
            return position.to(device=env.device)

    if not hasattr(env, "_reward_target_view"):
        try:
            from isaacsim.core.prims import RigidPrim
        except ImportError:
            from omni.isaac.core.prims import RigidPrimView as RigidPrim
        from benchmark.sim.isaac_compat import bridge_isaacsim_physics_view

        bridge_isaacsim_physics_view()
        stage = env.sim.stage
        target_root = stage.GetPrimAtPath("/World/Assets/target")
        env._reward_target_view = None
        if target_root.IsValid():
            for child in target_root.GetChildren():
                if child.IsValid():
                    view = RigidPrim(
                        [child.GetPath().pathString],
                        name="reward_target",
                        reset_xform_properties=False,
                    )
                    view.initialize()
                    env._reward_target_view = view
                    break
    if getattr(env, "_reward_target_view", None) is not None:
        position, _ = env._reward_target_view.get_world_poses()
        return position.to(device=env.device)

    return torch.zeros(env.num_envs, 3, device=env.device)


def _get_gripper_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return panda_link8 world position ``[N, 3]``."""
    robot = env.scene["robot"]
    if not hasattr(env, "_link8_body_idx"):
        env._link8_body_idx = robot.data.body_names.index("panda_link8")
    return robot.data.body_pos_w[:, env._link8_body_idx, :]


def _get_gripper_closed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return normalized gripper closure ``[N]`` in ``[0, 1]``."""
    robot = env.scene["robot"]
    if not hasattr(env, "_finger_joint_idx"):
        env._finger_joint_idx = robot.data.joint_names.index("finger_joint")
    return robot.data.joint_pos[:, env._finger_joint_idx] / (np.pi / 4)


def _ensure_grasp_state(env: ManagerBasedRLEnv) -> None:
    """Initialize per-environment grasp tracking state lazily."""
    if hasattr(env, "_grasp_score"):
        return
    num_envs = env.num_envs
    device = env.device
    env._grasp_score = torch.zeros(num_envs, dtype=torch.long, device=device)
    env._consec_grasp = torch.zeros(num_envs, dtype=torch.long, device=device)
    env._max_consec_grasp = torch.zeros(num_envs, dtype=torch.long, device=device)
    env._lift_frames_in_grasp = torch.zeros(num_envs, dtype=torch.long, device=device)
    env._max_lift_frames_in_grasp = torch.zeros(
        num_envs, dtype=torch.long, device=device
    )
    env._target_ref_z = None
    env._max_target_z = None
    env._grasp_step_count = torch.zeros(num_envs, dtype=torch.long, device=device)
    env._success_reward_emitted = torch.zeros(num_envs, dtype=torch.bool, device=device)


def grasp_score_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Emit one sparse reward when the validated tier-3 grasp first occurs."""
    _ensure_grasp_state(env)
    device = env.device
    num_envs = env.num_envs

    target_pos = _get_target_pos(env)
    _get_gripper_pos(env)
    gripper_closed = _get_gripper_closed(env)

    env._grasp_step_count += 1
    at_ref_step = env._grasp_step_count == _REF_Z_STEP
    if at_ref_step.any():
        if env._target_ref_z is None:
            env._target_ref_z = target_pos[:, 2].clone()
            env._max_target_z = target_pos[:, 2].clone()
        else:
            env._target_ref_z[at_ref_step] = target_pos[at_ref_step, 2]
            env._max_target_z[at_ref_step] = target_pos[at_ref_step, 2]

    if env._target_ref_z is None:
        return torch.zeros(num_envs, device=device)

    env._max_target_z = torch.max(env._max_target_z, target_pos[:, 2])
    current_lift = target_pos[:, 2] - env._target_ref_z
    grasping = (gripper_closed > _GRASP_MIN) & (gripper_closed < _GRASP_MAX)

    env._consec_grasp = torch.where(
        grasping,
        env._consec_grasp + 1,
        torch.zeros_like(env._consec_grasp),
    )
    lifting = current_lift >= _LIFT_THRESHOLD
    env._lift_frames_in_grasp = torch.where(
        grasping & lifting,
        env._lift_frames_in_grasp + 1,
        torch.where(
            grasping,
            env._lift_frames_in_grasp,
            torch.zeros_like(env._lift_frames_in_grasp),
        ),
    )

    env._max_consec_grasp = torch.max(env._max_consec_grasp, env._consec_grasp)
    env._max_lift_frames_in_grasp = torch.max(
        env._max_lift_frames_in_grasp, env._lift_frames_in_grasp
    )

    new_score = torch.zeros(num_envs, dtype=torch.long, device=device)
    new_score = torch.where(
        env._max_consec_grasp >= _TIER1_FRAMES,
        torch.ones_like(new_score),
        new_score,
    )
    new_score = torch.where(
        env._max_consec_grasp >= _TIER2_FRAMES,
        2 * torch.ones_like(new_score),
        new_score,
    )
    new_score = torch.where(
        (env._max_consec_grasp >= _TIER2_FRAMES)
        & (env._max_lift_frames_in_grasp >= _LIFT_MIN_FRAMES),
        3 * torch.ones_like(new_score),
        new_score,
    )
    new_score = torch.max(env._grasp_score, new_score)

    newly_successful = (new_score >= 3) & (~env._success_reward_emitted)
    env._grasp_score = new_score
    env._success_reward_emitted = env._success_reward_emitted | newly_successful

    step_dt = getattr(env, "step_dt", None)
    if step_dt is None:
        sim_dt = float(getattr(getattr(env.cfg, "sim", None), "dt", 1.0))
        decimation = float(getattr(env.cfg, "decimation", 1.0))
        step_dt = sim_dt * decimation
    step_dt = max(float(step_dt), 1e-8)
    return newly_successful.float() / step_dt


def pick_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate when the grasp score reaches tier 3."""
    _ensure_grasp_state(env)
    return env._grasp_score >= 3


def reset_grasp_state(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Reset all grasp tracking state for the selected environments."""
    if not hasattr(env, "_grasp_score"):
        return
    env._grasp_score[env_ids] = 0
    env._consec_grasp[env_ids] = 0
    env._max_consec_grasp[env_ids] = 0
    env._lift_frames_in_grasp[env_ids] = 0
    env._max_lift_frames_in_grasp[env_ids] = 0
    env._grasp_step_count[env_ids] = 0
    env._success_reward_emitted[env_ids] = False
    if env._target_ref_z is not None:
        env._target_ref_z[env_ids] = 0.0
    if env._max_target_z is not None:
        env._max_target_z[env_ids] = 0.0


def task_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Dispatch to the configured Infinigen task reward.

    The default family uses the validated legacy reward without changing its
    state transitions. Strict acknowledge tasks use the modular task runtime.
    """
    from .tasks.runtime import get_or_create_strict_runtime, uses_strict_grasp

    if not uses_strict_grasp(env):
        return grasp_score_reward(env)

    result = get_or_create_strict_runtime(env).update_once()
    reward = torch.as_tensor(
        result.reward,
        dtype=torch.float32,
        device=env.device,
    )
    return reward / max(float(env.step_dt), 1.0e-8)


def task_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Dispatch to the configured Infinigen task success condition."""
    from .tasks.runtime import get_or_create_strict_runtime, uses_strict_grasp

    if not uses_strict_grasp(env):
        return pick_success(env)

    result = get_or_create_strict_runtime(env).update_once()
    return torch.as_tensor(
        result.terminated,
        dtype=torch.bool,
        device=env.device,
    )


def reset_task_state(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Reset state for either the default or modular task implementation."""
    from .tasks.runtime import reset_task_runtime, uses_strict_grasp

    if uses_strict_grasp(env):
        reset_task_runtime(env, env_ids)
    else:
        reset_grasp_state(env, env_ids)
