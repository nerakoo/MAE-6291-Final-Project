# Adapted for standalone V2 evaluation. Package imports are local.
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Infinigen scene, Franka, camera, sensor, reward, and action configuration.

所有组件均已存在于 scene.usdc 中，spawn=None 直接复用。
"""

import math
import os

import gymnasium as gym
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
)
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass, noise

from benchmark.sim.isaac_compat import isaaclab_quat

from . import rewards as reward_terms
from .asset_layout import (
    DistractorPlacementConfig,
    LocalFootprint,
    choose_or_reuse_group_visible_indices,
    plan_sequential_asset_layout,
    select_visible_asset_indices,
)
from .asset_sampling import (
    select_static_weighted_target_index,
    static_asset_sampling_enabled,
)
from .grouping import GrpoGroupingMode, resolve_runtime_grpo_grouping_mode
from .init_franka import Set_Franka
from .scene_utils import startup_make_assets_interactive

CAMERA_HEIGHT = 288
CAMERA_WIDTH = 512
CAMERA_INTRINSIC_SCALE = CAMERA_WIDTH / 1280.0
CAMERA_HORIZONTAL_APERTURE = 5.376 * CAMERA_INTRINSIC_SCALE
CAMERA_VERTICAL_APERTURE = 3.024 * CAMERA_INTRINSIC_SCALE
EXTERNAL_CAMERA_FOCAL_LENGTH = 2.1 * CAMERA_INTRINSIC_SCALE
WRIST_CAMERA_FOCAL_LENGTH = 2.8 * CAMERA_INTRINSIC_SCALE


# ============ Scene ============


@configclass
class SceneCfg(InteractiveSceneCfg):
    # 占位：spawn 在 droid_task.py 中被设为 None（scene 已手动加载）
    scene_sublayer_loader = AssetBaseCfg(
        prim_path="/World/_SceneSublayer",
        spawn=sim_utils.UsdFileCfg(usd_path="PLACEHOLDER"),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    # scene.usdc 中已有灯光 /World/spehre，spawn 在运行时设为 None
    sphere_light = AssetBaseCfg(
        prim_path="/World/spehre",
        spawn=sim_utils.SphereLightCfg(intensity=5000),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -0.6, 0.7)),
    )

    # 机械臂（scene.usdc 中已有，spawn=None）
    robot = Set_Franka

    # 外部相机
    external_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/external_cam",
        height=CAMERA_HEIGHT,
        width=CAMERA_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=EXTERNAL_CAMERA_FOCAL_LENGTH,
            focus_distance=28.0,
            horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
            vertical_aperture=CAMERA_VERTICAL_APERTURE,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.05, 0.57, 0.66),
            rot=isaaclab_quat((-0.393, -0.195, 0.399, 0.805)),  # WXYZ
            convention="opengl",
        ),
    )

    # 腕部相机：env_file 在 run_policy.py:347 runtime 设 spawn=None；
    # 即使 class 定义 spawn=PinholeCameraCfg + offset，最终运行时也 spawn=None。
    # RLinf 直接 spawn=None 等价。
    wrist_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/robot/Gripper/Robotiq_2F_85/base_link/wrist_cam",
        height=CAMERA_HEIGHT,
        width=CAMERA_WIDTH,
        data_types=["rgb"],
        spawn=None,
    )

    # gripper 接触传感器
    gripper_target_contact_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/robot/Gripper/Robotiq_2F_85/base_link",
        update_period=0.0,
        history_length=1,
    )


# ============ Custom Gripper Action (搬运自 set_environment.py L290-310) ============


class BinaryJointPositionZeroToOneAction(BinaryJointPositionAction):
    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if actions.dtype == torch.bool:
            binary_mask = actions == 0
        else:
            binary_mask = actions > 0.5
        self._processed_actions = torch.where(
            binary_mask, self._close_command, self._open_command
        )
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._clip[:, :, 0],
                max=self._clip[:, :, 1],
            )


@configclass
class BinaryJointPositionZeroToOneActionCfg(BinaryJointPositionActionCfg):
    class_type = BinaryJointPositionZeroToOneAction


# ============ Observation ============


def arm_joint_pos(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    robot = env.scene[asset_cfg.name]
    joint_names = [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
    ]
    joint_indices = [
        i for i, name in enumerate(robot.data.joint_names) if name in joint_names
    ]
    return robot.data.joint_pos[:, joint_indices]


def gripper_pos(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    robot = env.scene[asset_cfg.name]
    joint_names = ["finger_joint"]
    joint_indices = [
        i for i, name in enumerate(robot.data.joint_names) if name in joint_names
    ]
    joint_pos = robot.data.joint_pos[:, joint_indices]
    return joint_pos / (np.pi / 4)


def target_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("gripper_target_contact_sensor"),
):
    """检测 gripper 是否接触到 target 物体。三级 fallback。"""
    sensor = env.scene[sensor_cfg.name]
    candidates = []
    data = sensor.data
    for attr in (
        "contact_prim_paths",
        "contacting_prim_paths",
        "collision_prim_paths",
        "prim_paths",
        "hit_prim_paths",
    ):
        if hasattr(data, attr):
            candidates.append(getattr(data, attr))
    if len(candidates) > 0:
        flag = torch.zeros((env.num_envs,), dtype=torch.float32, device=env.device)
        for obj in candidates:
            try:
                if isinstance(obj, (list, tuple)):
                    paths = [str(x) for x in obj]
                else:
                    try:
                        paths = [str(x) for x in obj.reshape(-1)]
                    except Exception:
                        paths = [str(x) for x in obj]
                hit = any(
                    ("/World/Assets/target/" in p)
                    or ("/Assets/target/" in p)
                    or ("/Assets/pool" in p)  # matches /pool/ and /pool_env_N/
                    for p in paths
                )
                if hit:
                    flag[:] = 1.0
                    return flag
            except Exception:
                pass
        return flag
    for fattr in ("net_forces_w", "contact_forces_w", "forces_w"):
        if hasattr(data, fattr):
            forces = getattr(data, fattr)
            try:
                mags = torch.linalg.norm(forces, dim=-1)
                flag = (mags > 1e-3).any(dim=-1).to(torch.float32)
                return flag
            except Exception:
                break
    return torch.zeros((env.num_envs,), dtype=torch.float32, device=env.device)


@configclass
class ObservationCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        arm_joint_pos = ObsTerm(func=arm_joint_pos)
        gripper_pos = ObsTerm(
            func=gripper_pos, noise=noise.GaussianNoiseCfg(std=0.05), clip=(0, 1)
        )
        external_cam = ObsTerm(
            func=mdp.image,
            params={
                "sensor_cfg": SceneEntityCfg("external_cam"),
                "data_type": "rgb",
                "normalize": False,
            },
        )
        wrist_cam = ObsTerm(
            func=mdp.image,
            params={
                "sensor_cfg": SceneEntityCfg("wrist_cam"),
                "data_type": "rgb",
                "normalize": False,
            },
        )
        target_contact = ObsTerm(func=target_contact)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


def _is_multi_env_pool(env) -> bool:
    """Check if asset pool is in multi-env mode (list of lists)."""
    paths = getattr(env, "_asset_pool_paths", None)
    return paths is not None and len(paths) > 0 and isinstance(paths[0], list)


def randomize_active_asset(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """On reset, randomly pick one asset from pool onto the table, hide the rest.

    Supports both single-env (pool_paths = list[str]) and multi-env
    (pool_paths = list[list[str]]) modes.
    """
    import random as _random
    import sys

    debug_randomize = os.environ.get("DROID_RANDOMIZE_DEBUG") == "1"

    def _dbg(msg):
        if debug_randomize:
            print(f"[randomize_asset] {msg}", flush=True, file=sys.stderr)

    pool_paths = getattr(env, "_asset_pool_paths", None)
    if not pool_paths:
        return

    multi_env = _is_multi_env_pool(env)
    distractor_config = DistractorPlacementConfig.from_mapping(
        getattr(env, "_asset_distractor_config", None)
    )
    distractors_enabled = distractor_config.count > 0

    # ---- Lazy-init: RigidPrim views (PhysX API) + cached z_lift from USD ----
    if not hasattr(env, "_asset_views"):
        try:
            from isaacsim.core.prims import RigidPrim
        except ImportError:
            from omni.isaac.core.prims import RigidPrimView as RigidPrim
        from benchmark.sim.isaac_compat import bridge_isaacsim_physics_view

        bridge_isaacsim_physics_view()
        import omni.usd

        _stage = omni.usd.get_context().get_stage()

        def _read_z_lift(prim_path):
            """Read custom:z_lift from USD prim, return 0.0 if not found."""
            p = _stage.GetPrimAtPath(prim_path)
            if p.IsValid() and p.HasAttribute("custom:z_lift"):
                return float(p.GetAttribute("custom:z_lift").Get())
            return 0.0

        def _read_static_sampling_metadata(prim_path):
            prim = _stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                raise RuntimeError(
                    f"Cannot read static sampling metadata for {prim_path}"
                )

            def _read(name, default):
                attribute = prim.GetAttribute(name)
                if not attribute or not attribute.IsValid():
                    return default
                value = attribute.Get()
                return default if value is None else value

            weight = float(_read("custom:rlinf_static_sampling_weight", 1.0))
            mandatory = bool(_read("custom:rlinf_static_sampling_mandatory", False))
            coverage_rounds = int(
                _read("custom:rlinf_static_sampling_coverage_rounds", 0)
            )
            if not math.isfinite(weight) or weight <= 0:
                raise RuntimeError(
                    f"Asset prim {prim_path} has invalid static sampling weight"
                )
            if coverage_rounds < 0:
                raise RuntimeError(
                    f"Asset prim {prim_path} has invalid coverage rounds"
                )
            return weight, mandatory, coverage_rounds

        def _read_local_footprint(prim_path):
            from pxr import Usd, UsdGeom

            prim = _stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                raise RuntimeError(
                    f"Cannot compute footprint for missing asset prim {prim_path}"
                )
            local_bounds = (
                UsdGeom.BBoxCache(
                    Usd.TimeCode.Default(),
                    [UsdGeom.Tokens.default_],
                )
                .ComputeUntransformedBound(prim)
                .ComputeAlignedBox()
            )
            local_min = local_bounds.GetMin()
            local_max = local_bounds.GetMax()
            scale_attr = prim.GetAttribute("custom:scale_min")
            scale = (
                float(scale_attr.Get())
                if scale_attr.IsValid() and scale_attr.Get() is not None
                else 1.0
            )
            try:
                return LocalFootprint(
                    min_x_m=float(local_min[0]) * scale,
                    min_y_m=float(local_min[1]) * scale,
                    max_x_m=float(local_max[0]) * scale,
                    max_y_m=float(local_max[1]) * scale,
                )
            except ValueError as exc:
                raise RuntimeError(
                    f"Invalid XY footprint for asset prim {prim_path}: {exc}"
                ) from exc

        if multi_env:
            n_envs = len(pool_paths)
            n_assets = len(pool_paths[0])
            if (
                distractors_enabled
                and n_assets < distractor_config.total_visible_assets
            ):
                raise RuntimeError(
                    f"Asset pool contains {n_assets} assets per environment, but "
                    f"{distractor_config.total_visible_assets} are required for "
                    f"{distractor_config.count} distractors"
                )
            _dbg(f"lazy-init {n_envs}×{n_assets} RigidPrim views (multi-env)...")
            env._asset_views = []  # [num_envs][num_assets] RigidPrim
            env._asset_z_lifts = []  # [num_envs][num_assets] float
            env._asset_hidden_positions = []  # [num_envs][num_assets] tensor [3]
            env._asset_static_sampling_weights = []
            env._asset_static_mandatory_indices = []
            env._asset_static_coverage_rounds = []
            if distractors_enabled:
                env._asset_local_footprints = []
            for e in range(n_envs):
                env_views = []
                env_zlifts = []
                env_hidden_positions = []
                env_footprints = []
                env_weights = []
                env_mandatory_indices = []
                env_coverage_rounds = set()
                for a in range(n_assets):
                    view = RigidPrim(
                        [pool_paths[e][a]],
                        name=f"pool_env{e}_asset_{a}",
                        reset_xform_properties=False,
                    )
                    view.initialize()
                    pos, _ = view.get_world_poses()
                    env_views.append(view)
                    env_zlifts.append(_read_z_lift(pool_paths[e][a]))
                    env_hidden_positions.append(
                        pos[0].detach().clone().to(device=env.device)
                    )
                    weight, mandatory, coverage_rounds = _read_static_sampling_metadata(
                        pool_paths[e][a]
                    )
                    env_weights.append(weight)
                    if mandatory:
                        env_mandatory_indices.append(a)
                    env_coverage_rounds.add(coverage_rounds)
                    if distractors_enabled:
                        env_footprints.append(_read_local_footprint(pool_paths[e][a]))
                env._asset_views.append(env_views)
                env._asset_z_lifts.append(env_zlifts)
                env._asset_hidden_positions.append(env_hidden_positions)
                env._asset_static_sampling_weights.append(env_weights)
                env._asset_static_mandatory_indices.append(env_mandatory_indices)
                nonzero_rounds = env_coverage_rounds - {0}
                if len(nonzero_rounds) > 1:
                    raise RuntimeError(
                        "One local asset pool has inconsistent static mandatory "
                        f"coverage rounds: {sorted(nonzero_rounds)}"
                    )
                env._asset_static_coverage_rounds.append(next(iter(nonzero_rounds), 0))
                if distractors_enabled:
                    env._asset_local_footprints.append(env_footprints)
            env._active_asset_idx = torch.zeros(
                n_envs, dtype=torch.long, device=env.device
            )
            env._active_caption = ["object"] * n_envs
            if distractors_enabled:
                env._active_distractor_indices = [[] for _ in range(n_envs)]
                env._visible_asset_indices = [[] for _ in range(n_envs)]
                env._asset_layout_placements = [[] for _ in range(n_envs)]
            _dbg(f"z_lifts sample env0: {env._asset_z_lifts[0][:5]}")
        else:
            N = len(pool_paths)
            if distractors_enabled and N < distractor_config.total_visible_assets:
                raise RuntimeError(
                    f"Asset pool contains {N} assets, but "
                    f"{distractor_config.total_visible_assets} are required for "
                    f"{distractor_config.count} distractors"
                )
            _dbg(f"lazy-init {N} RigidPrim views...")
            env._asset_views = []  # [num_assets] RigidPrim
            env._asset_z_lifts = []  # [num_assets] float
            env._asset_hidden_positions = []  # [num_assets] tensor [3]
            env._asset_static_sampling_weights = []
            env._asset_static_mandatory_indices = []
            env._asset_static_coverage_rounds = 0
            if distractors_enabled:
                env._asset_local_footprints = []
            for i, path in enumerate(pool_paths):
                view = RigidPrim(
                    [path],
                    name=f"pool_asset_{i}",
                    reset_xform_properties=False,
                )
                view.initialize()
                pos, _ = view.get_world_poses()
                env._asset_views.append(view)
                env._asset_z_lifts.append(_read_z_lift(path))
                env._asset_hidden_positions.append(
                    pos[0].detach().clone().to(device=env.device)
                )
                weight, mandatory, coverage_rounds = _read_static_sampling_metadata(
                    path
                )
                env._asset_static_sampling_weights.append(weight)
                if mandatory:
                    env._asset_static_mandatory_indices.append(i)
                if coverage_rounds:
                    if (
                        env._asset_static_coverage_rounds
                        and env._asset_static_coverage_rounds != coverage_rounds
                    ):
                        raise RuntimeError(
                            "Asset pool has inconsistent static mandatory "
                            "coverage rounds"
                        )
                    env._asset_static_coverage_rounds = coverage_rounds
                if distractors_enabled:
                    env._asset_local_footprints.append(_read_local_footprint(path))
            if distractors_enabled:
                env._active_distractor_indices = []
                env._visible_asset_indices = []
                env._asset_layout_placements = []
            _dbg(f"z_lifts: {env._asset_z_lifts[:5]}")
        if distractors_enabled:
            footprints_sample = (
                env._asset_local_footprints[0][:5]
                if multi_env
                else env._asset_local_footprints[:5]
            )
            _dbg(f"footprints sample: {footprints_sample}")
        _dbg("lazy-init done")

    captions = getattr(env, "_asset_pool_captions", [])
    table_bounds_all = getattr(env, "_asset_table_bounds", None)

    keep_all = os.environ.get("TEST_KEEP_ALL_ASSETS") == "1"
    multi_target_by_env = os.environ.get("TEST_MULTI_TARGET_BY_ENV") == "1"
    nested_captions = bool(captions) and isinstance(captions[0], list)
    sparse_multi_target_pool = (
        multi_env
        and bool(pool_paths)
        and all(isinstance(paths, list) and len(paths) == 1 for paths in pool_paths)
        and (
            (nested_captions and len(captions) >= len(pool_paths))
            or (not nested_captions and len(captions) >= len(pool_paths))
        )
    )
    envfile_asset_layout = os.environ.get("TEST_ENVFILE_ASSET_LAYOUT") == "1"
    fixed_eval_asset_layout = os.environ.get("RLINF_FIXED_EVAL_ASSET_LAYOUT") == "1"
    preplaced_assets = os.environ.get("TEST_PREPLACE_ACTIVE_ASSETS") == "1"
    # env_file params (run_policy.py:230-249, Assets_loader.py:486-568):
    # rows = ceil(sqrt(n)), cols = ceil(n / rows), jitter_ratio=0.2
    # For n=3 (1 target + 2 distractor): rows=2, cols=2 → 2x2 grid (4 cells)
    _JITTER_RATIO = 0.2

    def _build_shuffled_cells(tb, rng, n_assets):
        """Dynamic grid sized to n_assets, random shuffled. Matches env_file."""
        import math as _math

        rows = max(1, _math.ceil(_math.sqrt(n_assets)))
        cols = max(1, _math.ceil(n_assets / rows))
        min_x, max_x = tb[0], tb[3]
        min_y, max_y = tb[1], tb[4]
        width = max_x - min_x
        length = max_y - min_y
        cw = width / cols
        cl = length / rows
        cells = []
        for i in range(cols):
            for j in range(rows):
                cx = min_x + (i + 0.5) * cw
                cy = min_y + (j + 0.5) * cl
                cells.append((cx, cy, cw, cl))
        rng.shuffle(cells)
        return cells

    def _dump_active_asset(
        env_i,
        asset_i,
        caption,
        x,
        y,
        z,
        z_lift,
        layout,
        zrot=None,
        world_aabb_xy=None,
        placement_bounds_xy=None,
    ):
        if os.environ.get("TEST_DUMP_SCENE_POSES") != "1":
            return
        import json

        row = {
            "label": os.environ.get("RLINF_DIAG_LABEL", "rlinf"),
            "proc_index": getattr(env, "_rlinf_proc_index", None),
            "env_i": int(env_i) if env_i is not None else None,
            "kind": "active_asset",
            "asset_idx": int(asset_i),
            "caption": caption,
            "layout": layout,
            "world_translation": [float(x), float(y), float(z)],
            "z_lift": float(z_lift),
        }
        if zrot is not None:
            row["zrot_rad"] = float(zrot)
        if world_aabb_xy is not None:
            row["world_aabb_xy"] = [float(value) for value in world_aabb_xy]
        if placement_bounds_xy is not None:
            row["placement_bounds_xy"] = [float(value) for value in placement_bounds_xy]
        text = json.dumps(row, sort_keys=True)
        dump_path = os.environ.get("TEST_DUMP_SCENE_POSES_PATH")
        if dump_path:
            with open(dump_path, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        else:
            print(f"[droid_env_cfg] active_asset {text}", flush=True)

    def _hidden_pos(env_i, asset_i):
        if hasattr(env, "_asset_hidden_positions"):
            if multi_env:
                pos = env._asset_hidden_positions[int(env_i)][int(asset_i)]
            else:
                pos = env._asset_hidden_positions[int(asset_i)]
            return pos.to(device=env.device, dtype=torch.float32).reshape(1, 3)
        return torch.tensor([[0.0, 0.0, -10.0]], device=env.device)

    def _caption_for(env_i, asset_i):
        """Return the category name carried by the legacy caption channel."""
        if nested_captions:
            env_caps = captions[int(env_i)] if int(env_i) < len(captions) else []
            if env_caps and int(asset_i) < len(env_caps):
                category = env_caps[int(asset_i)]
            else:
                category = None
        elif sparse_multi_target_pool:
            category = captions[int(env_i)] if int(env_i) < len(captions) else None
        else:
            category = (
                captions[int(asset_i)] if int(asset_i) < len(captions) else None
            )
        if not isinstance(category, str) or not category.strip():
            raise RuntimeError(
                "Active asset category metadata is missing for "
                f"env={int(env_i)}, asset={int(asset_i)}"
            )
        return category

    def _asset_rng_seed(env_i):
        try:
            base_seed = int(os.environ.get("TEST_ASSET_RNG_SEED", "20260524"))
        except ValueError:
            base_seed = 20260524
        if getattr(env, "_collection_layout_seeds", None):
            from .collection_support import collection_layout_seed_for

            base_seed = collection_layout_seed_for(env, env_i)
        try:
            proc_index = int(getattr(env, "_rlinf_proc_index", 0) or 0)
        except (TypeError, ValueError):
            proc_index = 0
        return base_seed + proc_index * 100_003 + int(env_i) * 1_009

    def _rng_for_env(env_i):
        """Use per-proc/per-env RNGs so reset seeding cannot sync all procs."""
        if fixed_eval_asset_layout:
            return _random.Random(_asset_rng_seed(env_i))

        n_rngs = len(pool_paths) if multi_env else 1
        rngs = getattr(env, "_asset_rngs", None)
        if rngs is None or len(rngs) != n_rngs:
            rngs = []
            for local_env_i in range(n_rngs):
                seed = _asset_rng_seed(local_env_i)
                rngs.append(_random.Random(seed))
            env._asset_rngs = rngs
            _dbg(
                f"initialized {n_rngs} asset RNGs "
                f"fixed_eval_asset_layout={fixed_eval_asset_layout}"
            )
        return rngs[int(env_i) if multi_env else 0]

    def _place_target_and_distractors(
        *,
        env_i,
        target_index,
        views,
        z_lifts,
        footprints,
        table_bounds,
        rng,
        visible_indices=None,
    ):
        if table_bounds is None:
            raise RuntimeError(
                "Visible distractors require valid table placement bounds"
            )
        if visible_indices is None:
            try:
                visible_indices = select_visible_asset_indices(
                    pool_size=len(views),
                    target_index=target_index,
                    distractor_count=distractor_config.count,
                    rng=rng,
                )
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
        else:
            visible_indices = [int(index) for index in visible_indices]
            expected_count = distractor_config.total_visible_assets
            if (
                len(visible_indices) != expected_count
                or not visible_indices
                or visible_indices[0] != int(target_index)
                or len(set(visible_indices)) != len(visible_indices)
                or any(index < 0 or index >= len(views) for index in visible_indices)
            ):
                raise RuntimeError(
                    "Shared GRPO visible asset indices are invalid for the "
                    "current target/distractor configuration"
                )
        distractor_indices = visible_indices[1:]
        ordered_footprints = [
            footprints[asset_index] for asset_index in visible_indices
        ]
        poses = plan_sequential_asset_layout(
            table_xy_bounds=(
                table_bounds[0],
                table_bounds[1],
                table_bounds[3],
                table_bounds[4],
            ),
            footprints=ordered_footprints,
            rng=rng,
            config=distractor_config,
        )
        pose_by_asset = dict(zip(visible_indices, poses, strict=True))
        view_env_i = int(env_i) if multi_env else None
        caption_env_i = int(env_i) if multi_env else 0
        zero_vel = torch.zeros(1, 6, device=env.device)

        for asset_index, view in enumerate(views):
            pose = pose_by_asset.get(asset_index)
            if pose is None:
                view.set_world_poses(positions=_hidden_pos(view_env_i, asset_index))
                view.set_velocities(zero_vel)
                continue

            z_lift = float(z_lifts[asset_index])
            z_m = float(table_bounds[2]) + max(z_lift, 0.0) + 0.005
            half_yaw = 0.5 * pose.yaw_rad
            position = torch.tensor(
                [[pose.x_m, pose.y_m, z_m]],
                device=env.device,
                dtype=torch.float32,
            )
            orientation = torch.tensor(
                [
                    [
                        math.cos(half_yaw),
                        0.0,
                        0.0,
                        math.sin(half_yaw),
                    ]
                ],
                device=env.device,
                dtype=torch.float32,
            )
            view.set_world_poses(
                positions=position,
                orientations=orientation,
            )
            view.set_velocities(zero_vel)
            role = "target" if asset_index == int(target_index) else "distractor"
            _dump_active_asset(
                view_env_i,
                asset_index,
                _caption_for(caption_env_i, asset_index),
                pose.x_m,
                pose.y_m,
                z_m,
                z_lift,
                f"sequential_{role}",
                zrot=pose.yaw_rad,
                world_aabb_xy=(
                    pose.world_aabb.min_x_m,
                    pose.world_aabb.min_y_m,
                    pose.world_aabb.max_x_m,
                    pose.world_aabb.max_y_m,
                ),
                placement_bounds_xy=(
                    table_bounds[0],
                    table_bounds[1],
                    table_bounds[3],
                    table_bounds[4],
                ),
            )
            _dbg(
                f"env{caption_env_i} {role} asset{asset_index}: "
                f"pos=({pose.x_m:.3f},{pose.y_m:.3f},{z_m:.3f}) "
                f"yaw={pose.yaw_rad:.2f}"
            )

        layout_records = [
            {
                "asset_index": asset_index,
                "role": "target" if order == 0 else "distractor",
                "x_m": pose.x_m,
                "y_m": pose.y_m,
                "yaw_rad": pose.yaw_rad,
                "aabb": (
                    pose.world_aabb.min_x_m,
                    pose.world_aabb.min_y_m,
                    pose.world_aabb.max_x_m,
                    pose.world_aabb.max_y_m,
                ),
            }
            for order, (asset_index, pose) in enumerate(
                zip(visible_indices, poses, strict=True)
            )
        ]
        if multi_env:
            env._active_distractor_indices[int(env_i)] = distractor_indices
            env._visible_asset_indices[int(env_i)] = visible_indices
            env._asset_layout_placements[int(env_i)] = layout_records
        else:
            env._active_distractor_indices = distractor_indices
            env._visible_asset_indices = visible_indices
            env._asset_layout_placements = layout_records

    if multi_env:
        # ---- Multi-env mode: per-env randomization ----
        n_env_slots = len(pool_paths)
        n_assets = len(pool_paths[0])
        zero_vel = torch.zeros(1, 6, device=env.device)
        grouping_mode = resolve_runtime_grpo_grouping_mode()
        group_asset_pool = grouping_mode is not GrpoGroupingMode.NONE
        vertical_group_asset_pool = grouping_mode is GrpoGroupingMode.VERTICAL
        try:
            grpo_group_size = int(os.environ.get("DROID_GRPO_GROUP_SIZE", "1"))
        except ValueError:
            grpo_group_size = 1
        grpo_group_size = max(1, grpo_group_size)
        rotation_mode = os.environ.get(
            "TEST_GRPO_GROUP_ASSET_ROTATION", "random"
        ).lower()
        reset_env_set = {int(e) for e in env_ids.tolist()}
        group_idx_cache = {}
        group_visible_idx_cache = {}

        if group_asset_pool:
            if not hasattr(env, "_grpo_group_asset_reset_count"):
                env._grpo_group_asset_reset_count = {}
            if not hasattr(env, "_grpo_group_current_asset_idx"):
                env._grpo_group_current_asset_idx = {}
            if not hasattr(env, "_grpo_group_current_visible_indices"):
                env._grpo_group_current_visible_indices = {}

        def _choose_group_asset_idx(group_i):
            if group_i in group_idx_cache:
                return group_idx_cache[group_i]

            if vertical_group_asset_pool:
                start = group_i
                stop = min(start + 1, n_env_slots)
            else:
                start = group_i * grpo_group_size
                stop = min(start + grpo_group_size, n_env_slots)
            full_group_reset = all(e in reset_env_set for e in range(start, stop))
            current = getattr(env, "_grpo_group_current_asset_idx", {})
            if not full_group_reset and group_i in current:
                idx = int(current[group_i])
            elif static_asset_sampling_enabled():
                metadata_env = min(start, len(pool_paths) - 1)
                weights = env._asset_static_sampling_weights[metadata_env]
                mandatory_indices = env._asset_static_mandatory_indices[metadata_env]
                coverage_rounds = env._asset_static_coverage_rounds[metadata_env]
                if len(weights) != n_assets:
                    raise RuntimeError(
                        "Static asset sampling metadata does not match the local "
                        f"pool size: weights={len(weights)}, assets={n_assets}"
                    )
                counters = getattr(env, "_grpo_group_asset_reset_count", {})
                count = int(counters.get(group_i, 0))
                idx = select_static_weighted_target_index(
                    reset_count=count,
                    weights=weights,
                    mandatory_indices=mandatory_indices,
                    coverage_rounds=coverage_rounds,
                    rng=_rng_for_env(metadata_env),
                )
                if bool(getattr(env, "_grpo_asset_sampling_advance", True)):
                    counters[group_i] = count + 1
                    env._grpo_group_asset_reset_count = counters
            elif rotation_mode == "round_robin":
                external_round = getattr(env, "_grpo_external_asset_round", None)
                if vertical_group_asset_pool and external_round is not None:
                    idx = int(external_round) % n_assets
                else:
                    counters = getattr(env, "_grpo_group_asset_reset_count", {})
                    count = int(counters.get(group_i, 0))
                    idx = count % n_assets
                    counters[group_i] = count + 1
                    env._grpo_group_asset_reset_count = counters
            else:
                group_rng_env = min(start, len(pool_paths) - 1)
                idx = _rng_for_env(group_rng_env).randint(0, n_assets - 1)

            current[group_i] = int(idx)
            env._grpo_group_current_asset_idx = current
            group_idx_cache[group_i] = int(idx)
            return int(idx)

        def _choose_horizontal_group_visible_indices(group_i, target_index):
            start = group_i * grpo_group_size
            stop = min(start + grpo_group_size, n_env_slots)
            full_group_reset = all(e in reset_env_set for e in range(start, stop))
            return choose_or_reuse_group_visible_indices(
                current_by_group=env._grpo_group_current_visible_indices,
                call_cache=group_visible_idx_cache,
                group_index=group_i,
                full_group_reset=full_group_reset,
                pool_size=n_assets,
                target_index=target_index,
                distractor_count=distractor_config.count,
                rng=_rng_for_env(min(start, n_env_slots - 1)),
            )

        for e in env_ids.tolist():
            v2_layouts = getattr(env, "_v2_layouts", None)
            if v2_layouts is not None and v2_layouts[e] is not None:
                # SFT v2: a planned multi-object layout (target + others).
                from .v2_support import place_v2_layout

                env._v2_hidden_pos = _hidden_pos  # reused to park assets for the replay render
                place_v2_layout(env, e, v2_layouts[e], _hidden_pos)
                continue
            rng = _rng_for_env(e)
            # TEST_MULTI_TARGET_BY_ENV=1: deterministic vector eval mapping.
            # For proc-local asset pools, env e evaluates asset e so JSON slot order
            # matches the vector env slot order. This avoids random target selection
            # when num_preload_assets > 1.
            #
            # TEST_KEEP_ALL_ASSETS=1: target is always idx 0 (deterministic for best128 eval),
            # all N assets placed visibly on shuffled 4x4 grid (matches env_file).
            if distractors_enabled and bool(
                getattr(env, "_asset_fixed_target_by_env", False)
            ):
                idx = 0
            elif keep_all:
                idx = 0
            elif multi_target_by_env:
                idx = e % n_assets
            elif group_asset_pool:
                group_i = e if vertical_group_asset_pool else e // grpo_group_size
                idx = _choose_group_asset_idx(group_i)
            else:
                idx = rng.randint(0, n_assets - 1)
            env._active_asset_idx[e] = idx
            env._active_caption[e] = _caption_for(e, idx)
            _dbg(
                f"env{e}: picked idx={idx} caption={env._active_caption[e]} "
                f"keep_all={keep_all} multi_target_by_env={multi_target_by_env} "
                f"sparse_multi_target_pool={sparse_multi_target_pool}"
            )

            tb = (
                table_bounds_all[e]
                if isinstance(table_bounds_all, list)
                else table_bounds_all
            )

            if preplaced_assets:
                if distractors_enabled:
                    raise RuntimeError(
                        "Sequential distractor placement cannot use preplaced assets"
                    )
                # Assets were positioned with USD xformOps before gym.make(), so PhysX
                # initializes them at the same stage lifecycle point as env_file.
                # During reset, only refresh active caption/index and clear velocity.
                for view in env._asset_views[e]:
                    view.set_velocities(zero_vel)
                _dump_active_asset(
                    e, idx, env._active_caption[e], 0.0, 0.0, 0.0, 0.0, "preplaced"
                )
                continue

            if distractors_enabled:
                shared_visible_indices = None
                if grouping_mode is GrpoGroupingMode.HORIZONTAL:
                    shared_visible_indices = _choose_horizontal_group_visible_indices(
                        e // grpo_group_size,
                        idx,
                    )
                _place_target_and_distractors(
                    env_i=e,
                    target_index=idx,
                    views=env._asset_views[e],
                    z_lifts=env._asset_z_lifts[e],
                    footprints=env._asset_local_footprints[e],
                    table_bounds=tb,
                    rng=rng,
                    visible_indices=shared_visible_indices,
                )
                continue

            if keep_all and tb is not None:
                import math as _math

                cells = _build_shuffled_cells(tb, rng, n_assets)
                # Place ALL n_assets on first n cells (random shuffled)
                for a, view in enumerate(env._asset_views[e]):
                    if a >= len(cells):
                        view.set_world_poses(positions=_hidden_pos(e, a))
                        view.set_velocities(zero_vel)
                        continue
                    cx, cy, cw, cl = cells[a]
                    jx = rng.uniform(-cw * _JITTER_RATIO, cw * _JITTER_RATIO)
                    jy = rng.uniform(-cl * _JITTER_RATIO, cl * _JITTER_RATIO)
                    fx = cx + jx
                    fy = cy + jy
                    z_lift = env._asset_z_lifts[e][a]
                    # tb[2] is the placement base_z = table_z + 0.03.
                    fz = tb[2] + max(z_lift, 0.0) + 0.005
                    # Random Z rotation 0-360° (env_file rotation_range[2]=(0,360))
                    zang = rng.uniform(0, 2 * _math.pi)
                    qw = _math.cos(zang / 2)
                    qz = _math.sin(zang / 2)
                    pos = torch.tensor([[fx, fy, fz]], device=env.device)
                    orient = torch.tensor([[qw, 0.0, 0.0, qz]], device=env.device)
                    view.set_world_poses(positions=pos, orientations=orient)
                    view.set_velocities(zero_vel)
                    _dump_active_asset(
                        e,
                        a,
                        _caption_for(e, a),
                        fx,
                        fy,
                        fz,
                        z_lift,
                        "keep_all",
                        zrot=zang,
                    )
                    _dbg(
                        f"env{e} asset{a}: pos=({fx:.3f},{fy:.3f},{fz:.3f}) zrot={zang:.2f}"
                    )
                continue  # all assets placed, skip the original target-only loop

            for a, view in enumerate(env._asset_views[e]):
                if a == idx and tb is not None:
                    cx = (tb[0] + tb[3]) / 2
                    cy = (tb[1] + tb[4]) / 2
                    rx = (tb[3] - tb[0]) / 2
                    ry = (tb[4] - tb[1]) / 2
                    if getattr(env, "_collection_position_index", None) is not None:
                        from .collection_support import (
                            collection_grid_xy,
                            collection_position_for,
                        )

                        x, y = collection_grid_xy(tb, collection_position_for(env, e))
                    elif envfile_asset_layout:
                        # env_file with num_pick_assets=1 builds a 1x1 grid over the
                        # valid table area and jitters uniformly by jitter_ratio=0.2.
                        x = cx + rng.uniform(
                            -2 * rx * _JITTER_RATIO, 2 * rx * _JITTER_RATIO
                        )
                        y = cy + rng.uniform(
                            -2 * ry * _JITTER_RATIO, 2 * ry * _JITTER_RATIO
                        )
                    elif os.environ.get("TEST_FIXED_ASSET_POS") == "1":
                        # env_file places asset once at setup (no per-reset randomization);
                        # mirror that by always using table center deterministically.
                        x, y = cx, cy
                    else:
                        x = max(tb[0], min(tb[3], rng.gauss(cx, rx * 0.25)))
                        y = max(tb[1], min(tb[4], rng.gauss(cy, ry * 0.25)))
                    z_lift = env._asset_z_lifts[e][a]
                    if envfile_asset_layout or os.environ.get("TEST_ASSET_DROP") == "1":
                        # tb[2] is the placement base_z = table_z + 0.03.
                        z = tb[2] + max(z_lift, 0.0) + 0.005
                    else:
                        z = tb[2] + z_lift + 0.005
                    pos = torch.tensor([[x, y, z]], device=env.device)
                    _dbg(
                        f"env{e} asset{a}: z_lift={z_lift:.4f} z={z:.4f} x={x:.4f} y={y:.4f}"
                    )
                    # TEST_ASSET_ZROT=1: random Z rotation 0-360 (mirrors env_file
                    # randomize_poses_in_grid rotation_range=[(0,0),(0,0),(0,360)]).
                    if envfile_asset_layout or os.environ.get("TEST_ASSET_ZROT") == "1":
                        import math as _math

                        zang = rng.uniform(0, 2 * _math.pi)
                        # IsaacLab quaternion is (w,x,y,z) WXYZ format
                        qw = _math.cos(zang / 2)
                        qz = _math.sin(zang / 2)
                        orient = torch.tensor([[qw, 0.0, 0.0, qz]], device=env.device)
                        view.set_world_poses(positions=pos, orientations=orient)
                        _dump_active_asset(
                            e,
                            a,
                            env._active_caption[e],
                            x,
                            y,
                            z,
                            z_lift,
                            "envfile_or_zrot",
                            zrot=zang,
                        )
                    else:
                        view.set_world_poses(positions=pos)
                        _dump_active_asset(
                            e,
                            a,
                            env._active_caption[e],
                            x,
                            y,
                            z,
                            z_lift,
                            "default_or_fixed",
                        )
                else:
                    if keep_all and tb is not None:
                        # TEST_KEEP_ALL_ASSETS=1: place distractor at offset grid cell
                        # (instead of hiding at z=-10), to match env_file's multi-asset scene.
                        import math as _math

                        # 3x3 grid centered on table, target at (1,1), distractors fill others
                        # a=0 is target; a in [1..8] map to other 8 grid cells
                        grid_idx = (
                            a if a < idx else a - 1
                        )  # 0..n_assets-2 for non-target
                        row = grid_idx % 3
                        col = (grid_idx // 3) % 3
                        cx_t = (tb[0] + tb[3]) / 2
                        cy_t = (tb[1] + tb[4]) / 2
                        # offset 0.15m in x/y, skipping center cell where target sits
                        cell_offset_x = (row - 1) * 0.15
                        cell_offset_y = (col - 1) * 0.15
                        if row == 1 and col == 1:
                            # avoid center, shift to (0, 0.30)
                            cell_offset_x = 0.0
                            cell_offset_y = 0.30
                        z_lift_d = env._asset_z_lifts[e][a]
                        z_d = tb[2] + z_lift_d + 0.005
                        d_pos = torch.tensor(
                            [[cx_t + cell_offset_x, cy_t + cell_offset_y, z_d]],
                            device=env.device,
                        )
                        view.set_world_poses(positions=d_pos)
                    else:
                        view.set_world_poses(positions=_hidden_pos(e, a))
                view.set_velocities(zero_vel)
    else:
        # ---- Single-env mode ----
        N = len(pool_paths)
        rng = _rng_for_env(0)
        if distractors_enabled and bool(
            getattr(env, "_asset_fixed_target_by_env", False)
        ):
            idx = 0
        else:
            idx = 0 if keep_all else rng.randint(0, N - 1)
        env._active_asset_idx = idx
        env._active_caption = _caption_for(0, idx)
        _dbg(f"picked idx={idx} caption={env._active_caption} keep_all={keep_all}")

        zero_vel = torch.zeros(1, 6, device=env.device)

        if preplaced_assets:
            if distractors_enabled:
                raise RuntimeError(
                    "Sequential distractor placement cannot use preplaced assets"
                )
            for view in env._asset_views:
                view.set_velocities(zero_vel)
            _dump_active_asset(
                None, idx, env._active_caption, 0.0, 0.0, 0.0, 0.0, "preplaced"
            )
            _dbg("preplaced active asset, skipping reset-time pose update")
            return

        if distractors_enabled:
            _place_target_and_distractors(
                env_i=0,
                target_index=idx,
                views=env._asset_views,
                z_lifts=env._asset_z_lifts,
                footprints=env._asset_local_footprints,
                table_bounds=table_bounds_all,
                rng=rng,
            )
        elif keep_all and table_bounds_all is not None:
            # Bit-perfect alignment to env_file Assets_loader.py:486-568
            # 4x4 grid (16 cells) random shuffled, jitter, random Z rotation
            import math as _math

            cells = _build_shuffled_cells(table_bounds_all, rng, len(env._asset_views))
            for i, view in enumerate(env._asset_views):
                if i >= len(cells):
                    view.set_world_poses(positions=_hidden_pos(None, i))
                    view.set_velocities(zero_vel)
                    continue
                cx, cy, cw, cl = cells[i]
                jx = rng.uniform(-cw * _JITTER_RATIO, cw * _JITTER_RATIO)
                jy = rng.uniform(-cl * _JITTER_RATIO, cl * _JITTER_RATIO)
                fx = cx + jx
                fy = cy + jy
                z_lift = env._asset_z_lifts[i]
                # table_bounds_all[2] is the placement base_z = table_z + 0.03.
                fz = table_bounds_all[2] + max(z_lift, 0.0) + 0.005
                # Random Z rotation 0-360° (env_file rotation_range[2]=(0,360))
                zang = rng.uniform(0, 2 * _math.pi)
                qw = _math.cos(zang / 2)
                qz = _math.sin(zang / 2)
                pos = torch.tensor([[fx, fy, fz]], device=env.device)
                orient = torch.tensor([[qw, 0.0, 0.0, qz]], device=env.device)
                view.set_world_poses(positions=pos, orientations=orient)
                view.set_velocities(zero_vel)
                _dump_active_asset(
                    None,
                    i,
                    captions[i] if i < len(captions) else "object",
                    fx,
                    fy,
                    fz,
                    z_lift,
                    "keep_all",
                    zrot=zang,
                )
                _dbg(f"asset{i}: pos=({fx:.3f},{fy:.3f},{fz:.3f}) zrot={zang:.2f}")
            _dbg("all assets positioned (4x4 grid), done")
        else:
            # Original logic: only target visible, distractors hidden
            for i, view in enumerate(env._asset_views):
                if i == idx and table_bounds_all is not None:
                    cx = (table_bounds_all[0] + table_bounds_all[3]) / 2
                    cy = (table_bounds_all[1] + table_bounds_all[4]) / 2
                    rx = (table_bounds_all[3] - table_bounds_all[0]) / 2
                    ry = (table_bounds_all[4] - table_bounds_all[1]) / 2
                    if getattr(env, "_collection_position_index", None) is not None:
                        from .collection_support import collection_grid_xy

                        x, y = collection_grid_xy(
                            table_bounds_all, env._collection_position_index
                        )
                    elif envfile_asset_layout:
                        x = cx + rng.uniform(
                            -2 * rx * _JITTER_RATIO, 2 * rx * _JITTER_RATIO
                        )
                        y = cy + rng.uniform(
                            -2 * ry * _JITTER_RATIO, 2 * ry * _JITTER_RATIO
                        )
                    elif os.environ.get("TEST_FIXED_ASSET_POS") == "1":
                        x, y = cx, cy
                    else:
                        x = max(
                            table_bounds_all[0],
                            min(table_bounds_all[3], rng.gauss(cx, rx * 0.25)),
                        )
                        y = max(
                            table_bounds_all[1],
                            min(table_bounds_all[4], rng.gauss(cy, ry * 0.25)),
                        )
                    z_lift = env._asset_z_lifts[i]
                    if envfile_asset_layout or os.environ.get("TEST_ASSET_DROP") == "1":
                        z = table_bounds_all[2] + max(z_lift, 0.0) + 0.005
                    else:
                        z = table_bounds_all[2] + z_lift + 0.005
                    pos = torch.tensor([[x, y, z]], device=env.device)
                    _dbg(f"asset{i}: z_lift={z_lift:.4f} z={z:.4f}")
                    if envfile_asset_layout or os.environ.get("TEST_ASSET_ZROT") == "1":
                        import math as _math

                        zang = rng.uniform(0, 2 * _math.pi)
                        qw = _math.cos(zang / 2)
                        qz = _math.sin(zang / 2)
                        orient = torch.tensor([[qw, 0.0, 0.0, qz]], device=env.device)
                        view.set_world_poses(positions=pos, orientations=orient)
                        _dump_active_asset(
                            None,
                            i,
                            env._active_caption,
                            x,
                            y,
                            z,
                            z_lift,
                            "envfile_or_zrot",
                            zrot=zang,
                        )
                    else:
                        view.set_world_poses(positions=pos)
                        _dump_active_asset(
                            None,
                            i,
                            env._active_caption,
                            x,
                            y,
                            z,
                            z_lift,
                            "default_or_fixed",
                        )
                else:
                    view.set_world_poses(positions=_hidden_pos(None, i))
                view.set_velocities(zero_vel)

    _dbg("all assets positioned, done")

    # Invalidate cached reward target view
    if hasattr(env, "_reward_target_view"):
        del env._reward_target_view


# ============ Action ============


@configclass
class ActionCfg:
    body = JointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        preserve_order=True,
        use_default_offset=False,
    )

    finger_joint = BinaryJointPositionZeroToOneActionCfg(
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.0},
        close_command_expr={"finger_joint": np.pi / 4},
    )


# ============ Events / Rewards / Terminations ============


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_grasp = EventTerm(func=reward_terms.reset_task_state, mode="reset")
    randomize_assets = EventTerm(func=randomize_active_asset, mode="reset")
    startup_assets_physics = EventTerm(
        func=startup_make_assets_interactive,
        mode="startup",
        params={"mass": 0.2},
    )


@configclass
class CommandsCfg:
    pass


@configclass
class RewardsCfg:
    grasp_score = RewTerm(func=reward_terms.task_reward, weight=1.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    pick_success = DoneTerm(func=reward_terms.task_success, time_out=False)


@configclass
class CurriculumCfg:
    pass


# ============ EnvCfg ============


@configclass
class EnvCfg(ManagerBasedRLEnvCfg):
    scene = SceneCfg(num_envs=1, env_spacing=7.0)

    observations = ObservationCfg()
    actions = ActionCfg()
    rewards = RewardsCfg()

    terminations = TerminationsCfg()
    commands = CommandsCfg()
    events = EventCfg()
    curriculum = CurriculumCfg()

    episode_length_s: float = 10.0
    decimation: int = 8
    # The RLinf wrapper owns episode resets for modular tasks.  This flag is
    # set by the environment factory before Gym construction.
    strict_task_mode: bool = False

    def __post_init__(self):
        self.viewer.eye = (4.5, 0.0, 6.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        self.episode_length_s = 18  # 与参考实现一致（原 10s 太短）
        self.sim.dt = 1 / 120
        # render_interval: how many sim steps between renders.
        # Default 8 = render once per env.step (decimation=8 → render at end of each step).
        # TEST_RENDER_PER_CHUNK=1: render once per CHUNK (8 env.steps) → 8x fewer renders.
        # Safe because rollout worker only consumes obs_list[-1] (last step of chunk);
        # intermediate obs[0..6] can have stale camera images without affecting training.
        if os.environ.get("TEST_RENDER_PER_CHUNK") == "1":
            self.sim.render_interval = 64  # decimation(8) * chunk_size(8)
            print(
                f"[droid_env_cfg] TEST_RENDER_PER_CHUNK=1, render_interval={self.sim.render_interval}",
                flush=True,
            )
        else:
            self.sim.render_interval = 8
            print(
                f"[droid_env_cfg] render_interval={self.sim.render_interval} (default)",
                flush=True,
            )
        if os.environ.get("DROID_DETERMINISTIC_RENDER") == "1":
            aa_mode = os.environ.get("DROID_RENDER_ANTIALIASING", "FXAA")
            rendering_mode = os.environ.get("DROID_RENDERING_MODE")
            if hasattr(self.sim, "render"):
                # Isaac Lab 2.x (Isaac Sim 5.1): global RenderCfg on SimulationCfg.
                if aa_mode:
                    self.sim.render.antialiasing_mode = aa_mode
                self.sim.render.enable_dlssg = False
                self.sim.render.enable_dl_denoiser = False
                if rendering_mode:
                    self.sim.render.rendering_mode = rendering_mode
            else:
                # Isaac Lab 3.x (Isaac Sim 6.x): RTX settings live on each
                # camera's Isaac RTX renderer config.
                # Isaac Sim 6.x renders cameras with RTX RealTimePathTracing
                # (the 5.1 RaytracedLighting mode is gone) at 1 spp, which is
                # denoised by DLSS/DLAA. FXAA bypasses that denoiser and
                # leaves heavy per-pixel noise, so use DLAA instead. The 3.x
                # high-fidelity extras are turned off to stay close to the
                # Isaac Lab 2.x headless profile the policy was trained on.
                rtx_aa_mode = "DLAA" if aa_mode in (None, "", "FXAA", "Off") else aa_mode
                _apply_isaac_rtx_camera_settings(
                    self.scene,
                    antialiasing_mode=rtx_aa_mode,
                    enable_dlssg=False,
                    enable_dl_denoiser=False,
                    enable_translucency=False,
                    enable_reflections=False,
                    enable_global_illumination=False,
                    enable_ambient_occlusion=False,
                    dlss_mode=0,
                )
            print(
                "[droid_env_cfg] deterministic render enabled: "
                f"antialiasing={aa_mode or 'default'} "
                f"rendering_mode={rendering_mode or 'default'}",
                flush=True,
            )
        if hasattr(self.sim, "physx"):
            physx_cfg = self.sim.physx  # Isaac Lab 2.x
        else:
            # Isaac Lab 3.x: PhysX settings moved to isaaclab_physx.PhysxCfg.
            from isaaclab_physx.physics import PhysxCfg

            if not isinstance(self.sim.physics, PhysxCfg):
                self.sim.physics = PhysxCfg()
            physx_cfg = self.sim.physics
        physx_cfg.enable_ccd = True
        physx_cfg.gpu_temp_buffer_capacity = (
            2**29
        )  # 512 MB (stable; 1GB ran fine alone but contributed to multi-env startup issues when combined)
        physx_cfg.gpu_heap_capacity = 2**29  # 512 MB
        physx_cfg.gpu_collision_stack_size = 2**29  # 512 MB
        physx_cfg.gpu_max_rigid_patch_count = 262144
        # IsaacLab changes an explicit zero to one when this deprecated flag
        # is True. Use the numeric setting, whose default remains one.
        self.rerender_on_reset = False
        self.num_rerenders_on_reset = int(
            os.environ.get("DROID_NUM_RERENDERS_ON_RESET", "1")
        )
        print(
            f"[droid_env_cfg] num_rerenders_on_reset={self.num_rerenders_on_reset}",
            flush=True,
        )
        if os.environ.get("RLINF_V2_SEGMENTATION") == "1":
            # SFT v2 annotations: instance ids for target COM visibility and
            # target-only images. RGB policy observations are unchanged.
            for cam_name in ("external_cam", "wrist_cam"):
                cam_cfg = getattr(self.scene, cam_name)
                cam_cfg.data_types = ["rgb", "instance_id_segmentation_fast"]
                cam_cfg.colorize_instance_id_segmentation = False
                # The wrist camera moves with the gripper: keep data.pos_w /
                # quat_w_ros current for projecting annotations every frame.
                cam_cfg.update_latest_camera_pose = True


def _sim_has_rtx_sensors(env) -> bool:
    """Whether RTX sensors are active (Isaac Lab 2.x method / 3.x attribute)."""
    has_rtx = getattr(env.sim, "has_rtx_sensors", None)
    if callable(has_rtx):
        return bool(has_rtx())  # Isaac Lab 2.x
    return bool(getattr(env, "has_rtx_sensors", False))  # Isaac Lab 3.x


def _apply_isaac_rtx_camera_settings(scene_cfg, **settings) -> None:
    """Apply RTX global settings to every camera renderer (Isaac Lab 3.x)."""
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    settings = {k: v for k, v in settings.items() if v is not None}
    for name in dir(scene_cfg):
        cam_cfg = getattr(scene_cfg, name, None)
        if not isinstance(cam_cfg, CameraCfg):
            continue
        renderer_cfg = getattr(cam_cfg, "renderer_cfg", None)
        if getattr(renderer_cfg, "renderer_type", None) != "isaac_rtx":
            renderer_cfg = IsaacRtxRendererCfg()
            cam_cfg.renderer_cfg = renderer_cfg
        for key, value in settings.items():
            setattr(renderer_cfg.global_settings, key, value)


class InfinigenManagerBasedRLEnv(ManagerBasedRLEnv):
    """IsaacLab lifecycle adapter for strict modular Infinigen tasks.

    IsaacLab normally resets successful environments inside ``step``.  RLinf's
    Infinigen wrapper runs with ``auto_reset=false`` and owns that boundary, so
    strict tasks keep their terminal physical state until RLinf explicitly
    requests the next full reset.
    """

    def __init__(self, cfg: EnvCfg, *args, **kwargs):
        self._suppress_implicit_post_done_reset = False
        super().__init__(cfg, *args, **kwargs)

    def step(self, action: torch.Tensor):
        if not self.cfg.strict_task_mode:
            return super().step(action)
        self._suppress_implicit_post_done_reset = True
        try:
            return super().step(action)
        finally:
            self._suppress_implicit_post_done_reset = False

    def _reset_idx(self, env_ids):
        if self._suppress_implicit_post_done_reset:
            return
        return super()._reset_idx(env_ids)

    def reset(self, seed=None, env_ids=None, options=None):
        if self.cfg.strict_task_mode and env_ids is not None:
            raise RuntimeError(
                "Strict Infinigen tasks require synchronized full resets"
            )

        result = super().reset(seed=seed, env_ids=env_ids, options=options)
        if not self.cfg.strict_task_mode:
            return result

        # Explicit resets must clear stale policy targets before the settling
        # window.  Otherwise the first physics frame can replay the previous
        # episode's terminal arm/gripper command.
        robot = self.scene["robot"]
        robot.set_joint_position_target(robot.data.default_joint_pos.clone())
        robot.set_joint_velocity_target(robot.data.default_joint_vel.clone())
        self.scene.write_data_to_sim()

        from .tasks.runtime import settle_strict_task_after_reset

        settle_strict_task_after_reset(self)
        if _sim_has_rtx_sensors(self):
            self.sim.render()
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, result[1]


# ============ Gym registration ============

gym.register(
    id="Infinigen-Franka-JointPos-Visuomotor-v0",
    entry_point=InfinigenManagerBasedRLEnv,
    kwargs={"env_cfg_entry_point": EnvCfg},
    disable_env_checker=True,
)
