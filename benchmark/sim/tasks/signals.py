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

"""Physical signal collection for strict Infinigen grasp tasks.

Simulator imports stay inside functions so the task schema and reward state
machine remain importable in CPU-only environments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .signal_math import (
    dynamic_bottom_z,
    quaternion_angular_distance,
    quaternion_rotate,
    world_to_gripper_relative_pose,
)


@dataclass(frozen=True)
class TargetSignals:
    """Signals for the active target in every vector-environment slot."""

    root_pos_w: torch.Tensor
    root_quat_w: torch.Tensor
    com_pos_w: torch.Tensor
    linear_velocity_w: torch.Tensor
    angular_velocity_w: torch.Tensor
    bottom_z_w: torch.Tensor
    left_finger_contact: torch.Tensor
    right_finger_contact: torch.Tensor
    table_contact: torch.Tensor
    gripper_relative_pos: torch.Tensor
    gripper_relative_quat: torch.Tensor


@dataclass(frozen=True)
class ContactMetadata:
    """Exact collision paths used by the strict contact views."""

    left_finger_paths: tuple[str, ...]
    right_finger_paths: tuple[str, ...]
    table_collision_paths: tuple[tuple[str, ...], ...]


def _flatten_asset_paths(asset_paths: Any) -> list[str]:
    if not asset_paths:
        return []
    if isinstance(asset_paths[0], (list, tuple)):
        return [str(path) for paths in asset_paths for path in paths]
    return [str(path) for path in asset_paths]


def _apply_contact_report_api(prim) -> None:
    """Apply PhysX contact reporting to one rigid-body prim."""
    from pxr import PhysxSchema

    if not prim.IsValid():
        raise RuntimeError(f"Cannot enable contact reporting on invalid prim: {prim}")
    if prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
        api = PhysxSchema.PhysxContactReportAPI(prim)
    else:
        api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
    try:
        api.CreateThresholdAttr().Set(0.0)
    except Exception:
        threshold = api.GetThresholdAttr()
        if threshold:
            threshold.Set(0.0)


def _table_collision_paths(stage, root_path: str) -> tuple[str, ...]:
    """Return collision prims belonging to the table under ``root_path``."""
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError(f"Missing Infinigen environment root: {root_path}")

    table = None
    for prim in Usd.PrimRange(root):
        name = prim.GetName().lower()
        if ("tabledining" in name or "table" in name) and "chair" not in name:
            table = prim
            break
    if table is None:
        raise RuntimeError(f"No table prim found below {root_path}")

    collision_paths = [
        prim.GetPath().pathString
        for prim in Usd.PrimRange(table)
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    if not collision_paths:
        raise RuntimeError(
            f"No collision-enabled table prim found below {table.GetPath()}"
        )
    return tuple(collision_paths)


def prepare_strict_contact_metadata(
    stage,
    asset_paths: Any,
    num_envs: int,
) -> ContactMetadata:
    """Prepare exact pairwise contact metadata before IsaacLab env creation.

    Args:
        stage: Current USD stage.
        asset_paths: Flat or per-environment asset root paths.
        num_envs: Number of vector-environment slots in this subprocess.

    Returns:
        Exact left-finger, right-finger and table collision paths.
    """
    if num_envs <= 0:
        raise ValueError("num_envs must be positive")

    for asset_path in _flatten_asset_paths(asset_paths):
        _apply_contact_report_api(stage.GetPrimAtPath(asset_path))

    robot_root = "/World/envs/env_0/robot/Gripper/Robotiq_2F_85"
    env_zero_left_path = f"{robot_root}/left_inner_finger"
    env_zero_right_path = f"{robot_root}/right_inner_finger"
    env_zero_left_prim = stage.GetPrimAtPath(env_zero_left_path)
    env_zero_right_prim = stage.GetPrimAtPath(env_zero_right_path)
    if not env_zero_left_prim.IsValid() or not env_zero_right_prim.IsValid():
        raise RuntimeError(
            "Strict grasp requires both env_0 Robotiq inner-finger rigid bodies "
            "before IsaacLab environment creation; "
            f"missing left={not env_zero_left_prim.IsValid()} "
            f"right={not env_zero_right_prim.IsValid()}"
        )
    _apply_contact_report_api(env_zero_left_prim)
    _apply_contact_report_api(env_zero_right_prim)

    env_zero_tables = _table_collision_paths(stage, "/Environment")
    left_paths: list[str] = []
    right_paths: list[str] = []
    tables: list[tuple[str, ...]] = []
    for env_index in range(num_envs):
        robot_root = f"/World/envs/env_{env_index}/robot/Gripper/Robotiq_2F_85"
        left_path = f"{robot_root}/left_inner_finger"
        right_path = f"{robot_root}/right_inner_finger"
        left_paths.append(left_path)
        right_paths.append(right_path)

        if env_index == 0:
            tables.append(env_zero_tables)
        else:
            environment_root = f"/Environment_env_{env_index}"
            tables.append(
                tuple(
                    path.replace("/Environment", environment_root, 1)
                    for path in env_zero_tables
                )
            )

    return ContactMetadata(
        left_finger_paths=tuple(left_paths),
        right_finger_paths=tuple(right_paths),
        table_collision_paths=tuple(tables),
    )


def validate_strict_contact_metadata(stage, metadata: ContactMetadata) -> None:
    """Validate all cloned strict-contact prims after IsaacLab env creation."""
    from pxr import PhysxSchema, UsdPhysics

    num_envs = len(metadata.left_finger_paths)
    if num_envs == 0:
        raise RuntimeError("Strict contact metadata contains no environments")
    if len(metadata.right_finger_paths) != num_envs:
        raise RuntimeError("Strict contact metadata has mismatched finger paths")
    if len(metadata.table_collision_paths) != num_envs:
        raise RuntimeError("Strict contact metadata has mismatched table paths")

    for env_index in range(num_envs):
        for side, path in (
            ("left", metadata.left_finger_paths[env_index]),
            ("right", metadata.right_finger_paths[env_index]),
        ):
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(
                    f"Missing {side} inner-finger prim after Gym creation: {path}"
                )
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(
                    f"{side.capitalize()} inner-finger prim is not rigid: {path}"
                )
            if not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
                raise RuntimeError(
                    f"{side.capitalize()} inner-finger prim lacks contact reporting: "
                    f"{path}"
                )

        table_paths = metadata.table_collision_paths[env_index]
        if not table_paths:
            raise RuntimeError(
                f"Strict contact metadata has no table filters for env {env_index}"
            )
        for path in table_paths:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(
                    f"Missing table collision prim after Gym creation: {path}"
                )
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                raise RuntimeError(f"Table contact filter is not a collider: {path}")


def _validate_finite_signals(signals: TargetSignals) -> None:
    for name, value in vars(signals).items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise RuntimeError(
                f"Strict grasp signal {name!r} contains non-finite values"
            )


def _world_com_position(
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    local_com_pos: torch.Tensor,
) -> torch.Tensor:
    """Transform a PhysX local center of mass into world coordinates."""
    return root_pos_w + quaternion_rotate(root_quat_w, local_com_pos)


class StrictGraspSignalCollector:
    """Collect exact target kinematics, geometry and pairwise contacts."""

    def __init__(
        self,
        env,
        metadata: ContactMetadata,
        *,
        contact_force_min_n: float,
        gripper_body_name: str = "base_link",
    ) -> None:
        if contact_force_min_n < 0.0:
            raise ValueError("contact_force_min_n must be non-negative")
        if len(metadata.left_finger_paths) != env.num_envs:
            raise ValueError("contact metadata size must match env.num_envs")
        self.env = env
        self.metadata = metadata
        self.contact_force_min_n = float(contact_force_min_n)
        self.gripper_body_name = str(gripper_body_name)
        self._geometry_cache: dict[str, torch.Tensor] = {}
        self._contact_view_cache: dict[int, tuple[str, Any, Any, Any]] = {}
        self._gripper_body_index: int | None = None

    def invalidate(self) -> None:
        """Drop all views and geometry after an asset-pool hot-swap."""
        self._geometry_cache.clear()
        self._contact_view_cache.clear()

    def _active_asset_index(self, env_index: int) -> int:
        active = getattr(self.env, "_active_asset_idx", None)
        if active is None:
            raise RuntimeError("Active asset indices are unavailable")
        if isinstance(active, torch.Tensor):
            if active.ndim == 0:
                return int(active.item())
            return int(active[env_index].item())
        if isinstance(active, (list, tuple)):
            return int(active[env_index])
        return int(active)

    def _active_asset_path(self, env_index: int) -> str:
        paths = getattr(self.env, "_asset_pool_paths", None)
        if not paths:
            raise RuntimeError("Asset pool paths are unavailable")
        asset_index = self._active_asset_index(env_index)
        if isinstance(paths[0], (list, tuple)):
            return str(paths[env_index][asset_index])
        return str(paths[asset_index])

    def _active_asset_view(self, env_index: int):
        views = getattr(self.env, "_asset_views", None)
        if not views:
            raise RuntimeError("Asset rigid-body views are unavailable")
        asset_index = self._active_asset_index(env_index)
        if isinstance(views[0], (list, tuple)):
            return views[env_index][asset_index]
        return views[asset_index]

    def _load_local_geometry(self, asset_path: str) -> torch.Tensor:
        cached = self._geometry_cache.get(asset_path)
        if cached is not None:
            return cached

        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = self.env.sim.stage
        root = stage.GetPrimAtPath(asset_path)
        if not root.IsValid():
            raise RuntimeError(f"Active asset prim is invalid: {asset_path}")

        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        root_inverse = cache.GetLocalToWorldTransform(root).GetInverse()
        collision_meshes = []
        render_meshes = []
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            render_meshes.append(prim)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                collision_meshes.append(prim)
        meshes = collision_meshes or render_meshes

        points: list[tuple[float, float, float]] = []
        for mesh_prim in meshes:
            mesh = UsdGeom.Mesh(mesh_prim)
            authored_points = mesh.GetPointsAttr().Get() or []
            mesh_world = cache.GetLocalToWorldTransform(mesh_prim)
            for point in authored_points:
                point_w = mesh_world.Transform(Gf.Vec3d(point))
                point_root = root_inverse.Transform(point_w)
                points.append(
                    (
                        float(point_root[0]),
                        float(point_root[1]),
                        float(point_root[2]),
                    )
                )

        if not points:
            bbox = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
            ).ComputeLocalBound(root)
            aligned = bbox.ComputeAlignedBox()
            minimum = aligned.GetMin()
            maximum = aligned.GetMax()
            points = [
                (x, y, z)
                for x in (float(minimum[0]), float(maximum[0]))
                for y in (float(minimum[1]), float(maximum[1]))
                for z in (float(minimum[2]), float(maximum[2]))
            ]

        scale = (1.0, 1.0, 1.0)
        authored_scale = root.GetAttribute("xformOp:scale")
        if (
            authored_scale
            and authored_scale.IsValid()
            and authored_scale.Get() is not None
        ):
            value = authored_scale.Get()
            scale = (float(value[0]), float(value[1]), float(value[2]))
        else:
            custom_scale = root.GetAttribute("custom:scale_min")
            if (
                custom_scale
                and custom_scale.IsValid()
                and custom_scale.Get() is not None
            ):
                value = float(custom_scale.Get())
                scale = (value, value, value)

        geometry = torch.tensor(
            points,
            dtype=torch.float32,
            device=self.env.device,
        )
        geometry *= torch.tensor(
            scale,
            dtype=geometry.dtype,
            device=geometry.device,
        )
        if geometry.numel() == 0 or not torch.isfinite(geometry).all():
            raise RuntimeError(f"Invalid geometry points for asset: {asset_path}")
        self._geometry_cache[asset_path] = geometry
        return geometry

    def _create_contact_view(self, body_path: str, filters: list[str]):
        from isaacsim.core.simulation_manager import SimulationManager

        from benchmark.sim.isaac_compat import bridge_isaacsim_physics_view

        bridge_isaacsim_physics_view()
        physics_view = SimulationManager.get_physics_sim_view()
        if physics_view is None:
            raise RuntimeError(
                "Cannot create strict contact view before the physics view exists"
            )
        if not filters:
            raise RuntimeError(
                f"Strict contact view for {body_path} requires at least one filter"
            )
        contact_view = physics_view.create_rigid_contact_view(
            body_path,
            filter_patterns=filters,
            max_contact_data_count=max(4, 4 * len(filters)),
        )
        sensor_count = int(contact_view.sensor_count)
        filter_count = int(contact_view.filter_count)
        if sensor_count != 1 or filter_count <= 0:
            raise RuntimeError(
                "Strict contact view resolved an unexpected shape: "
                f"body={body_path!r}, sensor_count={sensor_count}, "
                f"filter_count={filter_count}, filters={filters!r}"
            )
        return contact_view

    def _contact_views(self, env_index: int, asset_path: str):
        cached = self._contact_view_cache.get(env_index)
        if cached is not None and cached[0] == asset_path:
            return cached[1:]

        left = self._create_contact_view(
            asset_path, [self.metadata.left_finger_paths[env_index]]
        )
        right = self._create_contact_view(
            asset_path, [self.metadata.right_finger_paths[env_index]]
        )
        table = self._create_contact_view(
            asset_path, list(self.metadata.table_collision_paths[env_index])
        )
        self._contact_view_cache[env_index] = (asset_path, left, right, table)
        return left, right, table

    def _has_contact(self, contact_view) -> bool:
        force = contact_view.get_contact_force_matrix(dt=float(self.env.physics_dt))
        if force.numel() == 0:
            return False
        if not torch.isfinite(force).all():
            raise RuntimeError("Strict contact view returned non-finite force values")
        maximum = torch.linalg.vector_norm(force, dim=-1).max()
        return bool(maximum.item() > self.contact_force_min_n)

    def _gripper_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        robot = self.env.scene["robot"]
        if self._gripper_body_index is None:
            names = list(robot.data.body_names)
            if self.gripper_body_name in names:
                self._gripper_body_index = names.index(self.gripper_body_name)
            elif "panda_link8" in names:
                self._gripper_body_index = names.index("panda_link8")
            else:
                raise RuntimeError(
                    "Cannot find configured gripper rigid body "
                    f"{self.gripper_body_name!r}; available={names}"
                )
        index = self._gripper_body_index
        from benchmark.sim.isaac_compat import isaaclab_uses_xyzw

        quat = robot.data.body_quat_w[:, index, :]
        if isaaclab_uses_xyzw():
            # Isaac Lab 3.x reports (x, y, z, w); downstream math expects WXYZ.
            quat = torch.roll(torch.as_tensor(quat), shifts=1, dims=-1)
        return (robot.data.body_pos_w[:, index, :], quat)

    def collect(self) -> TargetSignals:
        """Collect one 15 Hz control-frame snapshot."""
        positions = []
        quaternions = []
        linear_velocities = []
        angular_velocities = []
        com_positions = []
        bottom_heights = []
        left_contacts = []
        right_contacts = []
        table_contacts = []

        for env_index in range(self.env.num_envs):
            asset_path = self._active_asset_path(env_index)
            view = self._active_asset_view(env_index)
            position, quaternion = view.get_world_poses()
            velocity = view.get_velocities()
            position = position[0].to(device=self.env.device)
            quaternion = quaternion[0].to(device=self.env.device)
            velocity = velocity[0].to(device=self.env.device)
            com_result = view.get_coms()
            if com_result is None:
                raise RuntimeError(
                    f"PhysX center of mass is unavailable for asset: {asset_path}"
                )
            local_com_positions, _ = com_result
            local_com_positions = torch.as_tensor(
                local_com_positions,
                dtype=position.dtype,
                device=self.env.device,
            ).reshape(-1, 3)
            if local_com_positions.shape[0] != 1:
                raise RuntimeError(
                    "Strict grasp asset views must resolve exactly one rigid body; "
                    f"asset={asset_path!r}, COM count={local_com_positions.shape[0]}"
                )
            com_position = _world_com_position(
                position,
                quaternion,
                local_com_positions[0],
            )
            positions.append(position)
            quaternions.append(quaternion)
            com_positions.append(com_position)
            linear_velocities.append(velocity[:3])
            angular_velocities.append(velocity[3:])

            geometry = self._load_local_geometry(asset_path)
            bottom_heights.append(
                dynamic_bottom_z(position, quaternion, geometry).reshape(())
            )

            left_view, right_view, table_view = self._contact_views(
                env_index, asset_path
            )
            left_contacts.append(self._has_contact(left_view))
            right_contacts.append(self._has_contact(right_view))
            table_contacts.append(self._has_contact(table_view))

        root_pos = torch.stack(positions)
        root_quat = torch.stack(quaternions)
        gripper_pos, gripper_quat = self._gripper_pose()
        relative_pos, relative_quat = world_to_gripper_relative_pose(
            gripper_pos,
            gripper_quat,
            root_pos,
            root_quat,
        )
        device = self.env.device
        signals = TargetSignals(
            root_pos_w=root_pos,
            root_quat_w=root_quat,
            com_pos_w=torch.stack(com_positions),
            linear_velocity_w=torch.stack(linear_velocities),
            angular_velocity_w=torch.stack(angular_velocities),
            bottom_z_w=torch.stack(bottom_heights),
            left_finger_contact=torch.tensor(
                left_contacts, dtype=torch.bool, device=device
            ),
            right_finger_contact=torch.tensor(
                right_contacts, dtype=torch.bool, device=device
            ),
            table_contact=torch.tensor(table_contacts, dtype=torch.bool, device=device),
            gripper_relative_pos=relative_pos,
            gripper_relative_quat=relative_quat,
        )
        _validate_finite_signals(signals)
        return signals


def pose_delta(
    current: TargetSignals,
    previous: TargetSignals | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return target root translation and rotation changes since last frame."""
    if previous is None:
        zeros = torch.zeros(
            current.root_pos_w.shape[0],
            dtype=current.root_pos_w.dtype,
            device=current.root_pos_w.device,
        )
        return zeros, zeros
    translation = torch.linalg.vector_norm(
        current.root_pos_w - previous.root_pos_w, dim=-1
    )
    rotation_deg = torch.rad2deg(
        quaternion_angular_distance(
            current.root_quat_w,
            previous.root_quat_w,
        )
    )
    return translation, rotation_deg
