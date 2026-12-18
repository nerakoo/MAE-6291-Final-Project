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

"""Pure Torch geometry helpers for Infinigen task signals.

This module deliberately has no Isaac Sim or IsaacLab dependency.  It provides
the small, deterministic math operations needed by task signal collectors and
reward evaluators while leaving simulator access and task policy outside this
file.

Quaternion arguments use IsaacLab's scalar-first ``(w, x, y, z)`` convention.
All functions preserve the input tensors' device and floating-point dtype.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _check_last_dim(tensor: Tensor, size: int, name: str) -> None:
    if tensor.ndim == 0 or tensor.shape[-1] != size:
        raise ValueError(
            f"{name} must have trailing dimension {size}, got {tuple(tensor.shape)}"
        )


def _check_floating(tensor: Tensor, name: str) -> None:
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}")


def normalize_quaternion(quaternion: Tensor, eps: float = 1.0e-8) -> Tensor:
    """Normalize scalar-first quaternions along their final dimension.

    Args:
        quaternion: Tensor with shape ``[..., 4]`` in ``(w, x, y, z)`` order.
        eps: Minimum valid quaternion norm.

    Raises:
        ValueError: If a quaternion is zero or too close to zero to normalize.
    """

    _check_last_dim(quaternion, 4, "quaternion")
    _check_floating(quaternion, "quaternion")
    norm = torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    if torch.any(norm <= eps):
        raise ValueError(f"quaternion norm must be greater than {eps}")
    return quaternion / norm


def quaternion_conjugate(quaternion: Tensor) -> Tensor:
    """Return the conjugate of scalar-first quaternions."""

    _check_last_dim(quaternion, 4, "quaternion")
    return torch.cat((quaternion[..., :1], -quaternion[..., 1:]), dim=-1)


def quaternion_multiply(lhs: Tensor, rhs: Tensor) -> Tensor:
    """Multiply broadcast-compatible scalar-first quaternions.

    The returned rotation is the composition ``lhs * rhs``.
    """

    _check_last_dim(lhs, 4, "lhs")
    _check_last_dim(rhs, 4, "rhs")
    _check_floating(lhs, "lhs")
    _check_floating(rhs, "rhs")
    lhs, rhs = torch.broadcast_tensors(lhs, rhs)
    lw, lx, ly, lz = lhs.unbind(dim=-1)
    rw, rx, ry, rz = rhs.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def quaternion_rotate(quaternion: Tensor, vector: Tensor) -> Tensor:
    """Rotate vectors by scalar-first quaternions.

    ``quaternion`` and ``vector`` may have any broadcast-compatible leading
    dimensions, with trailing dimensions 4 and 3 respectively.
    """

    _check_last_dim(quaternion, 4, "quaternion")
    _check_last_dim(vector, 3, "vector")
    _check_floating(quaternion, "quaternion")
    _check_floating(vector, "vector")
    quaternion = normalize_quaternion(quaternion)
    scalar = quaternion[..., :1]
    axis = quaternion[..., 1:]
    axis, vector = torch.broadcast_tensors(axis, vector)
    scalar = torch.broadcast_to(scalar, axis.shape[:-1] + (1,))
    cross = torch.linalg.cross(axis, vector, dim=-1)
    second_cross = torch.linalg.cross(axis, cross, dim=-1)
    return vector + 2.0 * (scalar * cross + second_cross)


def quaternion_angular_distance(lhs: Tensor, rhs: Tensor) -> Tensor:
    """Return the shortest unsigned angular distance in radians.

    Quaternion sign ambiguity is handled explicitly, so ``q`` and ``-q`` have
    zero angular distance.  The result has shape ``broadcast_shape(lhs, rhs)``.
    """

    lhs = normalize_quaternion(lhs)
    rhs = normalize_quaternion(rhs)
    lhs, rhs = torch.broadcast_tensors(lhs, rhs)
    cosine_half_angle = torch.sum(lhs * rhs, dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(cosine_half_angle)


def world_to_gripper_relative_pose(
    gripper_pos_w: Tensor,
    gripper_quat_w: Tensor,
    target_pos_w: Tensor,
    target_quat_w: Tensor,
) -> tuple[Tensor, Tensor]:
    """Express a target world pose in the gripper coordinate frame.

    Positions use meters. Quaternions use scalar-first ``(w, x, y, z)`` order.
    All leading dimensions may broadcast.
    """

    _check_last_dim(gripper_pos_w, 3, "gripper_pos_w")
    _check_last_dim(target_pos_w, 3, "target_pos_w")
    _check_floating(gripper_pos_w, "gripper_pos_w")
    _check_floating(target_pos_w, "target_pos_w")

    gripper_quat_w = normalize_quaternion(gripper_quat_w)
    target_quat_w = normalize_quaternion(target_quat_w)
    inverse_gripper_quat = quaternion_conjugate(gripper_quat_w)
    relative_pos = quaternion_rotate(inverse_gripper_quat, target_pos_w - gripper_pos_w)
    relative_quat = normalize_quaternion(
        quaternion_multiply(inverse_gripper_quat, target_quat_w)
    )
    return relative_pos, relative_quat


def bounds_to_support_points(bounds_min: Tensor, bounds_max: Tensor) -> Tensor:
    """Convert local axis-aligned bounds into their eight support points.

    Args:
        bounds_min: Local minimum corner with shape ``[..., 3]``.
        bounds_max: Local maximum corner with shape ``[..., 3]``.

    Returns:
        Tensor with shape ``[..., 8, 3]``.  These corners can be passed to
        :func:`dynamic_bottom_z`.  Exact mesh or convex-hull points may instead
        be passed directly to that function when tighter geometry is required.
    """

    _check_last_dim(bounds_min, 3, "bounds_min")
    _check_last_dim(bounds_max, 3, "bounds_max")
    _check_floating(bounds_min, "bounds_min")
    _check_floating(bounds_max, "bounds_max")
    bounds_min, bounds_max = torch.broadcast_tensors(bounds_min, bounds_max)
    if torch.any(bounds_min > bounds_max):
        raise ValueError("bounds_min must be less than or equal to bounds_max")

    x0, y0, z0 = bounds_min.unbind(dim=-1)
    x1, y1, z1 = bounds_max.unbind(dim=-1)
    return torch.stack(
        (
            torch.stack((x0, y0, z0), dim=-1),
            torch.stack((x0, y0, z1), dim=-1),
            torch.stack((x0, y1, z0), dim=-1),
            torch.stack((x0, y1, z1), dim=-1),
            torch.stack((x1, y0, z0), dim=-1),
            torch.stack((x1, y0, z1), dim=-1),
            torch.stack((x1, y1, z0), dim=-1),
            torch.stack((x1, y1, z1), dim=-1),
        ),
        dim=-2,
    )


def _scale_support_points(local_support_points: Tensor, local_scale) -> Tensor:
    if local_scale is None:
        return local_support_points
    scale = torch.as_tensor(
        local_scale,
        dtype=local_support_points.dtype,
        device=local_support_points.device,
    )
    if scale.ndim == 0:
        return local_support_points * scale
    if scale.shape[-1] not in (1, 3):
        raise ValueError(
            "local_scale must be a scalar or have trailing dimension 1 or 3, "
            f"got {tuple(scale.shape)}"
        )
    return local_support_points * scale.unsqueeze(-2)


def transform_local_support_points(
    root_pos_w: Tensor,
    root_quat_w: Tensor,
    local_support_points: Tensor,
    *,
    local_scale=None,
) -> Tensor:
    """Transform local support points into world coordinates.

    Args:
        root_pos_w: Root position with shape ``[..., 3]``.
        root_quat_w: Root quaternion with shape ``[..., 4]``.
        local_support_points: Shared ``[P, 3]`` or batched ``[..., P, 3]``
            support points.
        local_scale: Optional scalar, ``[..., 1]``, or ``[..., 3]`` local scale.

    Returns:
        World support points with shape ``broadcast_batch_shape + [P, 3]``.
    """

    _check_last_dim(root_pos_w, 3, "root_pos_w")
    _check_last_dim(root_quat_w, 4, "root_quat_w")
    _check_last_dim(local_support_points, 3, "local_support_points")
    _check_floating(root_pos_w, "root_pos_w")
    _check_floating(root_quat_w, "root_quat_w")
    _check_floating(local_support_points, "local_support_points")
    if local_support_points.ndim < 2 or local_support_points.shape[-2] == 0:
        raise ValueError("local_support_points must contain at least one point")

    points = _scale_support_points(local_support_points, local_scale)
    rotated = quaternion_rotate(root_quat_w.unsqueeze(-2), points)
    return rotated + root_pos_w.unsqueeze(-2)


def dynamic_bottom_z(
    root_pos_w: Tensor,
    root_quat_w: Tensor,
    local_support_points: Tensor,
    *,
    local_scale=None,
) -> Tensor:
    """Return the current world-space geometric minimum Z.

    The result changes with both root translation and orientation.  Passing the
    eight local bounds corners computes the bottom of the rotated local bounds;
    passing cached mesh or convex-hull points gives a tighter geometric result.
    """

    points_w = transform_local_support_points(
        root_pos_w,
        root_quat_w,
        local_support_points,
        local_scale=local_scale,
    )
    return points_w[..., 2].amin(dim=-1)


def no_slip_between_frames(
    previous_relative_pos: Tensor,
    previous_relative_quat: Tensor,
    current_relative_pos: Tensor,
    current_relative_quat: Tensor,
    *,
    max_translation_delta_m,
    max_rotation_delta_rad,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate frame-to-frame target motion relative to the gripper.

    Returns:
        ``(is_no_slip, translation_delta_m, rotation_delta_rad)``.  Thresholds
        are inclusive.  The caller should combine ``is_no_slip`` with contact,
        height, and other eligibility conditions before accumulating frames.
    """

    _check_last_dim(previous_relative_pos, 3, "previous_relative_pos")
    _check_last_dim(current_relative_pos, 3, "current_relative_pos")
    _check_floating(previous_relative_pos, "previous_relative_pos")
    _check_floating(current_relative_pos, "current_relative_pos")

    translation_delta = torch.linalg.vector_norm(
        current_relative_pos - previous_relative_pos, dim=-1
    )
    rotation_delta = quaternion_angular_distance(
        previous_relative_quat, current_relative_quat
    )
    translation_threshold = torch.as_tensor(
        max_translation_delta_m,
        dtype=translation_delta.dtype,
        device=translation_delta.device,
    )
    rotation_threshold = torch.as_tensor(
        max_rotation_delta_rad,
        dtype=rotation_delta.dtype,
        device=rotation_delta.device,
    )
    if torch.any(translation_threshold < 0):
        raise ValueError("max_translation_delta_m must be non-negative")
    if torch.any(rotation_threshold < 0):
        raise ValueError("max_rotation_delta_rad must be non-negative")

    is_no_slip = (translation_delta <= translation_threshold) & (
        rotation_delta <= rotation_threshold
    )
    return is_no_slip, translation_delta, rotation_delta


def no_slip_from_reference(
    reference_relative_pos: Tensor,
    reference_relative_quat: Tensor,
    current_relative_pos: Tensor,
    current_relative_quat: Tensor,
    *,
    max_translation_drift_m,
    max_rotation_drift_rad,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate cumulative target drift from a latched gripper-relative pose.

    Unlike :func:`no_slip_between_frames`, this catches gradual creep whose
    individual frame deltas are small but whose accumulated displacement is
    large.  The reference pose should be captured when stable two-finger
    contact is first established.

    Returns:
        ``(is_no_slip, translation_drift_m, rotation_drift_rad)``.
    """

    return no_slip_between_frames(
        reference_relative_pos,
        reference_relative_quat,
        current_relative_pos,
        current_relative_quat,
        max_translation_delta_m=max_translation_drift_m,
        max_rotation_delta_rad=max_rotation_drift_rad,
    )


def update_consecutive_no_slip(
    previous_count: Tensor,
    frame_is_no_slip: Tensor,
    *,
    required_frames: int,
) -> tuple[Tensor, Tensor]:
    """Update consecutive no-slip counts and report threshold attainment.

    A false value resets its count immediately to zero.  Pass the conjunction
    of no-slip and all other per-frame eligibility conditions when the whole
    grasp-success streak must reset on any failed condition.
    """

    if required_frames <= 0:
        raise ValueError("required_frames must be positive")
    if (
        previous_count.dtype == torch.bool
        or previous_count.is_floating_point()
        or previous_count.is_complex()
    ):
        raise TypeError("previous_count must use an integer dtype")
    frame_is_no_slip = frame_is_no_slip.to(
        device=previous_count.device, dtype=torch.bool
    )
    previous_count, frame_is_no_slip = torch.broadcast_tensors(
        previous_count, frame_is_no_slip
    )
    count = torch.where(
        frame_is_no_slip,
        previous_count + torch.ones_like(previous_count),
        torch.zeros_like(previous_count),
    )
    return count, count >= required_frames
