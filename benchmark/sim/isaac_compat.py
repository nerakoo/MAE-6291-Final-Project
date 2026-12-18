# Adapted for standalone V2 evaluation. Package imports are local.
"""Compatibility shims between Isaac Lab 3.x and Isaac Sim 6.x core APIs.

Isaac Lab 2.x (Isaac Sim 5.1) drove physics through Isaac Sim's own
``isaacsim.core.simulation_manager.SimulationManager`` with a torch tensor
frontend, so the deprecated ``isaacsim.core.prims.RigidPrim`` views and the
strict contact views used by the Infinigen events/rewards/signals got torch
tensors from it. Isaac Lab 3.x (Isaac Sim 6.x) owns PhysX through
``isaaclab_physx.physics.PhysxManager`` with a warp frontend and leaves Isaac
Sim's manager without a view. ``bridge_isaacsim_physics_view`` restores the
5.1 behaviour by giving Isaac Sim's manager a torch-frontend simulation view
on the same stage. On Isaac Sim 5.1 it is a no-op.
"""

_TORCH_VIEW = None


def bridge_isaacsim_physics_view() -> None:
    """Give Isaac Sim's SimulationManager a torch PhysX view (Isaac Lab 3.x)."""
    global _TORCH_VIEW
    try:
        import isaaclab_physx.physics  # noqa: F401  (Isaac Lab 3.x only)
    except ImportError:
        return  # Isaac Lab 2.x: Isaac Sim's manager already owns the view.

    from isaacsim.core.simulation_manager import SimulationManager

    if getattr(SimulationManager, "_rlinf_view_bridged", False):
        return

    import omni.physics.tensors
    import omni.usd

    stage_id = omni.usd.get_context().get_stage_id()
    _TORCH_VIEW = omni.physics.tensors.create_simulation_view(
        "torch", stage_id=stage_id
    )
    if _TORCH_VIEW is None:
        raise RuntimeError("Failed to create a torch PhysX simulation view")
    _TORCH_VIEW.set_subspace_roots("/")

    original_get_view = SimulationManager.get_physics_sim_view.__func__

    @classmethod
    def _get_physics_sim_view(cls):
        view = original_get_view(cls)
        return view if view is not None else _TORCH_VIEW

    SimulationManager.get_physics_sim_view = _get_physics_sim_view
    SimulationManager.set_backend("torch")
    SimulationManager._rlinf_view_bridged = True


def isaaclab_uses_xyzw() -> bool:
    """Isaac Lab 3.x stores quaternions as (x, y, z, w); 2.x used (w, x, y, z)."""
    import importlib.util

    return importlib.util.find_spec("isaaclab_physx") is not None


def isaaclab_quat(wxyz: tuple[float, float, float, float]) -> tuple[float, ...]:
    """Convert a WXYZ quaternion literal to the running Isaac Lab's order."""
    w, x, y, z = wxyz
    return (x, y, z, w) if isaaclab_uses_xyzw() else (w, x, y, z)


def replicate_env0_specs(stage, num_envs: int, env_root: str = "/World/envs") -> int:
    """Copy the scene-baked ``env_0`` subtree to ``env_1..env_{N-1}`` (Isaac Lab 3.x).

    The Infinigen scenes bake the robot and its cameras under
    ``/World/envs/env_0`` in the scene layer, and the env config uses
    ``spawn=None`` for them. Isaac Lab 2.x cloned the whole composed ``env_0``
    subtree into every environment; Isaac Lab 3.x only replicates the root
    layer's ``env_0`` spec plus spawned assets, which leaves typeless prims in
    the other environments. Copying the ``env_0`` spec within every layer that
    defines it reproduces the 2.x composition. Isaac Lab 3.x then sets each
    environment's grid translation as before.

    Returns:
        Number of (layer, env) specs copied.
    """
    from pxr import Sdf

    if num_envs <= 1 or not isaaclab_uses_xyzw():
        return 0
    src_path = Sdf.Path(f"{env_root}/env_0")
    copied = 0
    for layer in stage.GetLayerStack(includeSessionLayers=False):
        if not layer.GetPrimAtPath(src_path):
            continue
        for env_i in range(1, num_envs):
            dst_path = Sdf.Path(f"{env_root}/env_{env_i}")
            if layer.GetPrimAtPath(dst_path):
                continue
            Sdf.CreatePrimInLayer(layer, dst_path.GetParentPath())
            if not Sdf.CopySpec(layer, src_path, layer, dst_path):
                raise RuntimeError(
                    f"Failed to copy {src_path} to {dst_path} in {layer.identifier}"
                )
            copied += 1

    return copied
