"""Isaac Sim child-process operations for edited observations and paired motion."""

import numpy as np


def refresh_camera(cam):
    cam._is_outdated.fill_(True)
    cam._update_outdated_buffers()


def external_only(raw, payload):
    import torch
    from openpi_client import image_tools
    from pxr import Usd, UsdGeom
    from rlinf.envs.infinigen import v2_support as support

    stage = raw.sim.stage
    session = stage.GetSessionLayer()
    cam = raw.scene["external_cam"]
    paths_by_env = []
    changed = []
    for e, layout in enumerate(raw._v2_layouts):
        _, paths = support._views(raw, e)
        target = int(layout["target"])
        distractors = [int(slot) for slot in layout["slots"] if int(slot) != target]
        assert len(distractors) == payload["count"] - 1
        paths_by_env.append([paths[target]] + [paths[i] for i in distractors])
    try:
        with Usd.EditContext(stage, session):
            for path in [p for env_paths in paths_by_env for p in env_paths[1:]]:
                prim = stage.GetPrimAtPath(path)
                assert prim.IsValid(), path
                attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
                spec = session.GetAttributeAtPath(attr.GetPath())
                prior = spec.default if spec and spec.HasDefaultValue() else None
                changed.append((attr, prior))
                attr.Set(UsdGeom.Tokens.invisible)
        for _ in range(24):
            raw.sim.render()
        refresh_camera(cam)
        frames = image_tools.resize_with_pad(cam.data.output["rgb"][..., :3].cpu().numpy(), 224, 224)
        seg = cam.data.output["instance_id_segmentation_fast"]
        values = []
        for e, paths in enumerate(paths_by_env):
            ids = support._seg_ids(cam, e, paths)
            native = seg[e, ..., 0] if seg.ndim == 4 else seg[e]
            others = [v for group in ids[1:] for v in group if v not in ids[0]]
            labels = torch.as_tensor(others, device=native.device, dtype=native.dtype)
            if others and torch.isin(native, labels).any():
                raise RuntimeError(f"Distractor pixels in edited view, slot {e}")
            values.append({"image": np.ascontiguousarray(frames[e]).tobytes()})
    finally:
        with Usd.EditContext(stage, session):
            for attr, prior in changed:
                if prior is None:
                    attr.Clear()
                else:
                    attr.Set(prior)
        for _ in range(8):
            raw.sim.render()
        refresh_camera(cam)
    return values


def camera_images(raw, items):
    from openpi_client import image_tools

    for _ in range(12):
        raw.sim.render()
    for key, name in (("main", "external_cam"), ("wrist", "wrist_cam")):
        camera = raw.scene[name]
        refresh_camera(camera)
        images = image_tools.resize_with_pad(
            camera.data.output["rgb"][..., :3].detach().cpu().numpy(), 224, 224
        )
        assert images.dtype == np.uint8 and images.shape == (len(items), 224, 224, 3)
        for item, frame in zip(items, images):
            item[key] = np.ascontiguousarray(frame).tobytes()
    return items


def restore(raw, payload):
    import torch
    from rlinf.envs.infinigen import v2_support as v2

    assert len(payload) == len(raw._v2_layouts)
    for e, (objects, layout) in enumerate(zip(payload, raw._v2_layouts)):
        assert [o["slot"] for o in objects] == layout["slots"]
        objects_by_slot = v2._views(raw, e)[0]
        for o in objects:
            view = objects_by_slot[int(o["slot"])]
            pos = torch.tensor([o["pos"]], device=raw.device, dtype=torch.float32)
            quat = torch.tensor([o["quat_wxyz"]], device=raw.device, dtype=torch.float32)
            view.set_world_poses(positions=pos, orientations=quat)
            view.set_velocities(torch.zeros((1, 6), device=raw.device))
    return camera_images(raw, [{} for _ in payload])


def move_targets(raw, payload):
    import torch
    from rlinf.envs.infinigen import v2_support as v2

    assert len(payload["slots"]) == len(raw._v2_layouts)
    moves = []
    for e, (layout, spec) in enumerate(zip(raw._v2_layouts, payload["slots"])):
        slot = int(layout["target"])
        assert slot == spec["target"]
        view = v2._views(raw, e)[0][slot]
        com, _, _ = v2._com_world(view)
        status = "applied"
        if not spec["active"]:
            status = "terminal_or_prior_hold"
        elif com[2] > spec["z0"] + 0.025:
            status = "already_lifted"
        if status == "applied":
            position, orientation = view.get_world_poses()
            velocity = view.get_velocities().clone()
            updated = position.clone()
            updated[0, :2] += torch.as_tensor(
                spec["increment"], dtype=updated.dtype, device=updated.device
            )
            view.set_world_poses(positions=updated, orientations=orientation)
            view.set_velocities(velocity)
        after, _, _ = v2._com_world(view)
        xyz = after - com
        expected = list(spec["increment"] if status == "applied" else [0.0, 0.0]) + [0.0]
        assert np.allclose(xyz, expected, atol=2e-5, rtol=0), (xyz, expected)
        moves.append({"status": status})
    return camera_images(raw, moves)


def install(objects):
    """Register operations in each Isaac child, alongside the native object-count adapter."""
    if objects == 4:
        from runtime_bridge import install_runtime_bridge

        install_runtime_bridge()
    elif objects == 5:
        from runtime_bridge5 import install_runtime_bridge5

        install_runtime_bridge5()
    else:
        from runtime_bridge6 import install_runtime_bridge6

        install_runtime_bridge6()

    from rlinf.envs.infinigen.infinigen_env import InfinigenEnv

    original = InfinigenEnv._make_env_function

    def factory(self, proc_index=0):
        create_env = original(self, proc_index)

        def create():
            wrapped = create_env()
            from rlinf.envs.infinigen import v2_support

            v2_support.FUNCTIONS.update(
                eraser_external_only=external_only,
                motion_a_restore=restore,
                motion_a_targets=move_targets,
            )
            return wrapped

        return create

    InfinigenEnv._make_env_function = factory
