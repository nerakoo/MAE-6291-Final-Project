"""One native four-slot Isaac Sim session. No cluster launcher or RL training runtime."""

import json
import os

import torch

from .. import isaac
from ..layouts.common import COPIES
from ..tasks import ASSET_IDS, stable_seed
from .settings import OPTIONS, TASK


def asset_manifest(root):
    """16 assets x COPIES, identical physical scaling; keys differ, uid is the asset id."""
    assets = {
        a["object_id"]: a for a in json.loads((root / "spab_objects_v1.json").read_text())["assets"]
    }
    manifest = {}
    for copy in range(COPIES):
        for uid in ASSET_IDS:
            a = assets[uid]
            g = a["geometry"]
            size = g["size_m"]
            usd = root / g["usd_path"]
            if not usd.is_file():
                raise FileNotFoundError(usd)
            manifest[f"{uid}#c{copy}"] = {
                "uid": uid,
                "usd_path": str(usd),
                "caption": a["instances"][0]["caption"],
                "category": a["semantic"]["category"],
                "canonical_class": a["semantic"]["canonical_class"],
                "width": size["x"],
                "length": size["y"],
                "height": size["z"],
                "mass_min": g["mass_kg"]["min"],
                "mass_max": g["mass_kg"]["max"],
            }
    return manifest


def wrap(obs):
    from openpi_client import image_tools

    policy = obs["policy"]

    def rgb(name):
        raw = policy[name].detach().cpu().numpy()
        return torch.from_numpy(image_tools.resize_with_pad(raw, 224, 224))

    return {
        "main_images": rgb("external_cam"),
        "wrist_images": rgb("wrist_cam"),
        "states": torch.cat((policy["arm_joint_pos"], policy["gripper_pos"]), dim=-1).cpu(),
    }


class Session:
    def __init__(self, scene, assets, out):
        from isaaclab.app import AppLauncher

        scene_file = assets / "scene" / scene / "scene.usdc"
        if not scene_file.is_file():
            raise FileNotFoundError(scene_file)
        manifest = out / "asset_manifest.json"
        manifest.write_text(json.dumps(asset_manifest(assets)))
        seed = stable_seed("v2/" + scene)
        for key, value in {**OPTIONS, "TEST_ASSET_RNG_SEED": seed}.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(int(value) if isinstance(value, bool) else value)
        self.app = AppLauncher(
            headless=True, enable_cameras=True, device="cuda:0", multi_gpu=False, anti_aliasing=0
        ).app
        try:
            from . import v2_support
            from .scene import create_scene
            from .tasks import TaskManager

            self.env = create_scene(self.app, str(scene_file), str(manifest), seed)
            data = self.env.scene["robot"].data
            if not hasattr(type(data), "body_link_jacobian_w"):
                type(data).body_link_jacobian_w = property(lambda x: x._root_physx_view.get_jacobians())
            self.operations = {
                "set_layouts": v2_support.set_layouts,
                "static_info": v2_support.static_info,
                "step_state": v2_support.step_state,
                "eraser_external_only": isaac.external_only,
                "motion_a_restore": isaac.restore,
                "motion_a_targets": isaac.move_targets,
            }
            self.manager = TaskManager(TASK)
            self.round = 0
            self.reset(seed)
        except BaseException:
            self.app.close()
            raise

    def v2_call(self, name, payload=None):
        return self.operations[name](self.env, payload)

    def reset(self, seed):
        from .collection_support import prepare_collection_reset
        from .tasks.runtime import set_active_task_specs

        specs = self.manager.sample_for_slots(4, round_index=self.round)
        self.round += 1
        set_active_task_specs(self.env, [s.to_dict() for s in specs])
        self.env._grpo_asset_sampling_advance = True
        prepare_collection_reset(self.env, seed)
        _, info = self.env.reset(seed=seed[0] if isinstance(seed, list) else seed)
        try:
            from isaaclab.sim import SimulationManager
        except ImportError:
            SimulationManager = None
        if SimulationManager is not None and hasattr(SimulationManager, "assets_loading"):
            for _ in range(OPTIONS["DROID_TEXTURE_WAIT_FRAMES"]):
                if not SimulationManager.assets_loading():
                    break
                self.env.sim.render()
        for _ in range(OPTIONS["DROID_POST_RESET_RENDER_FRAMES"]):
            self.env.sim.render()
        self.env.obs_buf = self.env.observation_manager.compute(update_history=True)
        self.success_once = torch.zeros(4, dtype=torch.bool)
        return wrap(self.env.obs_buf), info

    def step(self, action, auto_reset=False):
        if auto_reset:
            raise ValueError("The benchmark owns episode resets")
        obs, reward, term, trunc, info = self.env.step(action.to(self.env.device))
        self.success_once |= term.cpu()
        return wrap(obs), reward, term.cpu(), trunc.cpu(), info

    def close(self):
        try:
            self.env.close()
        finally:
            self.app.close()
