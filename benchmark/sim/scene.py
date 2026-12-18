"""Construct the four synchronized Franka environments with the original USD camera setup."""

import os

import gymnasium as gym

from .asset_layout import DistractorPlacementConfig
from .settings import TASK


def create_scene(sim_app, scene_usdc_path, assets_json_path, base_seed):
    isd = os.environ.get("ISAAC_PATH", "")
    vertical_range_m = (-0.35, 0.25)
    horizontal_range_m = (-0.45, 0.45)
    table_edge_margin_m = 0.15
    num_envs_per_proc = num_preload_assets = 4
    proc_index = 0
    strict_task_enabled = fixed_asset_by_env = True
    task_config = TASK
    distractor_placement = DistractorPlacementConfig.from_mapping({})
    isaaclab_env_id = "Infinigen-Franka-JointPos-Visuomotor-v0"

    # Isaac Sim 6.x moved isaacsim.core.{api,prims,utils} to
    # extsDeprecated and no longer enables them by default; the
    # Infinigen events and rewards still use isaacsim.core.prims.
    try:
        import omni.kit.app

        _ext_mgr = omni.kit.app.get_app().get_extension_manager()
        _deprecated_dir = os.path.join(isd, "extsDeprecated")
        if os.path.isdir(_deprecated_dir):
            _ext_mgr.add_path(_deprecated_dir)
        for _ext in ("isaacsim.core.prims",):
            if not _ext_mgr.is_extension_enabled(_ext):
                _ext_mgr.set_extension_enabled_immediate(_ext, True)
                print(
                    f"[droid_task] enable extension {_ext}: {_ext_mgr.is_extension_enabled(_ext)}",
                    flush=True,
                )
    except Exception as _e:
        print(f"[droid_task] could not enable core prims ext: {_e}", flush=True)

    from pxr import UsdGeom

    from benchmark.sim.scene_utils import (
        _compute_world_aabb,
        _ensure_table_collisions,
        _find_table_prim,
        _get_stage_from_isaaclab,
        _prim_exists,
        compute_asset_placement_bounds,
        compute_env_origin_from_table,
        ensure_dome_light,
        load_stage_sublayer_pxr,
        replicate_scene_for_envs,
        resolve_scale_issues_with_metrics_assembler,
        spawn_asset_pool,
        spawn_asset_pool_multi_env,
    )
    from benchmark.sim.tasks.signals import (
        prepare_strict_contact_metadata,
        validate_strict_contact_metadata,
    )

    from . import env_cfg as infinigen_env_cfg
    from .env_cfg import EnvCfg

    stage = _get_stage_from_isaaclab()
    load_stage_sublayer_pxr(stage, scene_usdc_path, verbose=True)
    UsdGeom.Xform.Define(stage, "/World/_SceneSublayer")
    ensure_dome_light(stage, verbose=True)
    for _ in range(10):
        sim_app.update()

    # env_0 的 robot 位置从 /Environment 的桌子计算
    env_origin, table_center, table_path = compute_env_origin_from_table(
        stage,
        table_root="/Environment",
        spawn_side="right",
        edge_margin=0.0,
        table_mount_z_offset=0.002,
    )
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    print(
        f"[droid_task] gpu={gpu_id} table={table_path}, env_origin={env_origin}",
        flush=True,
    )
    print(
        f"[droid_task] proc={proc_index} assets_json_path={assets_json_path}",
        flush=True,
    )
    print(
        f"[droid_task] proc={proc_index} scene_usdc_path={scene_usdc_path}",
        flush=True,
    )

    # Multi-env: 加载 N 套完整房间, env_spacing 设为 100m 以保证互不干扰
    _ENV_SPACING = 100.0
    grid_origins = None
    if num_envs_per_proc > 1:
        grid_origins = replicate_scene_for_envs(
            stage,
            num_envs_per_proc,
            env_spacing=_ENV_SPACING,
            scene_usdc_path=scene_usdc_path,
            sim_app=sim_app,
        )
        replicated_global_lights = os.environ.get("TEST_REPLICATE_GLOBAL_LIGHTS", "1") != "0"

        def _replicate_global_lights_for_envs():
            """Clone scene-level positional lights to each shifted env.

            Multi-env moves /Environment into the GridCloner layout, but
            lights authored outside /Environment stay at the original
            single-env coordinates. Keep their relative table placement
            by adding each env grid origin to the source world position.
            """
            import re as _re

            from pxr import (
                Gf as _Gf,
            )
            from pxr import (
                UsdGeom as _UsdGeom,
            )
            from pxr import (
                UsdLux as _UsdLux,
            )

            define_by_type = {
                "SphereLight": _UsdLux.SphereLight.Define,
                "RectLight": _UsdLux.RectLight.Define,
                "DiskLight": _UsdLux.DiskLight.Define,
                "CylinderLight": _UsdLux.CylinderLight.Define,
            }
            attr_names = {
                "inputs:intensity",
                "inputs:exposure",
                "inputs:color",
                "inputs:radius",
                "inputs:width",
                "inputs:height",
                "inputs:length",
                "inputs:angle",
                "intensity",
                "exposure",
                "color",
                "radius",
                "width",
                "height",
                "length",
                "angle",
            }

            source_prims = []
            for prim in list(stage.Traverse()):
                path = prim.GetPath().pathString
                type_name = prim.GetTypeName()
                if type_name not in define_by_type:
                    continue
                if (
                    path.startswith("/Environment")
                    or path.startswith("/World/envs/")
                    or path.startswith("/World/RoomLight_env_")
                    or path.startswith("/World/GlobalLightReplicas/")
                ):
                    continue
                source_prims.append(prim)

            if not source_prims:
                print(
                    "[droid_task] global light replication enabled but no global positional lights found",
                    flush=True,
                )
                return

            cache = _UsdGeom.XformCache()
            _UsdGeom.Xform.Define(stage, "/World/GlobalLightReplicas")
            made = 0
            for env_i, (gx, gy, gz) in enumerate(grid_origins):
                _UsdGeom.Xform.Define(stage, f"/World/GlobalLightReplicas/env_{env_i}")
                for src in source_prims:
                    src_path = src.GetPath().pathString
                    type_name = src.GetTypeName()
                    safe = _re.sub(r"[^0-9A-Za-z_]+", "_", src_path.strip("/"))
                    dst_path = f"/World/GlobalLightReplicas/env_{env_i}/{safe}"
                    if stage.GetPrimAtPath(dst_path).IsValid():
                        continue

                    dst_schema = define_by_type[type_name](stage, dst_path)
                    dst = dst_schema.GetPrim()
                    for attr_name in attr_names:
                        src_attr = src.GetAttribute(attr_name)
                        if not src_attr or not src_attr.IsValid():
                            continue
                        value = src_attr.Get()
                        if value is None:
                            continue
                        dst_attr = dst.GetAttribute(attr_name)
                        if not dst_attr or not dst_attr.IsValid():
                            dst_attr = dst.CreateAttribute(attr_name, src_attr.GetTypeName())
                        dst_attr.Set(value)

                    src_t = cache.GetLocalToWorldTransform(src).ExtractTranslation()
                    _UsdGeom.Xformable(dst).AddTranslateOp().Set(
                        _Gf.Vec3d(
                            float(src_t[0]) + float(gx),
                            float(src_t[1]) + float(gy),
                            float(src_t[2]) + float(gz),
                        )
                    )
                    made += 1
            print(
                f"[droid_task] replicated {made} global positional lights "
                f"from {len(source_prims)} source lights across {num_envs_per_proc} envs",
                flush=True,
            )

        if replicated_global_lights:
            _replicate_global_lights_for_envs()
            for _ in range(10):
                sim_app.update()

        # 在每个 env 的桌面上方加室内灯（房间有天花板，外部灯光照不进来）
        # Global positional lights live outside /Environment in scene.usdc.
        # In multi-env mode the room is grid-shifted, so replicate those
        # lights by default to preserve each env's single-env lighting.
        # TEST_REPLICATE_GLOBAL_LIGHTS=0: disable this fix and use RoomLight fallback.
        # TEST_DISABLE_ROOMLIGHT=1: 跳过 per-env RoomLight，仅依赖 scene.usdc baked light
        # TEST_ROOMLIGHT_SIDE=1: 把 RoomLight 从顶上 1.5m 改到桌面前方 0.6m, z+0.7m
        #   （mimic single-env 的 /World/spehre 侧光几何 (0,-0.6,0.7)）。
        if os.environ.get("TEST_DISABLE_ROOMLIGHT") != "1" and (
            not replicated_global_lights or os.environ.get("TEST_FORCE_ROOMLIGHT") == "1"
        ):
            from pxr import Gf as _Gf
            from pxr import UsdLux

            side_mode = os.environ.get("TEST_ROOMLIGHT_SIDE") == "1"
            for ei in range(num_envs_per_proc):
                gx, gy, _ = grid_origins[ei]
                light_path = f"/World/RoomLight_env_{ei}"
                if not stage.GetPrimAtPath(light_path).IsValid():
                    light = UsdLux.SphereLight.Define(stage, light_path)
                    light.GetIntensityAttr().Set(150000.0)
                    light.GetRadiusAttr().Set(0.3)
                    light.GetColorAttr().Set(_Gf.Vec3f(1.0, 0.95, 0.9))
                    if side_mode:
                        # side-front, table-height — like single-env /World/spehre (0,-0.6,0.7)
                        tx = gx + env_origin[0]
                        ty = gy + env_origin[1] - 0.6
                        tz = env_origin[2] + 0.7 - 0.75  # subtract table_z ~0.75 so absolute z ≈ 0.7
                        tag = "SIDE"
                    else:
                        # overhead, 1.5m above table
                        tx = gx + env_origin[0]
                        ty = gy + env_origin[1]
                        tz = env_origin[2] + 1.5
                        tag = "OVERHEAD"
                    UsdGeom.Xformable(light.GetPrim()).AddTranslateOp().Set(_Gf.Vec3d(tx, ty, tz))
                    print(
                        f"[droid_task] Added {tag} room light at ({tx:.1f},{ty:.1f},{tz:.1f}) for env_{ei}",
                        flush=True,
                    )
            for _ in range(30):
                sim_app.update()
        else:
            reason = (
                "global light replication enabled"
                if replicated_global_lights
                else "TEST_DISABLE_ROOMLIGHT=1"
            )
            print(f"[droid_task] {reason}, skipping per-env RoomLight", flush=True)

    # Spawn asset pool (all hidden at z=-10)
    pool_prim_paths, pool_captions = [], []
    table_bounds = None
    if assets_json_path:
        if num_envs_per_proc > 1:
            pool_prim_paths, pool_captions = spawn_asset_pool_multi_env(
                stage,
                assets_json_path,
                num_assets=num_preload_assets,
                seed=None,
                num_envs=num_envs_per_proc,
                env_origins=grid_origins,
                proc_index=proc_index,
            )
        else:
            pool_prim_paths, pool_captions = spawn_asset_pool(
                stage,
                assets_json_path,
                num_assets=num_preload_assets,
                seed=None,
            )
        for _ in range(30):
            sim_app.update()

        # Resolve scale issues after loading assets
        try:
            resolve_scale_issues_with_metrics_assembler()
            print(
                "[_make_env] resolve_scale_issues_with_metrics_assembler done",
                flush=True,
            )
        except Exception as e:
            print(
                f"[_make_env] resolve_scale_issues_with_metrics_assembler failed: {e}",
                flush=True,
            )

        # Compute the configured center-relative placement area for
        # each env, clipped independently to its physical table edges.
        # 先多跑几轮 update 让 sublayer 的 PhysX 碰撞体完全初始化
        for _ in range(50):
            sim_app.update()

        if num_envs_per_proc > 1:
            table_bounds = []
            env_roots = ["/Environment"] + [f"/Environment_env_{i}" for i in range(1, num_envs_per_proc)]
            for ei, env_root in enumerate(env_roots):
                table_prim = _find_table_prim(stage, preferred_root=env_root)
                if table_prim is not None:
                    mn, mx, _ = _compute_world_aabb(stage, table_prim)
                    bounds = compute_asset_placement_bounds(
                        mn,
                        mx,
                        vertical_range_m=vertical_range_m,
                        horizontal_range_m=horizontal_range_m,
                        edge_margin_m=table_edge_margin_m,
                    )
                    table_bounds.append(bounds)
                    center_x = 0.5 * (float(mn[0]) + float(mx[0]))
                    center_y = 0.5 * (float(mn[1]) + float(mx[1]))
                    print(
                        f"[droid_task] env_{ei} table_bounds: z_top={float(mx[2]):.4f} "
                        f"x=[{bounds[0]:.2f},{bounds[3]:.2f}] "
                        f"y=[{bounds[1]:.2f},{bounds[4]:.2f}] "
                        f"offset_x=[{bounds[0] - center_x:.2f},"
                        f"{bounds[3] - center_x:.2f}] "
                        f"offset_y=[{bounds[1] - center_y:.2f},"
                        f"{bounds[4] - center_y:.2f}] "
                        f"edge_margin={table_edge_margin_m:.2f}m",
                        flush=True,
                    )
                else:
                    # Fallback: 用 env_0 的 bounds + grid offset
                    if table_bounds and table_bounds[0] is not None:
                        dx = grid_origins[ei][0] - grid_origins[0][0]
                        dy = grid_origins[ei][1] - grid_origins[0][1]
                        b = table_bounds[0]
                        table_bounds.append(
                            (
                                b[0] + dx,
                                b[1] + dy,
                                b[2],
                                b[3] + dx,
                                b[4] + dy,
                                b[5],
                            )
                        )
                        print(
                            f"[droid_task] env_{ei} table not found, using offset from env_0",
                            flush=True,
                        )
                    else:
                        table_bounds.append(None)
                        print(
                            f"[droid_task] env_{ei} table not found, no fallback",
                            flush=True,
                        )
        else:
            table_prim = _find_table_prim(stage, preferred_root="/Environment")
            if table_prim is not None:
                mn, mx, _ = _compute_world_aabb(stage, table_prim)
                table_bounds = compute_asset_placement_bounds(
                    mn,
                    mx,
                    vertical_range_m=vertical_range_m,
                    horizontal_range_m=horizontal_range_m,
                    edge_margin_m=table_edge_margin_m,
                )
        for _ in range(10):
            sim_app.update()

    strict_contact_metadata = None
    if strict_task_enabled:
        if not pool_prim_paths:
            raise RuntimeError("Strict Infinigen tasks require a non-empty asset pool")
        _ensure_table_collisions(stage)
        strict_contact_metadata = prepare_strict_contact_metadata(
            stage,
            pool_prim_paths,
            num_envs_per_proc,
        )
        for _ in range(2):
            sim_app.update()

    isaac_env_cfg = EnvCfg()

    def _camera_dim_from_env(name):
        value = os.environ.get(name)
        if value is None or value == "":
            return None
        dim = int(value)
        if dim <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
        return dim

    default_cam_h = _camera_dim_from_env("DROID_CAMERA_HEIGHT")
    default_cam_w = _camera_dim_from_env("DROID_CAMERA_WIDTH")
    ext_cam_h = _camera_dim_from_env("DROID_EXTERNAL_CAMERA_HEIGHT") or default_cam_h
    ext_cam_w = _camera_dim_from_env("DROID_EXTERNAL_CAMERA_WIDTH") or default_cam_w
    wrist_cam_h = _camera_dim_from_env("DROID_WRIST_CAMERA_HEIGHT") or default_cam_h
    wrist_cam_w = _camera_dim_from_env("DROID_WRIST_CAMERA_WIDTH") or default_cam_w
    if ext_cam_h is not None:
        isaac_env_cfg.scene.external_cam.height = ext_cam_h
    if ext_cam_w is not None:
        isaac_env_cfg.scene.external_cam.width = ext_cam_w
    if wrist_cam_h is not None:
        isaac_env_cfg.scene.wrist_cam.height = wrist_cam_h
    if wrist_cam_w is not None:
        isaac_env_cfg.scene.wrist_cam.width = wrist_cam_w
    if any(x is not None for x in (ext_cam_h, ext_cam_w, wrist_cam_h, wrist_cam_w)):
        print(
            "[droid_task] camera resolution "
            f"external={isaac_env_cfg.scene.external_cam.height}x"
            f"{isaac_env_cfg.scene.external_cam.width} "
            f"wrist={isaac_env_cfg.scene.wrist_cam.height}x"
            f"{isaac_env_cfg.scene.wrist_cam.width}",
            flush=True,
        )
    if os.environ.get("RLINF_FIXED_EVAL_ENV_SEED") == "1":
        isaac_env_cfg.seed = base_seed + int(proc_index)
        print(
            f"[droid_task] fixed eval isaac_env_cfg.seed={isaac_env_cfg.seed} "
            f"(base={base_seed}, proc_index={proc_index})",
            flush=True,
        )
    isaac_env_cfg.scene.num_envs = num_envs_per_proc
    isaac_env_cfg.strict_task_mode = strict_task_enabled
    if num_envs_per_proc > 1:
        # env_spacing 必须与房间间距一致
        isaac_env_cfg.scene.env_spacing = _ENV_SPACING

    isaac_env_cfg.scene.scene_sublayer_loader.spawn = None

    if _prim_exists(stage, "/World/spehre") or _prim_exists(stage, "/World/sphere"):
        isaac_env_cfg.scene.sphere_light.spawn = None

    if _prim_exists(stage, "/World/envs/env_0/robot/external_cam"):
        isaac_env_cfg.scene.external_cam.spawn = None
        isaac_env_cfg.scene.external_cam.prim_path = "{ENV_REGEX_NS}/robot/external_cam"

    # Scene-baked camera prims need USD attribute patches; cfg.spawn values only
    # apply when IsaacLab creates a fresh camera prim.
    def _patch_usd_camera_intrinsics(path_template: str, focal_length: float, label: str):
        patched = 0
        for env_i in range(num_envs_per_proc):
            path = path_template.replace("env_0", f"env_{env_i}")
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                prim = stage.GetPrimAtPath(path_template)
            if prim.IsValid():
                cam = UsdGeom.Camera(prim)
                cam.GetFocalLengthAttr().Set(float(focal_length))
                cam.GetFocusDistanceAttr().Set(28.0)
                cam.GetHorizontalApertureAttr().Set(float(infinigen_env_cfg.CAMERA_HORIZONTAL_APERTURE))
                cam.GetVerticalApertureAttr().Set(float(infinigen_env_cfg.CAMERA_VERTICAL_APERTURE))
                patched += 1
        print(
            f"[droid_task] {label} intrinsics fixed on {patched} env(s) "
            f"(focal={focal_length:g} "
            f"horiz_ap={infinigen_env_cfg.CAMERA_HORIZONTAL_APERTURE:g} "
            f"vert_ap={infinigen_env_cfg.CAMERA_VERTICAL_APERTURE:g}) "
            "for 288x512 camera capture",
            flush=True,
        )

    try:
        _patch_usd_camera_intrinsics(
            "/World/envs/env_0/robot/external_cam",
            infinigen_env_cfg.EXTERNAL_CAMERA_FOCAL_LENGTH,
            "external_cam",
        )
        _patch_usd_camera_intrinsics(
            "/World/envs/env_0/robot/Gripper/Robotiq_2F_85/base_link/wrist_cam",
            infinigen_env_cfg.WRIST_CAMERA_FOCAL_LENGTH,
            "wrist_cam",
        )
    except Exception as e:
        print(f"[droid_task] camera intrinsic patch failed: {e}", flush=True)

    isaac_env_cfg.scene.robot.init_state.pos = env_origin
    isaac_env_cfg.viewer.lookat = env_origin
    isaac_env_cfg.viewer.eye = (
        env_origin[0] + 4.5,
        env_origin[1],
        env_origin[2] + 6.0,
    )

    from benchmark.sim.isaac_compat import replicate_env0_specs

    _n_copied = replicate_env0_specs(stage, num_envs_per_proc)
    if _n_copied:
        print(
            f"[droid_task] replicated scene-baked env_0 specs "
            f"({_n_copied} layer copies) for Isaac Lab 3 cloning",
            flush=True,
        )
    env = gym.make(isaaclab_env_id, cfg=isaac_env_cfg, render_mode="rgb_array").unwrapped
    if strict_contact_metadata is not None:
        validate_strict_contact_metadata(stage, strict_contact_metadata)
    # Attach asset pool info to env for use by reset EventTerm
    # Multi-env: pool_prim_paths is list[list[str]], table_bounds is list[tuple]
    # Single-env: pool_prim_paths is list[str], table_bounds is tuple
    env._asset_pool_paths = pool_prim_paths
    env._asset_pool_captions = pool_captions
    env._asset_table_bounds = table_bounds
    env._asset_env_origins = grid_origins
    env._asset_source_json = assets_json_path
    env._asset_num_preload_assets = num_preload_assets
    env._rlinf_proc_index = proc_index
    env._infinigen_task_config = task_config
    env._asset_distractor_config = distractor_placement.to_dict()
    env._asset_fixed_target_by_env = fixed_asset_by_env
    if strict_contact_metadata is not None:
        env._strict_contact_metadata = strict_contact_metadata
    return env
