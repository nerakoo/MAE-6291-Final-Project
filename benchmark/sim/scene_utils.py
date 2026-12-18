# Adapted for standalone V2 evaluation. Package imports are local.
"""
scene_utils.py — USD stage 操作工具函数。
直接搬运自 env_file/RLinf_env/run_policy.py（已验证可用）。

所有 pxr import 放在函数内部，因为需要 AppLauncher 启动后才可用。
"""

from pathlib import Path


def _get_stage_from_isaaclab():
    """获取当前 IsaacLab/IsaacSim 的 USD Stage 对象。"""
    import isaaclab.sim as sim_utils

    if hasattr(sim_utils, "get_current_stage"):
        st = sim_utils.get_current_stage()
        if st is not None:
            return st

    # Isaac Lab 3.x (Isaac Sim 6.x) keeps the helper in isaaclab.sim.utils.stage.
    try:
        from isaaclab.sim.utils.stage import get_current_stage

        st = get_current_stage()
        if st is not None:
            return st
    except ImportError:
        pass

    # Isaac Lab 3.x returns None until a SimulationContext owns the stage;
    # use the Kit USD context directly so we do not create a SimulationContext
    # here (ManagerBasedEnv must create it later).
    try:
        import omni.usd

        st = omni.usd.get_context().get_stage()
        if st is not None:
            return st
    except ImportError:
        pass

    from isaaclab.sim import SimulationContext

    sim = SimulationContext.instance()
    if sim is None:
        try:
            sim = SimulationContext(stage_units_in_meters=1.0)
        except TypeError:
            # Isaac Lab 3.x: SimulationContext(cfg) no longer takes stage units.
            sim = SimulationContext()
    for attr in ("stage", "_stage"):
        if hasattr(sim, attr):
            st = getattr(sim, attr)
            if st is not None:
                return st

    raise RuntimeError("Failed to obtain USD stage via IsaacLab.")


def _prim_exists(stage, path: str) -> bool:
    return stage.GetPrimAtPath(path).IsValid()


def ensure_dome_light(
    stage,
    prim_path: str = "/World/DomeLight_Fallback",
    intensity: float = 50000.0,
    verbose: bool = True,
) -> None:
    """
    如果场景的 DomeLight 纹理丢失，创建一个纯色 DomeLight 作为环境光 fallback。
    避免远景全黑。
    """
    from pxr import Gf, UsdLux

    # 检查是否已有可用的 DomeLight
    for prim in stage.Traverse():
        if prim.GetTypeName() == "DomeLight":
            # 检查纹理是否存在
            tex_attr = prim.GetAttribute("inputs:texture:file")
            if tex_attr and tex_attr.Get():
                import os

                tex_path = str(tex_attr.Get()).replace("@", "")
                if os.path.isfile(tex_path):
                    if verbose:
                        print(
                            f"[dome_light] Existing DomeLight has valid texture: {tex_path}",
                            flush=True,
                        )
                    return
                else:
                    # 纹理丢失，清除引用让它用纯色
                    tex_attr.Clear()
                    prim.GetAttribute("inputs:intensity").Set(intensity)
                    if verbose:
                        print(
                            f"[dome_light] Cleared missing texture from {prim.GetPath()}, set intensity={intensity}",
                            flush=True,
                        )
                    return

    # 没有 DomeLight，创建一个
    dome = UsdLux.DomeLight.Define(stage, prim_path)
    dome.GetIntensityAttr().Set(intensity)
    dome.GetColorAttr().Set(Gf.Vec3f(0.8, 0.8, 0.8))
    if verbose:
        print(
            f"[dome_light] Created fallback DomeLight at {prim_path}, intensity={intensity}",
            flush=True,
        )


def _find_table_prim(stage, preferred_root="/Environment"):
    """在 stage 中查找桌子 prim（优先在 preferred_root 下搜索）。"""
    from pxr import Usd

    def _iter_under(path):
        root = stage.GetPrimAtPath(path)
        if not root.IsValid():
            return
        for prim in Usd.PrimRange(root):
            yield prim

    def _is_table(prim):
        low = prim.GetName().lower()
        return ("tabledining" in low or "table" in low) and "chair" not in low

    for prim in _iter_under(preferred_root):
        if _is_table(prim):
            return prim
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if _is_table(prim):
            return prim
    return None


def _compute_world_aabb(stage, prim):
    """返回 prim 在世界坐标系下的 AABB：(min, max, center)。"""
    import numpy as np
    from pxr import Usd, UsdGeom

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = bbox_cache.ComputeWorldBound(prim).GetBox()
    mn = np.array(box.GetMin(), dtype=np.float32)
    mx = np.array(box.GetMax(), dtype=np.float32)
    return mn, mx, (mn + mx) * 0.5


def compute_asset_placement_bounds(
    table_min,
    table_max,
    *,
    vertical_range_m=(-0.35, 0.25),
    horizontal_range_m=(-0.50, 0.50),
    edge_margin_m=0.15,
    placement_height_offset_m=0.03,
):
    """Return center-relative XY placement bounds clipped to the table.

    ``vertical_range_m`` maps to world X (robot-facing edge to far edge);
    ``horizontal_range_m`` maps to world Y (parallel to the table edge).
    The returned XY values describe allowed asset-center coordinates.
    """
    import math

    def _axis_range(name, values):
        try:
            lower, upper = (float(value) for value in values)
        except (TypeError, ValueError):
            raise ValueError(
                f"{name} must contain exactly two numeric values"
            ) from None
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise ValueError(f"{name} values must be finite")
        if lower > upper:
            raise ValueError(f"{name} lower bound must not exceed upper bound")
        return lower, upper

    vertical_min, vertical_max = _axis_range("vertical_range_m", vertical_range_m)
    horizontal_min, horizontal_max = _axis_range(
        "horizontal_range_m", horizontal_range_m
    )
    edge_margin_m = float(edge_margin_m)
    placement_height_offset_m = float(placement_height_offset_m)
    if not math.isfinite(edge_margin_m) or edge_margin_m < 0:
        raise ValueError("edge_margin_m must be a finite non-negative value")
    if not math.isfinite(placement_height_offset_m) or placement_height_offset_m < 0:
        raise ValueError(
            "placement_height_offset_m must be a finite non-negative value"
        )

    table_min_x, table_min_y, _ = (float(value) for value in table_min)
    table_max_x, table_max_y, table_max_z = (float(value) for value in table_max)
    center_x = 0.5 * (table_min_x + table_max_x)
    center_y = 0.5 * (table_min_y + table_max_y)

    safe_min_x = table_min_x + edge_margin_m
    safe_max_x = table_max_x - edge_margin_m
    safe_min_y = table_min_y + edge_margin_m
    safe_max_y = table_max_y - edge_margin_m
    min_x = max(center_x + vertical_min, safe_min_x)
    max_x = min(center_x + vertical_max, safe_max_x)
    min_y = max(center_y + horizontal_min, safe_min_y)
    max_y = min(center_y + horizontal_max, safe_max_y)

    if min_x > max_x:
        raise ValueError(
            "No valid vertical placement interval remains after table-edge clipping"
        )
    if min_y > max_y:
        raise ValueError(
            "No valid horizontal placement interval remains after table-edge clipping"
        )

    base_z = table_max_z + placement_height_offset_m
    return (
        min_x,
        min_y,
        base_z,
        max_x,
        max_y,
        base_z,
    )


def compute_env_origin_from_table(
    stage,
    *,
    table_root="/Environment",
    spawn_side="right",
    edge_margin=0.0,
    table_mount_z_offset=0.002,
    fallback=(0.0, 0.0, 0.75),
):
    """
    根据桌子的 AABB 计算机器人的放置原点。
    返回 (env_origin, table_center, table_prim_path)。
    直接搬运自 run_policy.py。
    """
    table_prim = _find_table_prim(stage, preferred_root=table_root)
    if table_prim is None or not table_prim.IsValid():
        fb = tuple(float(x) for x in fallback)
        return fb, fb, None

    mn, mx, center = _compute_world_aabb(stage, table_prim)

    def clamp(v, lo, hi):
        return float(max(lo, min(hi, v)))

    safe = max(0.01, float(edge_margin))
    x_lo, x_hi = float(mn[0] + safe), float(mx[0] - safe)
    y_lo, y_hi = float(mn[1] + safe), float(mx[1] - safe)

    pos = center.copy()
    pos[2] = float(mx[2] + table_mount_z_offset)

    side = (spawn_side or "right").lower()
    if side == "right":
        pos[0] = float(mx[0] - edge_margin)
        pos[1] = clamp(float(center[1]), y_lo, y_hi)
    elif side == "left":
        pos[0] = float(mn[0] + edge_margin)
        pos[1] = clamp(float(center[1]), y_lo, y_hi)
    elif side == "front":
        pos[1] = float(mx[1] - edge_margin)
        pos[0] = clamp(float(center[0]), x_lo, x_hi)
    elif side == "back":
        pos[1] = float(mn[1] + edge_margin)
        pos[0] = clamp(float(center[0]), x_lo, x_hi)
    else:
        pos[0] = float(mx[0] - edge_margin)
        pos[1] = clamp(float(center[1]), y_lo, y_hi)

    pos[0] = clamp(float(2.0 * center[0] - pos[0]), x_lo, x_hi)
    pos[1] = clamp(float(2.0 * center[1] - pos[1]), y_lo, y_hi)

    return (
        (float(pos[0]), float(pos[1]), float(pos[2])),
        (float(center[0]), float(center[1]), float(center[2])),
        str(table_prim.GetPath()),
    )


def load_stage_sublayer_pxr(stage, usd_path: str, *, verbose: bool = True) -> None:
    """
    把 USDC 文件以 sublayer 方式加载进当前 stage。

    关键处理：在加载前先用 Sdf.Layer 在内存中删除冲突的根级 prim spec
    （physicsScene / Replicator / Render），避免 OmniGraph SDGPipeline 与
    IsaacLab 相机初始化产生冲突。

    注意：不调用 stage.Reload()，否则会从磁盘重新读取文件，撤销内存修改。
    """
    import os

    from pxr import Sdf

    usd_path = str(Path(usd_path).expanduser().resolve())
    usd_dir = str(Path(usd_path).parent)
    old_cwd = os.getcwd()

    try:
        os.chdir(usd_dir)
        if verbose:
            print(f"[sublayer] cwd -> {usd_dir}", flush=True)

        # 1. 在内存中剔除冲突 prim spec
        sublayer = Sdf.Layer.FindOrOpen(usd_path)
        if sublayer is not None:
            with Sdf.ChangeBlock():
                for name in ("physicsScene", "Replicator", "Render"):
                    if name in sublayer.pseudoRoot.nameChildren:
                        del sublayer.pseudoRoot.nameChildren[name]
                        if verbose:
                            print(f"[sublayer] stripped: /{name}", flush=True)
        else:
            if verbose:
                print(f"[sublayer] WARNING: could not open: {usd_path}", flush=True)

        # 2. 加入 stage subLayerPaths，USD 自动重新合成
        root_layer = stage.GetRootLayer()
        sublayers = list(root_layer.subLayerPaths)
        if usd_path not in sublayers:
            sublayers.append(usd_path)
            root_layer.subLayerPaths = sublayers
            if verbose:
                print(f"[sublayer] added: {usd_path}", flush=True)
        else:
            if verbose:
                print(f"[sublayer] already present: {usd_path}", flush=True)

    finally:
        os.chdir(old_cwd)
        if verbose:
            print(f"[sublayer] cwd restore -> {old_cwd}", flush=True)


# ---------------------------------------------------------------------------
# Assets physics helpers (搬运自 set_environment.py L121-228)
# ---------------------------------------------------------------------------


def _is_valid_mesh(prim) -> bool:
    """检查 prim 是不是有实际顶点的 Mesh。"""
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        if points is None or len(points) == 0:
            return False
    return True


def _has_colliders(root_prim) -> bool:
    """检查子树里是否已有 CollisionAPI。"""
    from pxr import Usd, UsdPhysics

    for desc_prim in Usd.PrimRange(root_prim):
        if desc_prim.HasAPI(UsdPhysics.CollisionAPI):
            return True
    return False


def _add_colliders(root_prim, approximation_type="convexHull"):
    """给所有有效 Mesh 子 prim 加 collision（来自 eval 系统验证过的代码）。"""
    from pxr import Usd, UsdGeom, UsdPhysics

    for desc_prim in Usd.PrimRange(root_prim):
        if not _is_valid_mesh(desc_prim):
            continue
        if desc_prim.IsA(UsdGeom.Gprim):
            if not desc_prim.HasAPI(UsdPhysics.CollisionAPI):
                collision_api = UsdPhysics.CollisionAPI.Apply(desc_prim)
            else:
                collision_api = UsdPhysics.CollisionAPI(desc_prim)
            collision_api.CreateCollisionEnabledAttr(True)
        if desc_prim.IsA(UsdGeom.Mesh):
            if not desc_prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(desc_prim)
            else:
                mesh_collision_api = UsdPhysics.MeshCollisionAPI(desc_prim)
            mesh_collision_api.CreateApproximationAttr().Set(approximation_type)


def _add_rigid_body_dynamics(prim, disable_gravity=False):
    """配置动态刚体（来自 eval 系统验证过的代码）。"""
    from pxr import Usd, UsdGeom, UsdPhysics

    try:
        from pxr import PhysxSchema
    except ImportError:
        PhysxSchema = None

    # 关键：引用资产默认是 instanceable，PhysX 无法修改 instanceable prim
    if prim.IsInstanceable():
        prim.SetInstanceable(False)

    # 确保 mesh 子节点的 collision 用 convexHull
    for child_prim in Usd.PrimRange(prim):
        if not _is_valid_mesh(child_prim):
            continue
        if child_prim.IsA(UsdGeom.Mesh):
            if child_prim.HasAPI(UsdPhysics.CollisionAPI) or child_prim.HasAPI(
                UsdPhysics.MeshCollisionAPI
            ):
                if not child_prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(child_prim)
                else:
                    mesh_collision_api = UsdPhysics.MeshCollisionAPI(child_prim)
                mesh_collision_api.CreateApproximationAttr().Set("convexHull")

    # RigidBody API
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        rigid_body_api = UsdPhysics.RigidBodyAPI.Apply(prim)
    else:
        rigid_body_api = UsdPhysics.RigidBodyAPI(prim)
    rigid_body_api.CreateRigidBodyEnabledAttr(True)

    # PhysX-specific rigid body API (控制重力等) — 精确匹配 eval 参考实现
    if PhysxSchema is not None:
        if not prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
            physx_rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        else:
            physx_rb_api = PhysxSchema.PhysxRigidBodyAPI(prim)
        physx_rb_api.GetDisableGravityAttr().Set(disable_gravity)


def add_colliders_and_rigid_body_dynamics(prim, disable_gravity=False):
    """给 prim 添加 collision + RigidBody（与参考实现完全一致，不设 MassAPI）。"""
    if not prim.IsValid():
        return
    if not _has_colliders(prim):
        _add_colliders(prim)
    _add_rigid_body_dynamics(prim, disable_gravity=disable_gravity)


def _find_assets_root(stage):
    """查找 Assets 根 prim（/World/Assets 或含 target/distractor/container 子节点的 Assets prim）。"""
    direct = stage.GetPrimAtPath("/World/Assets")
    if direct.IsValid():
        return direct

    best = None
    try:
        for prim in stage.Traverse():
            if not prim.IsValid():
                continue
            if prim.GetName() != "Assets":
                continue
            p = prim.GetPath().pathString
            for g in ("target", "distractor", "container"):
                child = stage.GetPrimAtPath(p + f"/{g}")
                if child.IsValid():
                    best = prim
                    break
            if best is not None:
                break
    except Exception:
        pass
    return best


def _apply_collision_to_mesh_descendants(root_prim):
    """给 mesh 后代加 CollisionAPI + convexHull（搬自参考实现 set_environment.py:121）。"""
    from pxr import Usd, UsdPhysics

    for p in Usd.PrimRange(root_prim):
        if not p.IsValid():
            continue
        if p.GetTypeName() == "Mesh":
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(p)
            if not p.HasAPI(UsdPhysics.MeshCollisionAPI):
                mesh_col = UsdPhysics.MeshCollisionAPI.Apply(p)
            else:
                mesh_col = UsdPhysics.MeshCollisionAPI(p)
            mesh_col.GetApproximationAttr().Set("convexHull")


def _ensure_dynamic_rigidbody(prim, mass: float = 0.2):
    """确保 prim 是动态刚体（与参考实现 _ensure_dynamic_rigidbody 完全一致）。

    处理步骤：
    1. RigidBodyAPI: rigidBodyEnabled=True, kinematicEnabled=False
    2. MassAPI: mass=0.2kg（没有质量 PhysX 碰撞响应失效）
    3. collision: 给所有 mesh 后代加 convexHull CollisionAPI
    """
    from pxr import UsdPhysics

    if not prim.IsValid():
        return

    # 1. RigidBody API
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
    else:
        rb = UsdPhysics.RigidBodyAPI(prim)

    try:
        kin = rb.GetKinematicEnabledAttr()
        if kin:
            kin.Set(False)
    except Exception:
        pass

    try:
        en = rb.GetRigidBodyEnabledAttr()
        if en:
            en.Set(True)
    except Exception:
        pass

    # 2. MassAPI
    if not prim.HasAPI(UsdPhysics.MassAPI):
        mapi = UsdPhysics.MassAPI.Apply(prim)
    else:
        mapi = UsdPhysics.MassAPI(prim)

    try:
        m_attr = mapi.GetMassAttr()
        if m_attr and (not m_attr.HasAuthoredValueOpinion()):
            m_attr.Set(float(mass))
    except Exception:
        pass

    # 3. Collision on mesh descendants
    _apply_collision_to_mesh_descendants(prim)


def startup_make_assets_interactive(env, env_ids, mass: float = 0.2):
    """EventTerm 回调：启动时给 Assets 物体注入动态刚体物理 + 质量。"""
    stage = _get_stage_from_isaaclab()

    assets_root = _find_assets_root(stage)
    if assets_root is None or (not assets_root.IsValid()):
        print("[AssetsPhysics] Assets root not found. Skipping.", flush=True)
        return

    assets_root_path = assets_root.GetPath().pathString
    groups = ["target", "distractor", "container", "pool"]
    total = 0
    per_group = {}

    for g in groups:
        gprim = stage.GetPrimAtPath(f"{assets_root_path}/{g}")
        if not gprim.IsValid():
            continue
        cnt = 0
        for child in gprim.GetChildren():
            if not child.IsValid():
                continue
            _ensure_dynamic_rigidbody(child, mass=mass)
            cnt += 1
            total += 1
        per_group[g] = cnt

    # Multi-env: also process pool_env_N groups

    for child in stage.GetPrimAtPath(assets_root_path).GetChildren():
        name = child.GetName()
        if name.startswith("pool_env_"):
            cnt = 0
            for asset_prim in child.GetChildren():
                if not asset_prim.IsValid():
                    continue
                _ensure_dynamic_rigidbody(asset_prim, mass=mass)
                cnt += 1
                total += 1
            per_group[name] = cnt

    print(
        f"[AssetsPhysics] root={assets_root_path}, total={total}, per_group={per_group}, mass={mass}",
        flush=True,
    )

    # Multi-env: 确保所有 env 的桌面都有碰撞体
    # sublayer 复制的场景可能丢失 PhysX collision mesh
    _ensure_table_collisions(stage)


def _ensure_table_collisions(stage):
    """给所有 env 的桌面 prim 加 CollisionAPI（防止 sublayer 复制丢失碰撞）。"""
    from pxr import Usd, UsdPhysics

    env_roots = ["/Environment"]
    # 找所有 /Environment_env_N
    pseudo_root = stage.GetPseudoRoot()
    for child in pseudo_root.GetChildren():
        name = child.GetName()
        if name.startswith("Environment_env_"):
            env_roots.append(f"/{name}")

    total_fixed = 0
    for env_root in env_roots:
        root_prim = stage.GetPrimAtPath(env_root)
        if not root_prim.IsValid():
            continue
        for prim in Usd.PrimRange(root_prim):
            name_lower = prim.GetName().lower()
            if "table" in name_lower and "chair" not in name_lower:
                # 给桌面及其所有 mesh 后代加 collision
                _apply_collision_to_mesh_descendants(prim)
                # 桌面本身也加 CollisionAPI
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI.Apply(prim)
                total_fixed += 1

    if total_fixed > 0:
        print(
            f"[TableCollision] Ensured collision on {total_fixed} table prims across {len(env_roots)} envs",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Transform / bounds helpers (搬运自 env_file/RLinf_env/src/utils.py)
# ---------------------------------------------------------------------------


def set_transform_attributes(
    prim,
    location=None,
    orientation=None,
    rotation=None,
    scale=None,
    reset_velocity=True,
):
    """设置 prim 的 translate/rotate/scale，并清零刚体速度。"""
    from pxr import Sdf, UsdGeom, UsdPhysics

    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()

    if location is not None:
        attr = prim.GetAttribute("xformOp:translate")
        if attr.IsValid() and attr.GetTypeName() == Sdf.ValueTypeNames.Float3:
            op = xform.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionFloat)
        else:
            op = xform.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
        op.Set(location)

    if orientation is not None:
        attr = prim.GetAttribute("xformOp:orient")
        if attr.IsValid() and attr.GetTypeName() == Sdf.ValueTypeNames.Quatd:
            op = xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
        else:
            op = xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionFloat)
        op.Set(orientation)
    elif rotation is not None:
        attr = prim.GetAttribute("xformOp:rotateXYZ")
        if attr.IsValid() and attr.GetTypeName() == Sdf.ValueTypeNames.Float3:
            op = xform.AddRotateXYZOp(precision=UsdGeom.XformOp.PrecisionFloat)
        else:
            op = xform.AddRotateXYZOp(precision=UsdGeom.XformOp.PrecisionDouble)
        op.Set(rotation)

    if scale is not None:
        attr = prim.GetAttribute("xformOp:scale")
        if attr.IsValid() and attr.GetTypeName() == Sdf.ValueTypeNames.Float3:
            op = xform.AddScaleOp(precision=UsdGeom.XformOp.PrecisionFloat)
        else:
            op = xform.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble)
        op.Set(scale)

    if reset_velocity and prim.HasAPI(UsdPhysics.RigidBodyAPI):
        from pxr import Gf as _Gf

        rb = UsdPhysics.RigidBodyAPI(prim)
        vel = rb.GetVelocityAttr()
        if vel.IsValid():
            vel.Set(_Gf.Vec3f(0, 0, 0))
        ang = rb.GetAngularVelocityAttr()
        if ang.IsValid():
            ang.Set(_Gf.Vec3f(0, 0, 0))


def compute_prim_native_size(prim):
    """计算 prim 世界坐标包围盒的最大边长。"""
    from pxr import Usd, UsdGeom

    try:
        imageable = UsdGeom.Imageable(prim)
        bound = imageable.ComputeWorldBound(
            Usd.TimeCode.Default(), UsdGeom.Tokens.default_
        )
        box_range = bound.ComputeAlignedBox()
        size_vec = box_range.GetSize()
        return max(size_vec[0], size_vec[1], size_vec[2])
    except Exception as e:
        print(f"[scene_utils] Failed to compute bounds for {prim.GetName()}: {e}")
        return 0.0


def get_local_bottom_offset(prim):
    """返回 prim 本地坐标包围盒的最低 Z 值（用于计算桌面放置抬升量）。"""
    from pxr import Usd, UsdGeom

    try:
        imageable = UsdGeom.Imageable(prim)
        bound = imageable.ComputeLocalBound(
            Usd.TimeCode.Default(), UsdGeom.Tokens.default_
        )
        box_range = bound.ComputeAlignedBox()
        return box_range.GetMin()[2]
    except Exception:
        return 0.0


def resolve_scale_issues_with_metrics_assembler():
    """对整场景做一次尺度自检和修正（搬运自 env_file/RLinf_env/src/utils.py）。"""
    import omni.kit.app
    import omni.usd

    ext_manager = omni.kit.app.get_app().get_extension_manager()
    if not ext_manager.is_extension_enabled("omni.usd.metrics.assembler"):
        ext_manager.set_extension_enabled_immediate("omni.usd.metrics.assembler", True)
    from omni.metrics.assembler.core import get_metrics_assembler_interface

    stage_id = omni.usd.get_context().get_stage_id()
    get_metrics_assembler_interface().resolve_stage(stage_id)


# ---------------------------------------------------------------------------
# Grid layout (搬运自 env_file/RLinf_env/src/assets/Assets_loader.py)
# ---------------------------------------------------------------------------


def _asset_identity_values(info) -> dict[str, str | None]:
    """Return authored identity fields, preserving the manifest caption."""
    return {
        "custom:rlinf_asset_uid": info.get("uid"),
        "custom:rlinf_asset_category": info.get("category_name"),
        "custom:rlinf_asset_caption": (
            info.get("caption")
            if isinstance(info.get("caption"), str) and info["caption"].strip()
            else info.get("category_name")
        ),
        "custom:rlinf_asset_usd_path": info.get("usd_path"),
    }


def _author_asset_identity(prim, info) -> None:
    """Attach manifest identity to the spawned prim for runtime diagnostics."""
    from pxr import Sdf

    from .asset_sampling import static_asset_record_metadata

    values = _asset_identity_values(info)
    for attribute_name, value in values.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Cannot author {attribute_name}: manifest value is missing"
            )
        attribute = prim.GetAttribute(attribute_name)
        if not attribute or not attribute.IsValid():
            attribute = prim.CreateAttribute(
                attribute_name,
                Sdf.ValueTypeNames.String,
            )
        attribute.Set(value.strip())

    weight, mandatory, coverage_rounds = static_asset_record_metadata(info)
    sampling_values = {
        "custom:rlinf_static_sampling_weight": (Sdf.ValueTypeNames.Float, weight),
        "custom:rlinf_static_sampling_mandatory": (
            Sdf.ValueTypeNames.Bool,
            mandatory,
        ),
        "custom:rlinf_static_sampling_coverage_rounds": (
            Sdf.ValueTypeNames.Int,
            coverage_rounds,
        ),
    }
    for attribute_name, (value_type, value) in sampling_values.items():
        attribute = prim.GetAttribute(attribute_name)
        if not attribute or not attribute.IsValid():
            attribute = prim.CreateAttribute(attribute_name, value_type)
        attribute.Set(value)


def load_assets_pool(json_path):
    """读取 objaverse assets JSON，返回 list[dict]，每个 dict 含 target_size 字段。"""
    import json
    import os

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f) or {}

    pool = []
    for uid, info in data.items():
        if not isinstance(info, dict):
            continue
        usd_path = (info.get("usd_path") or "").strip()
        if not usd_path or not os.path.exists(usd_path):
            continue
        rec = dict(info)
        rec["uid"] = rec.get("uid") or uid

        def _f(v):
            try:
                return float(v)
            except Exception:
                return 0.0

        dims = [
            d
            for d in [
                _f(rec.get("width")),
                _f(rec.get("length")),
                _f(rec.get("height")),
            ]
            if d > 0
        ]
        rec["target_size"] = max(dims) if dims else 0.0
        rec["min_size"] = min(dims) if dims else 0.0
        # Category is the only benchmark semantic label used by asset
        # grouping, target selection and task instructions.
        raw_category = rec.get("category")
        if not isinstance(raw_category, str) or not raw_category.strip():
            raise ValueError(f"Asset {rec['uid']!r} has no non-empty string category")
        category_name = " ".join(raw_category.replace("_", " ").split())
        rec["category_name"] = category_name
        # Retain the legacy field for downstream compatibility, but derive it
        # exclusively from category rather than caption, canonical class or UID.
        rec["display_name"] = category_name
        pool.append(rec)

    from .asset_sampling import (
        apply_static_asset_sampling_plan,
        load_static_asset_sampling_plan,
        static_asset_sampling_enabled,
        static_asset_sampling_weights_path,
    )

    if static_asset_sampling_enabled():
        plan = load_static_asset_sampling_plan(static_asset_sampling_weights_path())
        pool = apply_static_asset_sampling_plan(pool, plan)
        print(
            "[static_asset_sampling] "
            f"selected={len(pool)} categories={len(plan.categories)} "
            f"weights_file={plan.source_path}",
            flush=True,
        )

    print(f"[scene_utils] Loaded {len(pool)} assets from {json_path}", flush=True)
    return pool


def spawn_asset_pool(
    stage, assets_json_path, num_assets=32, seed=None, max_grasp_width=0.07
):
    """预加载 num_assets 个 assets 到 /World/Assets/pool/，全部初始化在 z=-10 隐藏。

    返回 (prim_paths: list[str], captions: list[str])。
    每个 asset 都有 RigidBody + collision，可在运行时通过 set_world_poses 移动。
    """
    import os
    import random as _random
    import re

    from pxr import Gf, Sdf, UsdGeom

    if seed is not None:
        _random.seed(seed)

    pool = load_assets_pool(assets_json_path)
    if not pool:
        print("[scene_utils] WARNING: asset pool is empty!", flush=True)
        return [], []

    if os.environ.get("TEST_MULTI_TARGET_BY_ENV") == "1":
        chosen = pool[: min(num_assets, len(pool))]
    else:
        chosen = _random.sample(pool, min(num_assets, len(pool)))

    # 确保 /World/Assets/pool 存在
    pool_root = "/World/Assets/pool"
    if not stage.GetPrimAtPath("/World/Assets").IsValid():
        UsdGeom.Xform.Define(stage, "/World/Assets")
    if not stage.GetPrimAtPath(pool_root).IsValid():
        UsdGeom.Xform.Define(stage, pool_root)

    prim_paths = []
    captions = []

    for idx, info in enumerate(chosen):
        usd_path = info["usd_path"]
        label = re.sub(r"\s+", "_", info["category_name"])
        label = re.sub(r"[^0-9a-zA-Z_\-]+", "", label)
        if not label:
            label = "obj"

        prim_path = f"{pool_root}/asset_{idx:02d}_{label}"
        base = prim_path
        suffix = 0
        while stage.GetPrimAtPath(prim_path).IsValid():
            suffix += 1
            prim_path = f"{base}_{suffix}"

        xform = UsdGeom.Xform.Define(stage, prim_path)
        prim = xform.GetPrim()
        prim.GetReferences().AddReference(usd_path)
        _author_asset_identity(prim, info)

        # 物理
        add_colliders_and_rigid_body_dynamics(prim)

        # 缩放：target_size/native_size × grasp_correction × 0.8（与参考实现一致）
        target_size = float(info.get("target_size", 0.0) or 0.0)
        min_size = float(info.get("min_size", 0.0) or 0.0)
        native_size = compute_prim_native_size(prim)
        required_scale = 1.0
        if target_size > 0 and native_size and native_size > 1e-8:
            required_scale = target_size / native_size
            if max_grasp_width and min_size > max_grasp_width:
                required_scale *= max_grasp_width / min_size
            required_scale *= 0.8
        print(
            f"  [{idx:02d}] {label}: target={target_size:.3f} native={native_size:.4f} scale={required_scale:.4f}",
            flush=True,
        )

        # 预计算 bottom offset（必须在设 xformOps 之前，否则 ComputeLocalBound 包含 translate）
        local_min_z = get_local_bottom_offset(prim)
        z_lift = max(-local_min_z * required_scale, 0.0)

        # 存储 scale 和 z_lift 到 custom attributes
        if not prim.HasAttribute("custom:scale_min"):
            prim.CreateAttribute("custom:scale_min", Sdf.ValueTypeNames.Float)
        prim.GetAttribute("custom:scale_min").Set(float(required_scale))
        if not prim.HasAttribute("custom:z_lift"):
            prim.CreateAttribute("custom:z_lift", Sdf.ValueTypeNames.Float)
        prim.GetAttribute("custom:z_lift").Set(float(z_lift))

        # 初始位置 (隐藏在 z=-10，每个 asset 隔 2m 避免互相碰撞，scale 必须在 spawn 时设好给 PhysX)
        hide_x = (idx % 8) * 2.0
        hide_y = (idx // 8) * 2.0
        set_transform_attributes(
            prim,
            location=Gf.Vec3d(hide_x, hide_y, -10.0),
            scale=Gf.Vec3d(required_scale, required_scale, required_scale),
        )

        prim_paths.append(prim_path)
        captions.append(info["category_name"])

    print(f"[scene_utils] Spawned asset pool: {len(prim_paths)} assets", flush=True)
    for i, (p, c) in enumerate(zip(prim_paths, captions)):
        print(f"  [{i:02d}] {c} → {p}", flush=True)

    return prim_paths, captions


# ---------------------------------------------------------------------------
# Multi-env helpers (num_envs > 1 per subprocess)
# ---------------------------------------------------------------------------


def compute_grid_env_origins(num_envs: int, spacing: float = 7.0):
    """复制 IsaacLab GridCloner 的网格布局，返回各 env 的世界坐标偏移。

    Returns list of (x, y, z) tuples, length = num_envs.
    """
    import math

    if num_envs <= 0:
        return []
    cols = math.ceil(math.sqrt(num_envs))
    origins = []
    for i in range(num_envs):
        col = i % cols
        row = i // cols
        origins.append((col * spacing, row * spacing, 0.0))
    return origins


def _compute_gridcloner_origins(num_envs: int, spacing: float):
    """精确复现 IsaacLab GridCloner 的居中网格布局。

    GridCloner 源码:
        num_per_row = int(sqrt(N))
        num_rows = ceil(N / num_per_row)
        num_cols = ceil(N / num_rows)
        row_offset = 0.5 * spacing * (num_rows - 1)
        col_offset = 0.5 * spacing * (num_cols - 1)
        env_i: x = row_offset - row * spacing, y = col * spacing - col_offset
    """
    # Isaac Lab 3.x lays env origins out with isaaclab.cloner.grid_transforms,
    # which differs from the 2.x GridCloner layout for some env counts (e.g.
    # 3, 7, 8). Rooms must sit at the same origins as the robots.
    try:
        from isaaclab import cloner as _il_cloner

        if hasattr(_il_cloner, "grid_transforms"):
            positions, _ = _il_cloner.grid_transforms(
                int(num_envs), float(spacing), device="cpu"
            )
            return [tuple(float(v) for v in row) for row in positions.tolist()]
    except ImportError:
        pass

    import numpy as np

    num_per_row = int(np.sqrt(num_envs))
    if num_per_row == 0:
        num_per_row = 1
    num_rows = int(np.ceil(num_envs / num_per_row))
    num_cols = int(np.ceil(num_envs / num_rows))
    row_offset = 0.5 * spacing * (num_rows - 1)
    col_offset = 0.5 * spacing * (num_cols - 1)
    origins = []
    for i in range(num_envs):
        row = i // num_cols
        col = i % num_cols
        x = row_offset - row * spacing
        y = col * spacing - col_offset
        origins.append((x, y, 0.0))
    return origins


def replicate_scene_for_envs(
    stage, num_envs: int, env_spacing: float, scene_usdc_path: str, sim_app=None
):
    """为 multi-env 加载 N 套完整房间（全部以 sublayer 方式，确保渲染正确）。

    精确复现 GridCloner 居中网格布局，将每套房间放到对应 env 的 grid position。
    - env_0: 移动已有的 /Environment 到 grid_origins[0]
    - env_1..N-1: 创建匿名 sublayer + CopySpec，放到 grid_origins[i]

    Returns:
        grid_origins: list of (x, y, z) for each env (length = num_envs).
    """
    import os

    from pxr import Gf, Sdf, UsdGeom

    if num_envs <= 1:
        return []

    if not scene_usdc_path or not os.path.exists(scene_usdc_path):
        print(
            "[scene_utils] WARNING: scene_usdc_path not provided, cannot replicate",
            flush=True,
        )
        return []

    grid_origins = _compute_gridcloner_origins(num_envs, env_spacing)
    # TEST_ENV0_AT_ORIGIN=1: 让 env_0 留在世界原点 (0,0,0)，其他 env 用 grid。
    # 用于对齐 single-env 的渲染（baked /World/spehre 紧贴 env_0 桌面）。
    if os.environ.get("TEST_ENV0_AT_ORIGIN") == "1":
        grid_origins = [(0.0, 0.0, 0.0)] + list(grid_origins[1:])
        print(
            "[scene_utils] TEST_ENV0_AT_ORIGIN=1, overrode grid_origins[0]=(0,0,0)",
            flush=True,
        )
    print(f"[scene_utils] GridCloner origins: {grid_origins}", flush=True)

    abs_scene_path = os.path.abspath(scene_usdc_path)
    scene_dir = os.path.dirname(abs_scene_path)
    old_cwd = os.getcwd()

    os.chdir(scene_dir)
    try:
        src_layer = Sdf.Layer.FindOrOpen(abs_scene_path)
        if src_layer is None:
            print(f"[scene_utils] WARNING: cannot open {abs_scene_path}", flush=True)
            return grid_origins

        if not src_layer.GetPrimAtPath("/Environment"):
            print(
                "[scene_utils] WARNING: /Environment not found in scene layer",
                flush=True,
            )
            return grid_origins

        root_layer = stage.GetRootLayer()

        # env_0: 移动已有的 /Environment 到 grid_origins[0]
        env0_prim = stage.GetPrimAtPath("/Environment")
        if env0_prim.IsValid():
            x0, y0, z0 = grid_origins[0]
            xformable = UsdGeom.Xformable(env0_prim)
            xformable.AddTranslateOp(opSuffix="grid_offset").Set(Gf.Vec3d(x0, y0, z0))
            print(
                f"[scene_utils] moved /Environment to grid_origin ({x0:.1f},{y0:.1f},{z0:.1f})",
                flush=True,
            )

        # env_1..N-1: 创建匿名 sublayer
        for i in range(1, num_envs):
            env_path = f"/Environment_env_{i}"
            if stage.GetPrimAtPath(env_path).IsValid():
                print(f"[scene_utils] {env_path} already exists, skip", flush=True)
                continue

            anon = Sdf.Layer.CreateAnonymous(f"scene_env_{i}")
            ok = Sdf.CopySpec(
                src_layer, Sdf.Path("/Environment"), anon, Sdf.Path(env_path)
            )
            if not ok:
                print(
                    f"[scene_utils] WARNING: CopySpec failed for {env_path}", flush=True
                )
                continue

            with Sdf.ChangeBlock():
                for name in ("physicsScene", "Replicator", "Render"):
                    if name in anon.pseudoRoot.nameChildren:
                        del anon.pseudoRoot.nameChildren[name]

            # Anonymous layers have no directory, so the scene's relative
            # texture/material paths cannot resolve from them (Isaac Sim 6.x
            # renders those materials black). Anchor every relative path that
            # exists next to the scene file; MDL search-path names such as
            # "OmniPBR.mdl" are left unchanged.
            from pxr import UsdUtils

            def _anchor(asset_path, _scene_dir=scene_dir):
                if not asset_path or os.path.isabs(asset_path) or ":" in asset_path:
                    return asset_path
                candidate = os.path.normpath(os.path.join(_scene_dir, asset_path))
                return candidate if os.path.exists(candidate) else asset_path

            UsdUtils.ModifyAssetPaths(anon, _anchor)

            sublayers = list(root_layer.subLayerPaths)
            sublayers.append(anon.identifier)
            root_layer.subLayerPaths = sublayers

            xi, yi, zi = grid_origins[i]
            prim = stage.GetPrimAtPath(env_path)
            if prim.IsValid():
                xformable = UsdGeom.Xformable(prim)
                xformable.AddTranslateOp(opSuffix="grid_offset").Set(
                    Gf.Vec3d(xi, yi, zi)
                )

            print(
                f"[scene_utils] replicated scene (sublayer) → {env_path} "
                f"(grid_origin={xi:.1f},{yi:.1f},{zi:.1f})",
                flush=True,
            )

            if sim_app:
                sim_app.update()
    finally:
        os.chdir(old_cwd)

    return grid_origins


def spawn_asset_pool_multi_env(
    stage,
    assets_json_path,
    num_assets=32,
    seed=None,
    max_grasp_width=0.07,
    num_envs=1,
    env_origins=None,
    proc_index=0,
):
    """为多个 env 各创建独立的 asset pool。

    - env_0 的 pool 在 /World/Assets/pool/ (复用 spawn_asset_pool)
    - env_i 的 pool 在 /World/Assets/pool_env_{i}/，同样 assets 但 hidden 位置偏移

    Returns:
        all_env_paths: list[list[str]] — [num_envs][num_assets] prim paths
        captions: list[str] — 所有 env 共享的 caption 列表
    """
    import os
    import random as _random
    import re

    from pxr import Gf, Sdf, UsdGeom

    from benchmark.sim.grouping import (
        GrpoGroupingMode,
        resolve_runtime_grpo_grouping_mode,
    )

    if num_envs <= 1 or env_origins is None:
        # 单 env 模式：直接调用原函数，包装为嵌套 list
        paths, caps = spawn_asset_pool(
            stage, assets_json_path, num_assets, seed, max_grasp_width
        )
        return [paths], caps

    # 1. 确定要选哪些 assets（固定 seed 保证各 env 选一样的）
    pick_seed = seed if seed is not None else _random.randint(0, 2**31)
    _random.seed(pick_seed)
    pool = load_assets_pool(assets_json_path)
    if not pool:
        print("[scene_utils] WARNING: asset pool is empty!", flush=True)
        return [[] for _ in range(num_envs)], []

    # The original multi-env implementation cloned the whole k-asset pool into
    # every one of the k envs. That makes rigid bodies grow as k*k
    # (k=12 => 144 dynamic assets per proc), which can exhaust PhysX GPU memory.
    # Sparse mode keeps a small local pool per env. In aligned eval, env e maps
    # to asset e with one asset/env. In PPO training, each env can preload a
    # small pool and sample a different target on every reset.
    if os.environ.get("TEST_SPARSE_MULTI_TARGET_POOL") == "1":
        from .asset_layout import select_class_diverse_asset_window
        from .asset_sampling import (
            select_static_asset_window,
            static_asset_sampling_enabled,
            static_asset_sampling_seed,
        )
        from .scene_rotation import (
            assign_asset_groups_to_scene_slots,
            flatten_scene_buckets,
            normalize_asset_category,
            static_asset_scene_rotation_cycle_size,
            static_asset_scene_rotation_enabled,
        )

        multi_target_by_env = os.environ.get("TEST_MULTI_TARGET_BY_ENV") == "1"
        assets_per_env = int(os.environ.get("TEST_SPARSE_ASSETS_PER_ENV", "1"))
        assets_per_env = max(1, assets_per_env)
        distinct_asset_categories = (
            os.environ.get("TEST_DISTINCT_ASSET_CATEGORIES_PER_POOL") == "1"
            and assets_per_env > 1
        )
        distractor_eval = os.environ.get("RLINF_DROID_DISTRACTOR_EVAL") == "1"
        sequential_fixed_targets = (
            os.environ.get("RLINF_SEQUENTIAL_DISTRACTOR_LAYOUT") == "1"
            and os.environ.get("RLINF_SEQUENTIAL_DISTRACTOR_FIXED_TARGETS") == "1"
        )
        grouping_mode = resolve_runtime_grpo_grouping_mode()
        group_asset_pool = grouping_mode is not GrpoGroupingMode.NONE
        vertical_group_asset_pool = grouping_mode is GrpoGroupingMode.VERTICAL
        try:
            grpo_group_size = int(os.environ.get("DROID_GRPO_GROUP_SIZE", "1"))
        except ValueError:
            grpo_group_size = 1
        grpo_group_size = max(1, grpo_group_size)
        logical_pool_count = (
            num_envs
            if vertical_group_asset_pool
            else (num_envs + grpo_group_size - 1) // grpo_group_size
            if group_asset_pool
            else num_envs
        )
        if sequential_fixed_targets:
            logical_pool_count = num_envs
        # SFT v2 multi-object collection: every env loads the whole manifest
        # (all assets and their copies); placement is chosen per reset.
        v2_full_pool = os.environ.get("RLINF_V2_FULL_POOL") == "1"
        if v2_full_pool:
            assets_per_env = len(pool)
            chosen = list(pool)
        elif multi_target_by_env and not distractor_eval:
            assets_per_env = 1
            chosen = pool[: min(num_envs, len(pool))]
        else:
            needed = logical_pool_count * assets_per_env
            static_sampling = static_asset_sampling_enabled()
            if static_sampling:
                if os.environ.get("TEST_ASSET_POOL_PARTITION_BY_PROC") != "1":
                    raise RuntimeError(
                        "Static weighted asset sampling requires "
                        "TEST_ASSET_POOL_PARTITION_BY_PROC=1"
                    )
                try:
                    total_proc_count = int(
                        os.environ.get("DROID_ASSET_SHARD_TOTAL_PROCS", "1")
                    )
                    shard_index = int(
                        os.environ.get("DROID_ASSET_SHARD_INDEX", "0") or 0
                    )
                except ValueError as exc:
                    raise ValueError(
                        "DROID_ASSET_SHARD_TOTAL_PROCS and "
                        "DROID_ASSET_SHARD_INDEX must be integers"
                    ) from exc
                total_proc_count = max(1, total_proc_count)
                global_count = (
                    needed if vertical_group_asset_pool else needed * total_proc_count
                )
                global_chosen = select_static_asset_window(
                    pool,
                    shard_index=shard_index,
                    count=global_count,
                    group_size=assets_per_env,
                    rng_seed=static_asset_sampling_seed(),
                )
                if (
                    not vertical_group_asset_pool
                    and static_asset_scene_rotation_enabled()
                ):
                    category_order = tuple(
                        dict.fromkeys(
                            normalize_asset_category(asset.get("category"))
                            for asset in pool
                        )
                    )
                    scene_buckets = assign_asset_groups_to_scene_slots(
                        global_chosen,
                        group_size=assets_per_env,
                        scene_keys=tuple(range(total_proc_count)),
                        step=shard_index,
                        assets_per_category=(static_asset_scene_rotation_cycle_size()),
                        category_order=category_order,
                    )
                    bucket_sizes = tuple(len(bucket) for bucket in scene_buckets)
                    if any(size != needed for size in bucket_sizes):
                        raise RuntimeError(
                            "Static asset scene rotation must produce exactly "
                            f"{needed} assets per process; got {bucket_sizes}"
                        )
                    global_chosen = list(flatten_scene_buckets(scene_buckets))
                if vertical_group_asset_pool:
                    chosen = [
                        global_chosen[logical_i * assets_per_env + asset_i]
                        for asset_i in range(assets_per_env)
                        for logical_i in range(logical_pool_count)
                    ]
                else:
                    proc_start = int(proc_index) * needed
                    proc_stop = proc_start + needed
                    if proc_stop > len(global_chosen):
                        raise RuntimeError(
                            f"Static asset proc slice [{proc_start}:{proc_stop}] "
                            f"exceeds global window size {len(global_chosen)}"
                        )
                    chosen = global_chosen[proc_start:proc_stop]
            elif sequential_fixed_targets:
                if len(pool) < needed:
                    raise RuntimeError(
                        "Fixed target-and-distractor evaluation requires at least "
                        f"{needed} valid manifest assets for {num_envs} envs x "
                        f"{assets_per_env} assets, but only {len(pool)} were loaded"
                    )
                chosen = pool[:needed]
            elif distractor_eval and multi_target_by_env:
                chosen = pool[:needed]
            elif os.environ.get("TEST_ASSET_POOL_PARTITION_BY_PROC") == "1":
                try:
                    global_offset = int(
                        os.environ.get("TEST_ASSET_POOL_GLOBAL_OFFSET", "0") or 0
                    )
                except ValueError:
                    global_offset = 0
                proc_offset = (
                    0 if vertical_group_asset_pool else int(proc_index) * needed
                )
                unwrapped_start = global_offset + proc_offset
                if distinct_asset_categories:
                    row_major_chosen = select_class_diverse_asset_window(
                        pool,
                        start=unwrapped_start,
                        count=needed,
                        group_size=assets_per_env,
                    )
                    if vertical_group_asset_pool:
                        chosen = [
                            row_major_chosen[logical_i * assets_per_env + asset_i]
                            for asset_i in range(assets_per_env)
                            for logical_i in range(logical_pool_count)
                        ]
                    else:
                        chosen = row_major_chosen
                else:
                    start = unwrapped_start % len(pool)
                    chosen = [pool[(start + i) % len(pool)] for i in range(needed)]
            elif distinct_asset_categories:
                diverse_group_count = max(1, len(pool) // assets_per_env)
                diverse_start = _random.randrange(diverse_group_count) * assets_per_env
                chosen = select_class_diverse_asset_window(
                    pool,
                    start=diverse_start,
                    count=needed,
                    group_size=assets_per_env,
                )
            elif needed <= len(pool):
                chosen = _random.sample(pool, needed)
            else:
                chosen = []
                shuffled = pool[:]
                while len(chosen) < needed:
                    _random.shuffle(shuffled)
                    chosen.extend(shuffled)
                chosen = chosen[:needed]
        if len(chosen) < num_envs * assets_per_env:
            print(
                f"[scene_utils] sparse multi-target pool has only {len(chosen)} "
                f"assets for {num_envs} envs x {assets_per_env}; cycling assets",
                flush=True,
            )

        if not stage.GetPrimAtPath("/World/Assets").IsValid():
            UsdGeom.Xform.Define(stage, "/World/Assets")

        base_origin = env_origins[0]
        all_env_paths = []
        flat_captions = []
        nested_captions = []
        for env_i in range(num_envs):
            dx = env_origins[env_i][0] - base_origin[0]
            dy = env_origins[env_i][1] - base_origin[1]
            pool_root = (
                "/World/Assets/pool"
                if env_i == 0
                else f"/World/Assets/pool_env_{env_i}"
            )
            if not stage.GetPrimAtPath(pool_root).IsValid():
                UsdGeom.Xform.Define(stage, pool_root)

            env_paths = []
            env_captions = []
            for asset_i in range(assets_per_env):
                if v2_full_pool:
                    asset_pool_i = asset_i
                elif sequential_fixed_targets:
                    # Column-major assignment preserves env e -> manifest e for
                    # local slot 0, then takes distractors from later blocks.
                    asset_pool_i = asset_i * num_envs + env_i
                elif vertical_group_asset_pool:
                    asset_pool_i = asset_i * logical_pool_count + env_i
                else:
                    logical_i = env_i // grpo_group_size if group_asset_pool else env_i
                    asset_pool_i = logical_i * assets_per_env + asset_i
                info = chosen[asset_pool_i % len(chosen)]
                env_captions.append(info["category_name"])

                usd_path = info["usd_path"]
                label = re.sub(r"\s+", "_", info["category_name"])
                label = re.sub(r"[^0-9a-zA-Z_\-]+", "", label) or "obj"
                prim_path = f"{pool_root}/asset_{asset_i:02d}_{label}"
                base_p = prim_path
                sfx = 0
                while stage.GetPrimAtPath(prim_path).IsValid():
                    sfx += 1
                    prim_path = f"{base_p}_{sfx}"

                xform = UsdGeom.Xform.Define(stage, prim_path)
                prim = xform.GetPrim()
                prim.GetReferences().AddReference(usd_path)
                _author_asset_identity(prim, info)
                add_colliders_and_rigid_body_dynamics(prim)

                target_size = float(info.get("target_size", 0.0) or 0.0)
                min_size = float(info.get("min_size", 0.0) or 0.0)
                native_size = compute_prim_native_size(prim)
                required_scale = 1.0
                if target_size > 0 and native_size and native_size > 1e-8:
                    required_scale = target_size / native_size
                    if max_grasp_width and min_size > max_grasp_width:
                        required_scale *= max_grasp_width / min_size
                    required_scale *= 0.8

                local_min_z = get_local_bottom_offset(prim)
                z_lift = max(-local_min_z * required_scale, 0.0)

                if not prim.HasAttribute("custom:scale_min"):
                    prim.CreateAttribute("custom:scale_min", Sdf.ValueTypeNames.Float)
                prim.GetAttribute("custom:scale_min").Set(float(required_scale))
                if not prim.HasAttribute("custom:z_lift"):
                    prim.CreateAttribute("custom:z_lift", Sdf.ValueTypeNames.Float)
                prim.GetAttribute("custom:z_lift").Set(float(z_lift))

                hide_x = dx + (asset_i % 8) * 2.0
                hide_y = dy + (asset_i // 8) * 2.0
                set_transform_attributes(
                    prim,
                    location=Gf.Vec3d(hide_x, hide_y, -10.0),
                    scale=Gf.Vec3d(required_scale, required_scale, required_scale),
                )
                env_paths.append(prim_path)

            all_env_paths.append(env_paths)
            if assets_per_env == 1:
                flat_captions.append(env_captions[0])
            else:
                nested_captions.append(env_captions)

        print(
            f"[scene_utils] Spawned sparse multi-target asset pools: "
            f"{num_envs} envs x {assets_per_env} assets "
            f"(instead of {num_envs} x {num_assets}); "
            f"group_asset_pool={group_asset_pool} "
            f"vertical_group_asset_pool={vertical_group_asset_pool} "
            f"distinct_asset_categories={distinct_asset_categories} "
            f"group_size={grpo_group_size} "
            f"proc_index={proc_index} "
            f"global_offset={os.environ.get('TEST_ASSET_POOL_GLOBAL_OFFSET', '0')}",
            flush=True,
        )
        try:
            chosen_summary = [
                f"{info.get('uid', '?')}:{info['category_name']}"
                for info in chosen[
                    : min(assets_per_env * logical_pool_count, len(chosen))
                ]
            ]
            print(
                "[scene_utils] sparse chosen assets: " + " | ".join(chosen_summary),
                flush=True,
            )
        except Exception:
            pass
        return all_env_paths, flat_captions if assets_per_env == 1 else nested_captions

    if os.environ.get("TEST_MULTI_TARGET_BY_ENV") == "1":
        chosen = pool[: min(num_assets, len(pool))]
    else:
        chosen = _random.sample(pool, min(num_assets, len(pool)))

    # 2. env_0 的 pool（使用相同 chosen）
    _random.seed(pick_seed)
    base_paths, captions = spawn_asset_pool(
        stage, assets_json_path, num_assets, pick_seed, max_grasp_width
    )
    all_env_paths = [base_paths]

    # 3. env_1..N-1 各创建独立 pool，偏移到对应 env 位置
    base_origin = env_origins[0]
    for env_i in range(1, num_envs):
        dx = env_origins[env_i][0] - base_origin[0]
        dy = env_origins[env_i][1] - base_origin[1]
        _dz = env_origins[env_i][2] - base_origin[2]

        pool_root = f"/World/Assets/pool_env_{env_i}"
        if not stage.GetPrimAtPath("/World/Assets").IsValid():
            UsdGeom.Xform.Define(stage, "/World/Assets")
        if not stage.GetPrimAtPath(pool_root).IsValid():
            UsdGeom.Xform.Define(stage, pool_root)

        env_paths = []
        for idx, info in enumerate(chosen):
            usd_path = info["usd_path"]
            label = re.sub(r"\s+", "_", info["category_name"])
            label = re.sub(r"[^0-9a-zA-Z_\-]+", "", label)
            if not label:
                label = "obj"

            prim_path = f"{pool_root}/asset_{idx:02d}_{label}"
            base_p = prim_path
            sfx = 0
            while stage.GetPrimAtPath(prim_path).IsValid():
                sfx += 1
                prim_path = f"{base_p}_{sfx}"

            xform = UsdGeom.Xform.Define(stage, prim_path)
            prim = xform.GetPrim()
            prim.GetReferences().AddReference(usd_path)
            _author_asset_identity(prim, info)

            add_colliders_and_rigid_body_dynamics(prim)

            # 缩放：统一管线（与参考实现一致）
            target_size = float(info.get("target_size", 0.0) or 0.0)
            min_size = float(info.get("min_size", 0.0) or 0.0)
            native_size = compute_prim_native_size(prim)
            required_scale = 1.0
            if target_size > 0 and native_size and native_size > 1e-8:
                required_scale = target_size / native_size
                if max_grasp_width and min_size > max_grasp_width:
                    required_scale *= max_grasp_width / min_size
                required_scale *= 0.8

            # 预计算 bottom offset（必须在设 xformOps 之前）
            local_min_z = get_local_bottom_offset(prim)
            z_lift = max(-local_min_z * required_scale, 0.0)

            # 存储 scale 和 z_lift 到 custom attributes
            if not prim.HasAttribute("custom:scale_min"):
                prim.CreateAttribute("custom:scale_min", Sdf.ValueTypeNames.Float)
            prim.GetAttribute("custom:scale_min").Set(float(required_scale))
            if not prim.HasAttribute("custom:z_lift"):
                prim.CreateAttribute("custom:z_lift", Sdf.ValueTypeNames.Float)
            prim.GetAttribute("custom:z_lift").Set(float(z_lift))

            if idx < 3:  # 打印前 3 个 asset 的 scale 信息
                print(
                    f"  [env_{env_i} asset{idx}] {label}: target={target_size:.4f} native={native_size:.4f} scale={required_scale:.4f}",
                    flush=True,
                )

            # 隐藏位置 (偏移到该 env 区域的 z=-10，每个 asset 隔 2m，scale 必须在 spawn 时设好给 PhysX)
            hide_x = dx + (idx % 8) * 2.0
            hide_y = dy + (idx // 8) * 2.0
            set_transform_attributes(
                prim,
                location=Gf.Vec3d(hide_x, hide_y, -10.0),
                scale=Gf.Vec3d(required_scale, required_scale, required_scale),
            )

            env_paths.append(prim_path)

        all_env_paths.append(env_paths)
        print(
            f"[scene_utils] Spawned asset pool for env_{env_i}: {len(env_paths)} assets (offset={dx:.1f},{dy:.1f})",
            flush=True,
        )

    return all_env_paths, captions
