# Adapted for standalone V2 evaluation. Package imports are local.
"""
init_franka.py — Franka 机械臂配置（场景中已有，不再 spawn）

scene.usdc 中已经包含了机械臂 prim（{ENV_REGEX_NS}/robot），
所以 spawn=None，IsaacLab 会直接在该路径寻找已有 prim 并接管控制。
初始关节角度、actuator 参数与原始配置保持一致。
"""

import numpy as np
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from benchmark.sim.isaac_compat import isaaclab_quat

Set_Franka = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/robot",
    spawn=None,  # 场景中已有机械臂 prim，不 spawn 新的
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0, 0, 0),
        rot=isaaclab_quat((1, 0, 0, 0)),  # WXYZ identity
        joint_pos={
            "panda_joint1": 0.0,
            "panda_joint2": -1 / 5 * np.pi,
            "panda_joint3": 0.0,
            "panda_joint4": -4 / 5 * np.pi,
            "panda_joint5": 0.0,
            "panda_joint6": 3 / 5 * np.pi,
            "panda_joint7": 0,
            "finger_joint": 0.0,
            "right_outer.*": 0.0,
            "left_inner.*": 0.0,
            "right_inner.*": 0.0,
        },
    ),
    soft_joint_pos_limit_factor=1,
    actuators={
        "panda_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-4]"],
            effort_limit=87.0,
            velocity_limit=2.175,
            stiffness=400.0,
            damping=80.0,
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            effort_limit=12.0,
            velocity_limit=2.61,
            stiffness=400.0,
            damping=80.0,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint"],
            stiffness=None,
            damping=None,
            velocity_limit=1.0,
        ),
    },
)
