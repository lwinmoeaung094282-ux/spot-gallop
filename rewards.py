"""Extra reward functions for the Spot gallop/bound task."""
from __future__ import annotations
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def flight_phase_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    velocity_threshold: float = 2.0,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward simultaneous airtime of all 4 feet (the gallop suspension phase).

    Only fires when the robot is moving fast enough to distinguish a deliberate
    flight phase from simply falling over.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    # shape: (num_envs, history, num_bodies)
    net_forces = contact_sensor.data.net_forces_w_history
    # max force over history for each foot body
    max_forces = torch.max(
        torch.norm(net_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1
    )[0]  # (num_envs, num_feet)

    # 1 when ALL feet are off the ground simultaneously
    all_feet_air = (max_forces < force_threshold).all(dim=-1).float()

    # gate by forward speed — no reward for flight caused by falling
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    speed_gate = (body_vel > velocity_threshold).float()

    return all_feet_air * speed_gate
