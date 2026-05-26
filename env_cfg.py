"""Spot gallop (bounding) environment config — warm-started from trot policy."""
from __future__ import annotations

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import isaaclab_tasks.manager_based.locomotion.velocity.config.spot.mdp as spot_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot.flat_env_cfg import SpotFlatEnvCfg

import spot_gallop.rewards as gallop_mdp


@configclass
class SpotGallopRewardsCfg:
    """Reward terms for bounding gait fine-tuned from the trot policy.

    Key changes vs trot:
      - GaitReward pairs flipped to front/rear (FL+FR, HL+HR) → bound
      - air_time mode_time raised 0.3 → 0.5 s (longer flight)
      - flight_phase reward added (rewards full suspension)
      - base_motion penalty relaxed (-2.0 → -0.3) to allow vertical oscillation
      - base_orientation penalty relaxed (-3.0 → -0.5) to allow pitch
      - foot_clearance removed (conflicts with bound posture)
    """

    # ── task rewards ──────────────────────────────────────────────────────────

    # Core bound gait enforcer: front pair (FL+FR) sync, rear pair (HL+HR) sync,
    # the two pairs must be OUT of sync with each other.
    gait = RewardTermCfg(
        func=spot_mdp.GaitReward,
        weight=12.0,
        params={
            "std": 0.1,
            "max_err": 0.2,
            "velocity_threshold": 1.0,
            "synced_feet_pair_names": (
                ("fl_foot", "fr_foot"),   # front pair in sync
                ("hl_foot", "hr_foot"),   # rear pair in sync
            ),
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )

    # Velocity tracking — identical to trot but with ramp at high speed
    base_linear_velocity = RewardTermCfg(
        func=spot_mdp.base_linear_velocity_reward,
        weight=5.0,
        params={"std": 1.0, "ramp_rate": 0.5, "ramp_at_vel": 1.5,
                "asset_cfg": SceneEntityCfg("robot")},
    )

    base_angular_velocity = RewardTermCfg(
        func=spot_mdp.base_angular_velocity_reward,
        weight=5.0,
        params={"std": 2.0, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Longer air+contact target time — bound has slower cadence, bigger flight arc
    air_time = RewardTermCfg(
        func=spot_mdp.air_time_reward,
        weight=6.0,
        params={
            "mode_time": 0.5,            # up from 0.3 s
            "velocity_threshold": 1.0,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )

    # NEW — rewards the full suspension phase (all 4 feet off ground)
    flight_phase = RewardTermCfg(
        func=gallop_mdp.flight_phase_reward,
        weight=4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_threshold": 2.0,   # only fires above 2 m/s
            "force_threshold": 1.0,
        },
    )

    # ── penalties ─────────────────────────────────────────────────────────────

    action_smoothness = RewardTermCfg(
        func=spot_mdp.action_smoothness_penalty, weight=-1.0
    )

    # RELAXED: bound has asymmetric foot timing per leg pair — less strict
    air_time_variance = RewardTermCfg(
        func=spot_mdp.air_time_variance_penalty,
        weight=-0.3,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )

    # RELAXED: gallop needs vertical body oscillation — was -2.0
    base_motion = RewardTermCfg(
        func=spot_mdp.base_motion_penalty,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # RELAXED: gallop involves forward pitch at high speed — was -3.0
    base_orientation = RewardTermCfg(
        func=spot_mdp.base_orientation_penalty,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    foot_slip = RewardTermCfg(
        func=spot_mdp.foot_slip_penalty,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 1.0,
        },
    )

    joint_acc = RewardTermCfg(
        func=spot_mdp.joint_acceleration_penalty,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_h[xy]")},
    )

    # RELAXED: bound uses more extreme joint excursions — was -0.7
    joint_pos = RewardTermCfg(
        func=spot_mdp.joint_position_penalty,
        weight=-0.3,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stand_still_scale": 3.0,
            "velocity_threshold": 1.0,
        },
    )

    # RELAXED: bound is more torque-intensive — was -5e-4
    joint_torques = RewardTermCfg(
        func=spot_mdp.joint_torques_penalty,
        weight=-2e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )

    # RELAXED: fast hip extension needed for bound — was -1e-2
    joint_vel = RewardTermCfg(
        func=spot_mdp.joint_velocity_penalty,
        weight=-5e-3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_h[xy]")},
    )

    # foot_clearance intentionally removed — conflicts with bound posture


@configclass
class SpotGallopEnvCfg(SpotFlatEnvCfg):
    """Spot bounding env — inherits full scene/terrain/obs setup from trot env,
    overrides only rewards and velocity command range."""

    rewards: SpotGallopRewardsCfg = SpotGallopRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        # Extend forward speed ceiling, restrict lateral/yaw for clean bound
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 5.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.rel_standing_envs = 0.05  # fewer standing envs


@configclass
class SpotGallopEnvCfg_PLAY(SpotGallopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 5
        self.scene.terrain.terrain_generator.curriculum = False
        self.scene.terrain.max_init_terrain_level = None
        self.observations.policy.enable_corruption = False
        self.commands.base_velocity.debug_vis = False
