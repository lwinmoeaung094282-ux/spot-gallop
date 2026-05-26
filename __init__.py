"""Register Spot gallop gym environments."""
import gymnasium as gym
from spot_gallop.env_cfg import SpotGallopEnvCfg, SpotGallopEnvCfg_PLAY
from spot_gallop.agent_cfg import SpotGallopPPORunnerCfg

gym.register(
    id="Isaac-Velocity-Gallop-Spot-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SpotGallopEnvCfg,
        "rsl_rl_cfg_entry_point": SpotGallopPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Velocity-Gallop-Spot-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SpotGallopEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": SpotGallopPPORunnerCfg,
    },
)
