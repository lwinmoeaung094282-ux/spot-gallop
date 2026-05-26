"""Fine-tune Spot gallop policy warm-started from pretrained trot checkpoint."""

import argparse, sys, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Fine-tune Spot gallop from trot policy.")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument(
    "--pretrained", type=str,
    default=r"C:\Users\Owner\Projects\IsaacLab\IsaacLab\.pretrained_checkpoints\rsl_rl\Isaac-Velocity-Flat-Spot-v0\checkpoint.pt",
    help="Pretrained trot checkpoint to warm-start from.",
)
parser.add_argument(
    "--resume", type=str, default=None,
    help="Resume training from a gallop checkpoint (loads weights + optimizer + iteration).",
)
parser.add_argument("--max_iterations", type=int, default=12000)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True   # always headless for training
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- Isaac Sim is up ---
import time, importlib.metadata as metadata
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

# put /home/lwin on path so spot_gallop package is importable
sys.path.insert(0, r"\\wsl$\Ubuntu\home\lwin")

import isaaclab_tasks  # noqa: F401 — registers built-in envs first
import spot_gallop     # noqa: F401 — registers our gallop envs

from spot_gallop.env_cfg import SpotGallopEnvCfg
from spot_gallop.agent_cfg import SpotGallopPPORunnerCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

# ── env ────────────────────────────────────────────────────────────────────────
env_cfg = SpotGallopEnvCfg()
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.sim.device = args_cli.device if args_cli.device else "cuda:0"

env = gym.make("Isaac-Velocity-Gallop-Spot-v0", cfg=env_cfg)
agent_cfg = SpotGallopPPORunnerCfg()
agent_cfg.max_iterations = args_cli.max_iterations
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

# ── logging — reuse existing run dir when resuming ────────────────────────────
if args_cli.resume:
    # keep logs in the same folder as the checkpoint being resumed
    log_dir = os.path.dirname(args_cli.resume)
else:
    log_dir = os.path.join(
        r"C:\Users\Owner\Projects\IsaacLab\IsaacLab\logs", "rsl_rl", agent_cfg.experiment_name,
        time.strftime("%Y-%m-%d_%H-%M-%S"),
    )
os.makedirs(log_dir, exist_ok=True)
print(f"[INFO] Logging to: {log_dir}")

# ── runner ─────────────────────────────────────────────────────────────────────
agent_cfg_converted = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
runner = OnPolicyRunner(
    env, agent_cfg_converted.to_dict(), log_dir=log_dir, device=env_cfg.sim.device
)

# ── checkpoint loading ─────────────────────────────────────────────────────────
if args_cli.resume:
    # RESUME: load weights + optimizer + iteration counter → continues from checkpoint
    print(f"\n[INFO] Resuming from: {args_cli.resume}")
    runner.load(args_cli.resume)
    print(f"[INFO] Resuming from iteration {runner.current_learning_iteration}/{args_cli.max_iterations}\n")
else:
    # WARM-START: load weights only, fresh optimizer, iteration resets to 0
    pretrained_path = args_cli.pretrained
    if os.path.exists(pretrained_path):
        print(f"\n[INFO] Warm-starting from pretrained trot policy: {pretrained_path}")
        ckpt = torch.load(pretrained_path, map_location=env_cfg.sim.device, weights_only=False)
        if "actor_state_dict" in ckpt:
            runner.alg.actor.load_state_dict(ckpt["actor_state_dict"], strict=False)
            print("[INFO] Loaded actor weights.")
        if "critic_state_dict" in ckpt:
            runner.alg.critic.load_state_dict(ckpt["critic_state_dict"], strict=False)
            print("[INFO] Loaded critic weights.")
        runner.current_learning_iteration = 0
        print("[INFO] Warm-start complete. Training from iteration 0.\n")
    else:
        print(f"[WARN] No pretrained checkpoint found at: {pretrained_path}")
        print("[WARN] Training from scratch.\n")

# ── training phases ────────────────────────────────────────────────────────────
print("=" * 60)
print("  PHASE GUIDE (watch tensorboard):")
print("  0 – 2k  iter : fast trot emerges, gait reward rises")
print("  2k – 5k iter : trot breaks down, proto-bounding appears")
print("  5k – 12k iter: clean bound + flight_phase reward fires")
print("=" * 60)

remaining = args_cli.max_iterations - runner.current_learning_iteration
if remaining <= 0:
    print(f"[INFO] Already at {runner.current_learning_iteration}/{args_cli.max_iterations}. Nothing to train.")
else:
    print(f"[INFO] Training for {remaining} more iterations (target: {args_cli.max_iterations}).")
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)

env.close()
simulation_app.close()
