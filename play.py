"""Visualize trained Spot gallop policy — single robot, multi-mode keyboard control.

Gait modes (number keys):
  1  Walk    — slow, stable locomotion   (~1.0 m/s)
  2  Trot    — medium speed diagonal gait (~2.5 m/s)  [default]
  3  Gallop  — high-speed bounding with flight phase  (~4.5 m/s)

Direction (WASD / arrow keys):
  W / ↑      forward at current mode speed
  S / ↓      backward
  A / ←      turn left
  D / ↓      turn right
  Q          strafe left
  E          strafe right
  SPACE      full stop (hold)
"""

import argparse, sys, os, time, glob
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, default=None,
                    help="Path to gallop .pt checkpoint. Defaults to latest in logs/.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata
import gymnasium as gym
import torch
import carb.input as carb_input
import omni.appwindow

sys.path.insert(0, r"\\wsl$\Ubuntu\home\lwin")
import isaaclab_tasks  # noqa: F401
import spot_gallop     # noqa: F401

from spot_gallop.env_cfg import SpotGallopEnvCfg_PLAY
from spot_gallop.agent_cfg import SpotGallopPPORunnerCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from rsl_rl.runners import OnPolicyRunner

# ── gait modes ─────────────────────────────────────────────────────────────────
# Each mode: (forward_speed, lateral_speed, yaw_speed)
MODES = {
    "walk":   (1.0, 0.4, 0.6),   # slow and stable; trot emerges
    "trot":   (2.5, 0.5, 0.8),   # brisk diagonal trot
    "gallop": (4.5, 0.3, 0.4),   # full bound — lat/yaw capped for stability
}
MODE_KEYS  = ["walk", "trot", "gallop"]
mode_index = [1]   # mutable container so on_key can update it; default = trot

# ── keyboard state ─────────────────────────────────────────────────────────────
keys_held = set()

def on_key(event, *args, **kwargs):
    k = event.input
    K = carb_input.KeyboardInput
    if event.type in (carb_input.KeyboardEventType.KEY_PRESS,
                      carb_input.KeyboardEventType.KEY_REPEAT):
        keys_held.add(k)
    elif event.type == carb_input.KeyboardEventType.KEY_RELEASE:
        keys_held.discard(k)

    # Mode switch — only on fresh key press (not repeat)
    if event.type == carb_input.KeyboardEventType.KEY_PRESS:
        if k == K.KEY_1:
            mode_index[0] = 0
            name = MODE_KEYS[0]
            print(f"[MODE] Walk    — {MODES[name][0]} m/s")
        elif k == K.KEY_2:
            mode_index[0] = 1
            name = MODE_KEYS[1]
            print(f"[MODE] Trot    — {MODES[name][0]} m/s")
        elif k == K.KEY_3:
            mode_index[0] = 2
            name = MODE_KEYS[2]
            print(f"[MODE] Gallop  — {MODES[name][0]} m/s  (watch for flight phase!)")
    return True

def compute_vel():
    K = carb_input.KeyboardInput
    spd_lin, spd_lat, spd_yaw = MODES[MODE_KEYS[mode_index[0]]]

    x   =  spd_lin if K.W in keys_held or K.UP    in keys_held else \
          -spd_lin if K.S in keys_held or K.DOWN  in keys_held else 0.0
    y   =  spd_lat if K.Q in keys_held else \
          -spd_lat if K.E in keys_held else 0.0
    yaw =  spd_yaw if K.A in keys_held or K.LEFT  in keys_held else \
          -spd_yaw if K.D in keys_held or K.RIGHT in keys_held else 0.0

    if K.SPACE in keys_held:
        x = y = yaw = 0.0
    return x, y, yaw

# ── env ────────────────────────────────────────────────────────────────────────
env_cfg = SpotGallopEnvCfg_PLAY()
env_cfg.scene.terrain = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="plane",
    collision_group=-1,
)
env_cfg.curriculum.terrain_levels = None
env_cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)
env_cfg.commands.base_velocity.debug_vis = False

env = gym.make("Isaac-Velocity-Gallop-Spot-Play-v0", cfg=env_cfg)
agent_cfg = SpotGallopPPORunnerCfg()
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

# ── checkpoint ─────────────────────────────────────────────────────────────────
if args_cli.checkpoint:
    resume_path = args_cli.checkpoint
else:
    log_root = r"C:\Users\Owner\Projects\IsaacLab\IsaacLab\logs\rsl_rl\spot_gallop"
    matches = sorted(glob.glob(os.path.join(log_root, "*", "model_*.pt")))
    if not matches:
        raise FileNotFoundError(
            f"No gallop checkpoint found in {log_root}\n"
            "Run train.py first or pass --checkpoint <path>."
        )
    resume_path = matches[-1]

print(f"[INFO] Checkpoint: {resume_path}")
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(resume_path)
policy = runner.get_inference_policy(device=env.unwrapped.device)

# ── keyboard setup ─────────────────────────────────────────────────────────────
input_iface = carb_input.acquire_input_interface()
keyboard    = omni.appwindow.get_default_app_window().get_keyboard()
input_iface.subscribe_to_keyboard_events(keyboard, on_key)
cmd_term = env.unwrapped.command_manager.get_term("base_velocity")

print("\n══════════════════════════════════════════════════════")
print("  Spot Gallop — Multi-Gait Control")
print("══════════════════════════════════════════════════════")
print("  Gait mode:")
print("    1  Walk    (1.0 m/s) — slow, stable")
print("    2  Trot    (2.5 m/s) — diagonal trot  [active]")
print("    3  Gallop  (4.5 m/s) — bounding with flight phase")
print("")
print("  Direction:")
print("    W / ↑    forward       S / ↓    backward")
print("    A / ←    turn left     D / →    turn right")
print("    Q        strafe left   E        strafe right")
print("    SPACE    full stop")
print("")
print("  Tip: switch to mode 3 and hold W — watch Spot")
print("       leave the ground in a full gallop!")
print("  (click the viewport first to capture keyboard focus)")
print("══════════════════════════════════════════════════════\n")

# ── simulation loop ────────────────────────────────────────────────────────────
obs = env.get_observations()
while simulation_app.is_running():
    start = time.time()

    vx, vy, vyaw = compute_vel()
    cmd_term.command[:, 0] = vx
    cmd_term.command[:, 1] = vy
    cmd_term.command[:, 2] = vyaw

    with torch.inference_mode():
        actions = policy(obs)
        obs, _, dones, _ = env.step(actions)
        policy.reset(dones)

    sleep = env.unwrapped.step_dt - (time.time() - start)
    if sleep > 0:
        time.sleep(sleep)

env.close()
simulation_app.close()
