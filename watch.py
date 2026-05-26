"""Live simulation viewer — auto-reloads latest checkpoint every 30 seconds.

Watches the spot_gallop log directory. When a new model_XXXX.pt appears,
the policy weights are hot-swapped without restarting Isaac Sim.

Gait modes (number keys):
  1  Walk    (~1.0 m/s)   2  Trot    (~2.5 m/s)   3  Gallop  (~4.5 m/s)
Direction: W/↑ forward, S/↓ back, A/← turn left, D/→ turn right,
           Q strafe left, E strafe right, SPACE full stop
"""

import argparse, sys, os, glob, time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--log_dir", type=str,
    default=r"C:\Users\Owner\Projects\IsaacLab\IsaacLab\logs\rsl_rl\spot_gallop",
    help="Root log dir — watches all sub-runs for the latest checkpoint.",
)
parser.add_argument("--reload_interval", type=int, default=30,
                    help="Seconds between checkpoint reload checks.")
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

# ── helpers ────────────────────────────────────────────────────────────────────
def find_latest_checkpoint(log_dir: str) -> str | None:
    """Return the most recently modified .pt file under log_dir."""
    matches = glob.glob(os.path.join(log_dir, "**", "model_*.pt"), recursive=True)
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def get_iteration(path: str) -> int:
    """Extract iteration number from model_XXXX.pt filename."""
    try:
        return int(os.path.basename(path).replace("model_", "").replace(".pt", ""))
    except ValueError:
        return -1


def load_weights(runner: OnPolicyRunner, path: str, device: str):
    """Hot-swap actor + critic weights from checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "actor_state_dict" in ckpt:
        runner.alg.actor.load_state_dict(ckpt["actor_state_dict"], strict=False)
    if "critic_state_dict" in ckpt:
        runner.alg.critic.load_state_dict(ckpt["critic_state_dict"], strict=False)

# ── gait modes ─────────────────────────────────────────────────────────────────
MODES = {
    "walk":   (1.0, 0.4, 0.6),
    "trot":   (2.5, 0.5, 0.8),
    "gallop": (4.5, 0.3, 0.4),
}
MODE_KEYS  = ["walk", "trot", "gallop"]
mode_index = [1]   # default = trot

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
    if event.type == carb_input.KeyboardEventType.KEY_PRESS:
        if k == K.KEY_1:
            mode_index[0] = 0
            print(f"[MODE] Walk    — {MODES['walk'][0]} m/s")
        elif k == K.KEY_2:
            mode_index[0] = 1
            print(f"[MODE] Trot    — {MODES['trot'][0]} m/s")
        elif k == K.KEY_3:
            mode_index[0] = 2
            print(f"[MODE] Gallop  — {MODES['gallop'][0]} m/s")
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

# ── find initial checkpoint ────────────────────────────────────────────────────
initial_ckpt = find_latest_checkpoint(args_cli.log_dir)
if not initial_ckpt:
    raise FileNotFoundError(
        f"No checkpoint found under: {args_cli.log_dir}\n"
        "Start training first with train.py."
    )
print(f"[INFO] Initial checkpoint: {initial_ckpt}  (iter {get_iteration(initial_ckpt)})")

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

device = "cuda:0"
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)

# load initial checkpoint
load_weights(runner, initial_ckpt, device)
policy = runner.get_inference_policy(device=device)
current_ckpt = initial_ckpt
current_iter = get_iteration(initial_ckpt)

# ── keyboard setup ─────────────────────────────────────────────────────────────
input_iface = carb_input.acquire_input_interface()
keyboard    = omni.appwindow.get_default_app_window().get_keyboard()
input_iface.subscribe_to_keyboard_events(keyboard, on_key)
cmd_term = env.unwrapped.command_manager.get_term("base_velocity")

print(f"\n══════════════════════════════════════════════════════")
print(f"  Spot Gallop Watcher — reloads checkpoint every {args_cli.reload_interval}s")
print( "══════════════════════════════════════════════════════")
print( "  Gait mode:")
print( "    1  Walk    (1.0 m/s)    2  Trot  (2.5 m/s)  [active]")
print( "    3  Gallop  (4.5 m/s) — bounding / flight phase")
print( "  Direction:  W/↑ forward  S/↓ back  A/← left  D/→ right")
print( "              Q strafe-left  E strafe-right  SPACE stop")
print( "  (click viewport first to capture keyboard focus)")
print( "══════════════════════════════════════════════════════\n")

# ── simulation loop ────────────────────────────────────────────────────────────
obs = env.get_observations()
last_reload_time = time.time()

while simulation_app.is_running():
    step_start = time.time()

    # ── periodic checkpoint check ──────────────────────────────────────────────
    if time.time() - last_reload_time > args_cli.reload_interval:
        latest = find_latest_checkpoint(args_cli.log_dir)
        if latest and get_iteration(latest) > current_iter:
            print(f"[RELOAD] iter {current_iter} → {get_iteration(latest)}  ({os.path.basename(latest)})")
            load_weights(runner, latest, device)
            policy = runner.get_inference_policy(device=device)
            current_ckpt = latest
            current_iter = get_iteration(latest)
        last_reload_time = time.time()

    # ── step ───────────────────────────────────────────────────────────────────
    vx, vy, vyaw = compute_vel()
    cmd_term.command[:, 0] = vx
    cmd_term.command[:, 1] = vy
    cmd_term.command[:, 2] = vyaw

    with torch.inference_mode():
        actions = policy(obs)
        obs, _, dones, _ = env.step(actions)
        policy.reset(dones)

    sleep = env.unwrapped.step_dt - (time.time() - step_start)
    if sleep > 0:
        time.sleep(sleep)

env.close()
simulation_app.close()
