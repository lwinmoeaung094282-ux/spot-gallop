# Spot Gallop — Teaching Boston Dynamics Spot to Bound with RL Warm-Start

Fine-tuning the pretrained Isaac Lab Spot locomotion policy to produce a **bounding/galloping gait** with a full suspension phase — all four feet off the ground simultaneously.

Built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) + [RSL-RL](https://github.com/leggedrobotics/rsl_rl).

---

## What this is

The official Isaac Lab Spot policy is trained to **trot** (diagonal leg pairs). This project rewires the reward function so the same network learns to **bound** (front/rear leg pairs) with an explicit flight phase reward that fires only when all four feet are airborne at speed.

Training uses the pretrained trot weights as a warm start — the network already knows how to walk and balance, so it only needs to restructure its gait rather than learn locomotion from scratch.

---

## How it works

**Warm-start RL fine-tuning:**
1. Load pretrained trot checkpoint (actor + critic weights only)
2. Reset optimizer and iteration counter to 0
3. Train for 12 000 PPO iterations with the gallop reward set

The gait transition happens in three phases:

| Iterations | What happens |
|------------|-------------|
| 0 – 2k     | Fast trot emerges; gait reward rises |
| 2k – 5k    | Trot breaks down; proto-bounding appears |
| 5k – 12k   | Clean bound + flight phase reward fires |

**Key reward changes from trot:**

| Term | Trot | Gallop | Reason |
|------|------|--------|--------|
| `gait` foot pairs | FL+HR, FR+HL (diagonal) | FL+FR, HL+HR (front/rear) | Defines the bound gait |
| `air_time` mode_time | 0.3 s | 0.5 s | Longer flight arc |
| `flight_phase` | — | +4.0 | Rewards full suspension phase |
| `base_motion` penalty | −2.0 | −0.3 | Allows vertical body oscillation |
| `base_orientation` penalty | −3.0 | −0.5 | Allows forward pitch at speed |

---

## Project structure

```
spot_gallop/
├── train.py        # RL fine-tuning (warm-start or resume)
├── play.py         # Visualize trained policy with multi-gait keyboard control
├── watch.py        # Live viewer — hot-swaps checkpoint every 30s during training
├── env_cfg.py      # Gallop environment and reward config
├── rewards.py      # flight_phase_reward — custom reward for full suspension
├── agent_cfg.py    # PPO hyperparameters (conservative LR for fine-tuning)
└── __init__.py     # Gym environment registration
```

---

## Training

```bat
set PYTHONPATH=C:\Users\Owner\miniconda3\envs\env_isaaclab\Lib\site-packages
C:\isaacsim\python.bat \\wsl$\Ubuntu\home\lwin\spot_gallop\train.py ^
    --num_envs 4096 ^
    --pretrained "path\to\trot\checkpoint.pt"
```

Resume from a checkpoint:
```bat
C:\isaacsim\python.bat \\wsl$\Ubuntu\home\lwin\spot_gallop\train.py ^
    --resume "logs\rsl_rl\spot_gallop\<run>\model_XXXX.pt"
```

---

## Visualization

```bat
C:\isaacsim\python.bat \\wsl$\Ubuntu\home\lwin\spot_gallop\play.py ^
    --checkpoint "logs\rsl_rl\spot_gallop\<run>\model_11999.pt"
```

**Keyboard controls** (click viewport first):

| Key | Action |
|-----|--------|
| `1` | Walk mode — 1.0 m/s |
| `2` | Trot mode — 2.5 m/s (default) |
| `3` | **Gallop mode — 4.5 m/s** (triggers flight phase) |
| `W` / `↑` | Forward |
| `S` / `↓` | Backward |
| `A` / `←` | Turn left |
| `D` / `→` | Turn right |
| `Q` / `E` | Strafe left / right |
| `SPACE` | Full stop |

Switch to mode `3`, hold `W`, and watch Spot leave the ground.

---

## Requirements

- Isaac Sim 5.1 (`C:\isaacsim`)
- Isaac Lab (installed alongside Isaac Sim)
- `rsl-rl-lib >= 5.0` (`env_isaaclab` conda environment)
- Pretrained Spot flat-terrain checkpoint from Isaac Lab
