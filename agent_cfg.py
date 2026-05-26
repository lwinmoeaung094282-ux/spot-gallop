"""PPO runner config for Spot gallop fine-tuning."""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class SpotGallopPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Fine-tuning config — warm-started from pretrained trot policy.

    Key changes vs trot training config:
      - max_iterations: 12,000 (not 20,000 — warm-start needs fewer)
      - learning_rate: 1e-4 (10× lower — conservative to preserve locomotion)
      - desired_kl: 0.008 (tighter — prevents large policy shifts)
      - max_grad_norm: 0.5 (reduced — safer updates)
      - entropy_coef: 0.005 (higher — more exploration for new gait)
    """

    num_steps_per_env = 24
    max_iterations    = 12_000
    save_interval     = 25          # save often to track gait transition
    experiment_name   = "spot_gallop"
    store_code_state  = False

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,          # up from 0.0025 — more exploration
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-4,          # 10× lower than trot (1e-3)
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.008,            # tighter than trot (0.01)
        max_grad_norm=0.5,           # reduced from 1.0
    )
