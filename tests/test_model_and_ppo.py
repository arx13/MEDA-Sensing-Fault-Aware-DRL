"""Unit tests for Table I CNN architecture, PPO2 training, LR scheduler, and checkpoints."""

from pathlib import Path
import tempfile

import torch

from drl_meda.config import BiochipConfig, DegradationConfig, PPOConfig, RewardConfig
from drl_meda.model import MEDACnnPolicy
from drl_meda.ppo import load_checkpoint, save_checkpoint, train_ppo, update_learning_rate


def test_cnn_policy_shapes_and_transfer_clone() -> None:
    for shape in ((30, 30, 3), (60, 60, 3), (180, 180, 3)):
        pol = MEDACnnPolicy(obs_shape=shape, num_actions=8)
        x = torch.rand(4, *shape)
        logits, values = pol(x)
        assert logits.shape == (4, 8)
        assert values.shape == (4,)

    src = MEDACnnPolicy((30, 30, 3), 8)
    dst = src.clone_for_transfer()
    for p1, p2 in zip(src.parameters(), dst.parameters()):
        assert torch.allclose(p1, p2)
        assert p1.data_ptr() != p2.data_ptr()


def test_dynamic_lr_scheduler() -> None:
    cfg = PPOConfig(lr_init=3.5e-4, lr_min=1e-6, lr_decay=0.7, lr_success_threshold=0.99)
    assert update_learning_rate(3.5e-4, 0.95, cfg) == 3.5e-4
    assert update_learning_rate(3.5e-4, 0.99, cfg) == 3.5e-4
    assert abs(update_learning_rate(3.5e-4, 0.995, cfg) - 3.5e-4 * 0.7) < 1e-12
    assert update_learning_rate(1.1e-6, 1.0, cfg) == 1e-6


def test_ppo2_smoke_train_and_checkpoint_roundtrip() -> None:
    b_cfg = BiochipConfig(width=12, height=12, droplet_sizes=(2, 3), k_max_alpha=1.5)
    d_cfg = DegradationConfig(fault_rate=0.0)
    r_cfg = RewardConfig()
    ppo_cfg = PPOConfig(
        unified_obs_size=(30, 30),
        n_envs=4,
        steps_per_epoch=2048,
        rollout_steps=128,
        minibatch_size=128,
        eval_episodes_per_epoch=30,
        eval_deterministic=True,
        seed=7,
        device="cpu",
    )
    policy, history = train_ppo(b_cfg, d_cfg, r_cfg, ppo_cfg, n_epochs=2, verbose=False)
    assert len(history.epochs) == 3  # Epoch 0, 1, 2
    assert all(0.0 <= m.success_rate <= 1.0 for m in history.epochs)
    assert history.epochs[-1].entropy > 0.0
    assert history.epochs[-1].value_loss >= 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Path(tmpdir) / "test_policy.pt"
        save_checkpoint(policy, ckpt, metadata={"test": True})
        loaded, meta = load_checkpoint(ckpt)
        assert meta["test"] is True
        test_obs = torch.rand(2, 30, 30, 3)
        l1, v1 = policy(test_obs)
        l2, v2 = loaded(test_obs)
        assert torch.allclose(l1, l2)
        assert torch.allclose(v1, v2)
