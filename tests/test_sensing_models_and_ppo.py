"""Tests for MEDARecurrentPolicy (M2/M3/M4), transfer warm-start, and train_sensing_aware_ppo."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from drl_meda.config import BiochipConfig, DegradationConfig, PPOConfig, RewardConfig
from drl_meda.model import MEDACnnPolicy, MEDARecurrentPolicy
from drl_meda.ppo import load_checkpoint, save_checkpoint, train_sensing_aware_ppo
from drl_meda.sensing_faults import make_fault_preset, sample_domain_randomized_fault_config


def test_recurrent_hybrid_and_active_policy_shapes_gradients_and_transfer(tmp_path: Path) -> None:
    src_cnn = MEDACnnPolicy(obs_shape=(30, 30, 3), num_actions=8)

    # Test M1 (6-ch CNN transfer warm-start)
    m1 = MEDACnnPolicy(obs_shape=(30, 30, 6), num_actions=8)
    m1.init_from_pretrained_cnn(src_cnn, channel_map=(0, 2, 3))
    # Feeding equivalent 3 channels in slots (0, 2, 3) with zeros elsewhere must yield identical logits!
    x3 = torch.rand(2, 30, 30, 3)
    x6 = torch.zeros(2, 30, 30, 6)
    x6[..., 0] = x3[..., 0]
    x6[..., 2] = x3[..., 1]
    x6[..., 3] = x3[..., 2]
    with torch.no_grad():
        l3, v3 = src_cnn.forward(x3)
        l6, v6 = m1.forward(x6)
    torch.testing.assert_close(l3, l6, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v3, v6, atol=1e-5, rtol=1e-5)

    # Test M4 (6-ch Active Hybrid GRU + Asymmetric Critic + Aux Fault Head)
    m4 = MEDARecurrentPolicy(
        obs_shape=(30, 30, 6),
        num_actions=8,
        critic_obs_shape=(30, 30, 6),
        gru_hidden_size=128,
        use_aux_fault_head=True,
        active_sensing=True,
        use_belief_filter=True,
    )
    m4.init_from_pretrained_cnn(src_cnn, channel_map=(0, 2, 3))

    T, B = 8, 4
    obs_seq = torch.rand(T, B, 30, 30, 6)
    priv_seq = torch.rand(T, B, 30, 30, 6)
    h0 = m4.init_hidden(B)
    dones_seq = torch.zeros(T, B)
    dones_seq[4, 1] = 1.0  # Mid-sequence episode boundary reset!
    dir_act = torch.randint(0, 8, (T, B))
    sense_act = torch.randint(0, 3, (T, B))

    lp, ent, val, aux = m4.evaluate_sequences(obs_seq, h0, dones_seq, dir_act, sense_act, priv_seq)
    assert lp.shape == (T, B)
    assert ent.shape == (T, B)
    assert val.shape == (T, B)
    assert aux is not None and aux.shape == (T, B, 10, 10, 2)

    loss = -lp.mean() + val.pow(2).mean() + aux.pow(2).mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m4.gru.parameters())

    # Checkpoint round-trip exactness
    ckpt = tmp_path / "m4_test.pt"
    save_checkpoint(m4, ckpt, metadata={"method": "M4"})
    loaded, meta = load_checkpoint(ckpt, device="cpu")
    assert isinstance(loaded, MEDARecurrentPolicy)
    assert meta["method"] == "M4"
    with torch.no_grad():
        lp2, _, val2, aux2 = loaded.evaluate_sequences(obs_seq, h0, dones_seq, dir_act, sense_act, priv_seq)
    torch.testing.assert_close(lp, lp2)
    torch.testing.assert_close(val, val2)
    assert aux2 is not None
    torch.testing.assert_close(aux, aux2)


def test_smoke_train_all_sensing_aware_architectures() -> None:
    bio = BiochipConfig(width=16, height=16, droplet_sizes=(2, 3))
    deg = DegradationConfig(fault_rate=0.05)
    eval_cfg = make_fault_preset("09_unified_moderate")

    configs = [
        ("B1", PPOConfig(arch="cnn", use_belief_filter=False, n_envs=2, steps_per_epoch=64, rollout_steps=32, minibatch_size=32, ppo_epochs=1, eval_episodes_per_epoch=4, device="cpu"), RewardConfig()),
        ("M1", PPOConfig(arch="cnn", use_belief_filter=True, n_envs=2, steps_per_epoch=64, rollout_steps=32, minibatch_size=32, ppo_epochs=1, eval_episodes_per_epoch=4, device="cpu"), RewardConfig()),
        ("M2", PPOConfig(arch="gru", use_belief_filter=False, use_asymmetric_critic=True, gru_hidden_size=64, seq_len=8, n_envs=2, steps_per_epoch=64, rollout_steps=32, minibatch_size=32, ppo_epochs=1, eval_episodes_per_epoch=4, device="cpu"), RewardConfig()),
        ("M3", PPOConfig(arch="hybrid", use_belief_filter=True, use_asymmetric_critic=True, use_aux_fault_head=True, gru_hidden_size=64, seq_len=8, n_envs=2, steps_per_epoch=64, rollout_steps=32, minibatch_size=32, ppo_epochs=1, eval_episodes_per_epoch=4, device="cpu"), RewardConfig()),
        ("M4", PPOConfig(arch="active_hybrid", use_belief_filter=True, use_asymmetric_critic=True, use_aux_fault_head=True, active_sensing=True, gru_hidden_size=64, seq_len=8, n_envs=2, steps_per_epoch=64, rollout_steps=32, minibatch_size=32, ppo_epochs=1, eval_episodes_per_epoch=4, device="cpu"), RewardConfig(alpha_sense=0.2)),
    ]

    for label, ppo_cfg, rew_cfg in configs:
        pol, hist = train_sensing_aware_ppo(
            biochip_cfg=bio,
            degradation_cfg=deg,
            reward_cfg=rew_cfg,
            ppo_cfg=ppo_cfg,
            n_epochs=1,
            fault_sampler=lambda rng, _a=ppo_cfg.active_sensing: sample_domain_randomized_fault_config(rng, active_sensing=_a),
            eval_sensing_cfg=eval_cfg,
            verbose=False,
        )
        assert len(hist.epochs) == 2, f"{label} expected epoch 0 and epoch 1"
        assert np.isfinite(hist.epochs[-1].mean_score)
        assert 0.0 <= hist.epochs[-1].success_rate <= 1.0
