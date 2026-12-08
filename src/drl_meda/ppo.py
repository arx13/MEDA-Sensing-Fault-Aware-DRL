"""PPO2 training loop, dynamic LR scheduler, and traditional/transfer learning pipelines (Sec. IV)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from drl_meda.config import BiochipConfig, DegradationConfig, PPOConfig, RewardConfig, SensingFaultConfig
from drl_meda.env import VecMEDAEnv
from drl_meda.model import MEDACnnPolicy, MEDARecurrentPolicy

AnyPolicy = Union[MEDACnnPolicy, MEDARecurrentPolicy]


@dataclass
class EpochMetrics:
    epoch: int
    mean_score: float
    mean_cycles: float
    success_rate: float
    learning_rate: float
    policy_loss: float
    value_loss: float
    entropy: float
    false_term_rate: float = 0.0
    mean_sense_frac: float = 1.0
    mean_final_health: float = 1.0
    aux_loss: float = 0.0


@dataclass
class TrainingHistory:
    epochs: List[EpochMetrics] = field(default_factory=list)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "epoch": [m.epoch for m in self.epochs],
            "mean_score": [m.mean_score for m in self.epochs],
            "mean_cycles": [m.mean_cycles for m in self.epochs],
            "success_rate": [m.success_rate for m in self.epochs],
            "learning_rate": [m.learning_rate for m in self.epochs],
            "policy_loss": [m.policy_loss for m in self.epochs],
            "value_loss": [m.value_loss for m in self.epochs],
            "entropy": [m.entropy for m in self.epochs],
            "false_term_rate": [m.false_term_rate for m in self.epochs],
            "mean_sense_frac": [m.mean_sense_frac for m in self.epochs],
            "mean_final_health": [m.mean_final_health for m in self.epochs],
            "aux_loss": [m.aux_loss for m in self.epochs],
        }


def resolve_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def update_learning_rate(
    current_lr: float,
    success_rate: float,
    cfg: PPOConfig,
) -> float:
    """Dynamic learning rate scheduler (Sec. IV-B): discount by beta_eta if success > 0.99."""
    if success_rate > cfg.lr_success_threshold:
        return max(cfg.lr_decay * current_lr, cfg.lr_min)
    return current_lr


@torch.no_grad()
def evaluate_policy(
    policy: MEDACnnPolicy,
    biochip_cfg: BiochipConfig,
    degradation_cfg: DegradationConfig,
    reward_cfg: RewardConfig,
    unified_obs_size: Tuple[int, int] | None,
    n_episodes: int = 500,
    deterministic: bool = False,
    seed: int = 12345,
    device: torch.device | str = "cpu",
    n_eval_envs: int = 8,
) -> Tuple[float, float, float]:
    """Evaluate CNN policy over n_episodes random routing jobs using batched parallel envs."""
    policy.eval()
    vec = VecMEDAEnv(
        n_envs=min(n_eval_envs, max(1, n_episodes)),
        biochip_cfg=biochip_cfg,
        degradation_cfg=degradation_cfg,
        reward_cfg=reward_cfg,
        unified_obs_size=unified_obs_size,
        seed=seed,
    )
    obs = vec.reset()
    scores: List[float] = []
    cycles: List[int] = []
    successes: List[float] = []

    while len(scores) < n_episodes:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        actions, _, _, _ = policy.get_action_and_value(obs_t, deterministic=deterministic)
        obs, _, terminateds, truncateds, infos = vec.step(actions.cpu().numpy())
        for i in range(vec.n_envs):
            if terminateds[i] or truncateds[i]:
                scores.append(float(infos[i]["episode_return"]))
                cycles.append(int(infos[i]["cycle"]))
                successes.append(1.0 if infos[i]["is_success"] else 0.0)
                if len(scores) >= n_episodes:
                    break

    return float(np.mean(scores)), float(np.mean(cycles)), float(np.mean(successes))


def train_ppo(
    biochip_cfg: BiochipConfig,
    degradation_cfg: DegradationConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PPOConfig,
    n_epochs: int = 25,
    pretrained_policy: MEDACnnPolicy | None = None,
    verbose: bool = True,
) -> Tuple[MEDACnnPolicy, TrainingHistory]:
    """Train a CNN policy via PPO2 (Algorithm 2, Sec. IV-B)."""
    torch.manual_seed(ppo_cfg.seed)
    np.random.seed(ppo_cfg.seed)
    device = resolve_device(ppo_cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    vec_env = VecMEDAEnv(
        n_envs=ppo_cfg.n_envs,
        biochip_cfg=biochip_cfg,
        degradation_cfg=degradation_cfg,
        reward_cfg=reward_cfg,
        unified_obs_size=ppo_cfg.unified_obs_size,
        seed=ppo_cfg.seed,
    )
    obs_shape = vec_env.observation_space.shape

    if pretrained_policy is not None:
        if pretrained_policy.obs_shape != obs_shape:
            raise ValueError(
                f"Pretrained policy obs_shape {pretrained_policy.obs_shape} does not match {obs_shape}. "
                "Use unified_obs_size=(30, 30) for transfer learning."
            )
        policy = pretrained_policy.clone_for_transfer(device=device)
    else:
        policy = MEDACnnPolicy(
            obs_shape=obs_shape,
            num_actions=8,
            shared_backbone=ppo_cfg.shared_backbone,
        ).to(device)

    current_lr = ppo_cfg.lr_init
    optimizer = torch.optim.Adam(policy.parameters(), lr=current_lr, eps=1e-5)

    history = TrainingHistory()
    obs = vec_env.reset()

    init_score, init_cycles, init_succ = evaluate_policy(
        policy,
        biochip_cfg=biochip_cfg,
        degradation_cfg=degradation_cfg,
        reward_cfg=reward_cfg,
        unified_obs_size=ppo_cfg.unified_obs_size,
        n_episodes=ppo_cfg.eval_episodes_per_epoch,
        deterministic=ppo_cfg.eval_deterministic,
        seed=ppo_cfg.seed + 99991,
        device=device,
    )
    history.epochs.append(
        EpochMetrics(
            epoch=0,
            mean_score=init_score,
            mean_cycles=init_cycles,
            success_rate=init_succ,
            learning_rate=current_lr,
            policy_loss=0.0,
            value_loss=0.0,
            entropy=0.0,
        )
    )
    if verbose:
        print(
            f"[Epoch 0/{n_epochs}] score={init_score:.2f} cycles={init_cycles:.2f} "
            f"succ={init_succ:.3f} lr={current_lr:.2e}"
        )

    steps_per_update = ppo_cfg.rollout_steps * ppo_cfg.n_envs
    updates_per_epoch = max(1, ppo_cfg.steps_per_epoch // steps_per_update)

    T = ppo_cfg.rollout_steps
    N = ppo_cfg.n_envs
    b_obs = np.zeros((T, N, *obs_shape), dtype=np.float32)
    b_actions = np.zeros((T, N), dtype=np.int64)
    b_logprobs = np.zeros((T, N), dtype=np.float32)
    b_rewards = np.zeros((T, N), dtype=np.float32)
    b_terminated = np.zeros((T, N), dtype=np.float32)
    b_truncated = np.zeros((T, N), dtype=np.float32)
    b_values = np.zeros((T, N), dtype=np.float32)
    b_trunc_bootstrap = np.zeros((T, N), dtype=np.float32)

    for epoch in range(1, n_epochs + 1):
        policy.train()
        epoch_pg_losses: List[float] = []
        epoch_vf_losses: List[float] = []
        epoch_entropies: List[float] = []

        for _ in range(updates_per_epoch):
            b_trunc_bootstrap.fill(0.0)
            for step in range(T):
                b_obs[step] = obs
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    act_t, logp_t, _, val_t = policy.get_action_and_value(obs_t)
                actions_np = act_t.cpu().numpy()
                b_actions[step] = actions_np
                b_logprobs[step] = logp_t.cpu().numpy()
                b_values[step] = val_t.cpu().numpy()

                next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions_np)
                b_rewards[step] = rewards
                b_terminated[step] = terminateds.astype(np.float32)
                b_truncated[step] = truncateds.astype(np.float32)

                if np.any(truncateds):
                    trunc_indices = [i for i, tr in enumerate(truncateds) if tr]
                    trunc_obs = np.stack([infos[i]["terminal_observation"] for i in trunc_indices], axis=0)
                    with torch.no_grad():
                        _, trunc_vals = policy.forward(torch.as_tensor(trunc_obs, dtype=torch.float32, device=device))
                    for k_idx, env_idx in enumerate(trunc_indices):
                        b_trunc_bootstrap[step, env_idx] = float(trunc_vals[k_idx].item())

                obs = next_obs

            with torch.no_grad():
                _, next_val_t = policy.forward(torch.as_tensor(obs, dtype=torch.float32, device=device))
                next_val = next_val_t.cpu().numpy()

            advantages = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                next_values_t = next_val if t == T - 1 else b_values[t + 1]
                effective_next_val = np.where(b_truncated[t] > 0.5, b_trunc_bootstrap[t], next_values_t)
                next_nonterminal = 1.0 - b_terminated[t]
                delta = b_rewards[t] + ppo_cfg.gamma * effective_next_val * next_nonterminal - b_values[t]
                gae_continue = 1.0 - np.maximum(b_terminated[t], b_truncated[t])
                last_gae = delta + ppo_cfg.gamma * ppo_cfg.gae_lambda * gae_continue * last_gae
                advantages[t] = last_gae

            returns = advantages + b_values

            flat_obs = torch.as_tensor(b_obs.reshape(-1, *obs_shape), dtype=torch.float32, device=device)
            flat_actions = torch.as_tensor(b_actions.reshape(-1), dtype=torch.int64, device=device)
            flat_logprobs = torch.as_tensor(b_logprobs.reshape(-1), dtype=torch.float32, device=device)
            flat_advantages = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32, device=device)
            flat_returns = torch.as_tensor(returns.reshape(-1), dtype=torch.float32, device=device)
            flat_old_values = torch.as_tensor(b_values.reshape(-1), dtype=torch.float32, device=device)

            batch_size = flat_obs.shape[0]
            indices = np.arange(batch_size)
            for _ in range(ppo_cfg.ppo_epochs):
                np.random.shuffle(indices)
                for start in range(0, batch_size, ppo_cfg.minibatch_size):
                    mb_idx = indices[start : start + ppo_cfg.minibatch_size]
                    _, new_logp, entropy, new_val = policy.get_action_and_value(
                        flat_obs[mb_idx], flat_actions[mb_idx]
                    )
                    log_ratio = new_logp - flat_logprobs[mb_idx]
                    ratio = torch.exp(log_ratio)

                    mb_adv = flat_advantages[mb_idx]
                    if mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - ppo_cfg.clip_range, 1.0 + ppo_cfg.clip_range)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    if ppo_cfg.clip_range_vf > 0.0:
                        v_clipped = flat_old_values[mb_idx] + torch.clamp(
                            new_val - flat_old_values[mb_idx],
                            -ppo_cfg.clip_range_vf,
                            ppo_cfg.clip_range_vf,
                        )
                        vf_loss = 0.5 * torch.max(
                            (new_val - flat_returns[mb_idx]) ** 2,
                            (v_clipped - flat_returns[mb_idx]) ** 2,
                        ).mean()
                    else:
                        vf_loss = 0.5 * ((new_val - flat_returns[mb_idx]) ** 2).mean()

                    ent_loss = entropy.mean()
                    loss = pg_loss + ppo_cfg.vf_coef * vf_loss - ppo_cfg.ent_coef * ent_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg.max_grad_norm)
                    optimizer.step()

                    epoch_pg_losses.append(float(pg_loss.item()))
                    epoch_vf_losses.append(float(vf_loss.item()))
                    epoch_entropies.append(float(ent_loss.item()))

        mean_score, mean_cycles, succ_rate = evaluate_policy(
            policy,
            biochip_cfg=biochip_cfg,
            degradation_cfg=degradation_cfg,
            reward_cfg=reward_cfg,
            unified_obs_size=ppo_cfg.unified_obs_size,
            n_episodes=ppo_cfg.eval_episodes_per_epoch,
            deterministic=ppo_cfg.eval_deterministic,
            seed=ppo_cfg.seed + 99991,
            device=device,
        )

        history.epochs.append(
            EpochMetrics(
                epoch=epoch,
                mean_score=mean_score,
                mean_cycles=mean_cycles,
                success_rate=succ_rate,
                learning_rate=current_lr,
                policy_loss=float(np.mean(epoch_pg_losses)),
                value_loss=float(np.mean(epoch_vf_losses)),
                entropy=float(np.mean(epoch_entropies)),
            )
        )
        if verbose:
            print(
                f"[Epoch {epoch}/{n_epochs}] score={mean_score:.2f} cycles={mean_cycles:.2f} "
                f"succ={succ_rate:.3f} lr={current_lr:.2e}"
            )

        current_lr = update_learning_rate(current_lr, succ_rate, ppo_cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

    return policy, history


def save_checkpoint(
    policy: AnyPolicy,
    path: str | Path,
    metadata: Optional[Dict] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(policy, MEDARecurrentPolicy):
        payload = {
            "arch": "recurrent",
            "obs_shape": policy.obs_shape,
            "num_actions": policy.num_actions,
            "critic_obs_shape": policy.critic_obs_shape,
            "gru_hidden_size": policy.gru_hidden_size,
            "use_aux_fault_head": policy.use_aux_fault_head,
            "active_sensing": policy.active_sensing,
            "num_sense_modes": policy.num_sense_modes,
            "use_belief_filter": policy.use_belief_filter,
            "state_dict": policy.state_dict(),
            "metadata": metadata or {},
        }
    else:
        payload = {
            "arch": "cnn",
            "obs_shape": policy.obs_shape,
            "num_actions": policy.num_actions,
            "shared_backbone": policy.shared_backbone,
            "state_dict": policy.state_dict(),
            "metadata": metadata or {},
        }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, device: str = "cpu") -> Tuple[AnyPolicy, Dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    arch = payload.get("arch", "cnn")
    if arch == "recurrent":
        policy: AnyPolicy = MEDARecurrentPolicy(
            obs_shape=tuple(payload["obs_shape"]),
            num_actions=int(payload["num_actions"]),
            critic_obs_shape=tuple(payload.get("critic_obs_shape", payload["obs_shape"])),
            gru_hidden_size=int(payload.get("gru_hidden_size", 256)),
            use_aux_fault_head=bool(payload.get("use_aux_fault_head", False)),
            active_sensing=bool(payload.get("active_sensing", False)),
            num_sense_modes=int(payload.get("num_sense_modes", 3)),
            use_belief_filter=bool(payload.get("use_belief_filter", False)),
        ).to(device)
    else:
        policy = MEDACnnPolicy(
            obs_shape=tuple(payload["obs_shape"]),
            num_actions=int(payload["num_actions"]),
            shared_backbone=bool(payload.get("shared_backbone", False)),
        ).to(device)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, dict(payload.get("metadata", {}))


@torch.no_grad()
def evaluate_sensing_aware_policy(
    policy: AnyPolicy,
    biochip_cfg: BiochipConfig,
    degradation_cfg: DegradationConfig,
    reward_cfg: RewardConfig,
    unified_obs_size: Tuple[int, int] | None,
    sensing_fault_cfg: SensingFaultConfig | None = None,
    use_belief_filter: bool = False,
    active_sensing: bool = False,
    n_episodes: int = 200,
    deterministic: bool = False,
    seed: int = 12345,
    device: torch.device | str = "cpu",
    n_eval_envs: int = 8,
) -> Dict[str, float]:
    """Evaluate any stateless or recurrent policy under a sensing-fault configuration."""
    policy.eval()
    is_recurrent = isinstance(policy, MEDARecurrentPolicy)
    n_envs = min(n_eval_envs, max(1, n_episodes))
    vec = VecMEDAEnv(
        n_envs=n_envs,
        biochip_cfg=biochip_cfg,
        degradation_cfg=degradation_cfg,
        reward_cfg=reward_cfg,
        unified_obs_size=unified_obs_size,
        seed=seed,
        sensing_fault_cfg=sensing_fault_cfg,
        use_belief_filter=use_belief_filter,
        active_sensing=active_sensing,
        return_privileged_obs=False,
    )
    obs = vec.reset()
    hidden = policy.init_hidden(n_envs, device=device) if is_recurrent else None

    scores: List[float] = []
    cycles: List[int] = []
    successes: List[float] = []
    false_terms: List[float] = []
    sense_fracs: List[float] = []
    final_healths: List[float] = []
    loc_errs: List[float] = []

    while len(scores) < n_episodes:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        if is_recurrent:
            assert hidden is not None
            dir_a, sense_a, _, _, _, hidden = policy.step_actor_critic(
                obs_t, hidden, deterministic=deterministic
            )
            if active_sensing and sense_a is not None:
                actions_np = np.stack([dir_a.cpu().numpy(), sense_a.cpu().numpy()], axis=-1)
            else:
                actions_np = dir_a.cpu().numpy()
        else:
            actions_t, _, _, _ = policy.get_action_and_value(obs_t, deterministic=deterministic)
            actions_np = actions_t.cpu().numpy()

        obs, _, terminateds, truncateds, infos = vec.step(actions_np)
        for i in range(n_envs):
            if terminateds[i] or truncateds[i]:
                if is_recurrent and hidden is not None:
                    hidden[:, i, :] = 0.0
                scores.append(float(infos[i]["episode_return"]))
                cycles.append(int(infos[i]["cycle"]))
                successes.append(1.0 if infos[i]["is_success"] else 0.0)
                false_terms.append(1.0 if infos[i]["false_termination"] else 0.0)
                sense_fracs.append(float(infos[i]["mean_sense_fraction"]))
                final_healths.append(float(infos[i]["mean_true_health"]))
                loc_errs.append(float(infos[i]["mean_localization_l1_err"]))
                if len(scores) >= n_episodes:
                    break

    return {
        "mean_score": float(np.mean(scores)),
        "mean_cycles": float(np.mean(cycles)),
        "success_rate": float(np.mean(successes)),
        "false_term_rate": float(np.mean(false_terms)),
        "mean_sense_frac": float(np.mean(sense_fracs)),
        "mean_final_health": float(np.mean(final_healths)),
        "mean_loc_err": float(np.mean(loc_errs)),
    }


def train_sensing_aware_ppo(
    biochip_cfg: BiochipConfig,
    degradation_cfg: DegradationConfig,
    reward_cfg: RewardConfig,
    ppo_cfg: PPOConfig,
    n_epochs: int = 15,
    sensing_fault_cfg: SensingFaultConfig | None = None,
    fault_sampler: Callable[[np.random.Generator], SensingFaultConfig] | None = None,
    eval_sensing_cfg: SensingFaultConfig | None = None,
    init_from_cnn: MEDACnnPolicy | None = None,
    pretrained_policy: AnyPolicy | None = None,
    verbose: bool = True,
) -> Tuple[AnyPolicy, TrainingHistory]:
    """Unified PPO trainer for B1 (DR-CNN), M1 (Belief+CNN), M2 (GRU+Asym), M3 (Hybrid), M4 (Active)."""
    torch.manual_seed(ppo_cfg.seed)
    np.random.seed(ppo_cfg.seed)
    device = resolve_device(ppo_cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    is_recurrent = ppo_cfg.arch in ("gru", "hybrid", "active_hybrid")
    use_belief = bool(ppo_cfg.use_belief_filter or ppo_cfg.arch in ("hybrid", "active_hybrid"))
    use_asym = bool(ppo_cfg.use_asymmetric_critic and is_recurrent)
    use_aux = bool(ppo_cfg.use_aux_fault_head and is_recurrent)
    active_sensing = bool(ppo_cfg.active_sensing or ppo_cfg.arch == "active_hybrid")
    need_priv = bool(use_asym or use_aux)

    eff_obs_hw = (
        ppo_cfg.unified_obs_size
        if ppo_cfg.unified_obs_size is not None
        else (biochip_cfg.height, biochip_cfg.width)
    )
    aux_target_size = ((eff_obs_hw[0] + 2) // 3, (eff_obs_hw[1] + 2) // 3)

    vec_env = VecMEDAEnv(
        n_envs=ppo_cfg.n_envs,
        biochip_cfg=biochip_cfg,
        degradation_cfg=degradation_cfg,
        reward_cfg=reward_cfg,
        unified_obs_size=ppo_cfg.unified_obs_size,
        seed=ppo_cfg.seed,
        sensing_fault_cfg=sensing_fault_cfg,
        fault_sampler=fault_sampler,
        use_belief_filter=use_belief,
        active_sensing=active_sensing,
        return_privileged_obs=need_priv,
        aux_target_size=aux_target_size,
    )
    obs_shape = vec_env.observation_space.shape
    priv_shape = vec_env.privileged_obs_shape

    if is_recurrent:
        policy: AnyPolicy = MEDARecurrentPolicy(
            obs_shape=obs_shape,
            num_actions=8,
            critic_obs_shape=priv_shape if use_asym else obs_shape,
            gru_hidden_size=ppo_cfg.gru_hidden_size,
            use_aux_fault_head=use_aux,
            active_sensing=active_sensing,
            use_belief_filter=use_belief,
        ).to(device)
        if pretrained_policy is not None and isinstance(pretrained_policy, MEDARecurrentPolicy):
            if pretrained_policy.obs_shape == policy.obs_shape and pretrained_policy.gru_hidden_size == policy.gru_hidden_size:
                dst_sd = policy.state_dict()
                matched = {
                    k: v.clone()
                    for k, v in pretrained_policy.state_dict().items()
                    if k in dst_sd and dst_sd[k].shape == v.shape
                }
                policy.load_state_dict(matched, strict=False)
        elif pretrained_policy is not None and isinstance(pretrained_policy, MEDACnnPolicy):
            policy.init_from_pretrained_cnn(
                pretrained_policy,
                channel_map=(0, 2, 3),
                critic_channel_map=(0, 1, 2) if use_asym else (0, 2, 3),
            )
        elif init_from_cnn is not None:
            policy.init_from_pretrained_cnn(
                init_from_cnn,
                channel_map=(0, 2, 3),
                critic_channel_map=(0, 1, 2) if use_asym else (0, 2, 3),
            )
    else:
        policy = MEDACnnPolicy(
            obs_shape=obs_shape,
            num_actions=8,
            shared_backbone=ppo_cfg.shared_backbone,
        ).to(device)
        if pretrained_policy is not None and isinstance(pretrained_policy, MEDACnnPolicy):
            if pretrained_policy.obs_shape == policy.obs_shape:
                policy.load_state_dict(pretrained_policy.state_dict())
            else:
                policy.init_from_pretrained_cnn(pretrained_policy, channel_map=(0, 2, 3))
        elif init_from_cnn is not None:
            if init_from_cnn.obs_shape == policy.obs_shape:
                policy.load_state_dict(init_from_cnn.state_dict())
            else:
                policy.init_from_pretrained_cnn(init_from_cnn, channel_map=(0, 2, 3))

    current_lr = ppo_cfg.lr_init
    optimizer = torch.optim.Adam(policy.parameters(), lr=current_lr, eps=1e-5)
    history = TrainingHistory()
    obs = vec_env.reset()

    eval_cfg = eval_sensing_cfg or sensing_fault_cfg
    m0 = evaluate_sensing_aware_policy(
        policy,
        biochip_cfg=biochip_cfg,
        degradation_cfg=degradation_cfg,
        reward_cfg=reward_cfg,
        unified_obs_size=ppo_cfg.unified_obs_size,
        sensing_fault_cfg=eval_cfg,
        use_belief_filter=use_belief,
        active_sensing=active_sensing,
        n_episodes=ppo_cfg.eval_episodes_per_epoch,
        deterministic=ppo_cfg.eval_deterministic,
        seed=ppo_cfg.seed + 99991,
        device=device,
    )
    history.epochs.append(
        EpochMetrics(
            epoch=0,
            mean_score=m0["mean_score"],
            mean_cycles=m0["mean_cycles"],
            success_rate=m0["success_rate"],
            learning_rate=current_lr,
            policy_loss=0.0,
            value_loss=0.0,
            entropy=0.0,
            false_term_rate=m0["false_term_rate"],
            mean_sense_frac=m0["mean_sense_frac"],
            mean_final_health=m0["mean_final_health"],
            aux_loss=0.0,
        )
    )
    if verbose:
        print(
            f"[{ppo_cfg.arch} Epoch 0/{n_epochs}] score={m0['mean_score']:.2f} "
            f"cycles={m0['mean_cycles']:.2f} succ={m0['success_rate']:.3f} "
            f"false_term={m0['false_term_rate']:.3f} sense={m0['mean_sense_frac']:.2f}",
            flush=True,
        )

    T = ppo_cfg.rollout_steps
    N = ppo_cfg.n_envs
    steps_per_update = T * N
    updates_per_epoch = max(1, ppo_cfg.steps_per_epoch // steps_per_update)

    b_obs = np.zeros((T, N, *obs_shape), dtype=np.float32)
    b_priv = np.zeros((T, N, *priv_shape), dtype=np.float32) if need_priv else None
    b_aux = (
        np.zeros((T, N, *policy.aux_spatial_size, 2), dtype=np.float32)
        if (use_aux and isinstance(policy, MEDARecurrentPolicy))
        else None
    )
    b_actions = np.zeros((T, N), dtype=np.int64)
    b_sense_actions = np.zeros((T, N), dtype=np.int64) if active_sensing else None
    b_logprobs = np.zeros((T, N), dtype=np.float32)
    b_rewards = np.zeros((T, N), dtype=np.float32)
    b_terminated = np.zeros((T, N), dtype=np.float32)
    b_truncated = np.zeros((T, N), dtype=np.float32)
    b_prev_done = np.zeros((T, N), dtype=np.float32)
    b_values = np.zeros((T, N), dtype=np.float32)
    b_trunc_bootstrap = np.zeros((T, N), dtype=np.float32)
    b_hidden = np.zeros((T, N, ppo_cfg.gru_hidden_size), dtype=np.float32) if is_recurrent else None

    hidden = policy.init_hidden(N, device=device) if isinstance(policy, MEDARecurrentPolicy) else None
    prev_done_vec = np.ones(N, dtype=np.float32)
    best_metric: Tuple[float, float] = (-1.0, float("-inf"))
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None

    for epoch in range(1, n_epochs + 1):
        t_epoch = time.perf_counter()
        policy.train()
        epoch_pg_losses: List[float] = []
        epoch_vf_losses: List[float] = []
        epoch_entropies: List[float] = []
        epoch_aux_losses: List[float] = []

        for upd_idx in range(updates_per_epoch):
            b_trunc_bootstrap.fill(0.0)
            for step in range(T):
                b_obs[step] = obs
                b_prev_done[step] = prev_done_vec
                if need_priv and b_priv is not None and vec_env.last_privileged_obs is not None:
                    b_priv[step] = vec_env.last_privileged_obs
                if use_aux and b_aux is not None and vec_env.last_aux_targets is not None:
                    b_aux[step] = vec_env.last_aux_targets

                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    if isinstance(policy, MEDARecurrentPolicy):
                        assert hidden is not None and b_hidden is not None
                        # Zero hidden state for any env that reset before this step
                        for i in range(N):
                            if prev_done_vec[i] > 0.5:
                                hidden[:, i, :] = 0.0
                        b_hidden[step] = hidden.squeeze(0).cpu().numpy()
                        c_obs_t = (
                            torch.as_tensor(b_priv[step], dtype=torch.float32, device=device)
                            if (use_asym and b_priv is not None)
                            else obs_t
                        )
                        dir_t, sense_t, logp_t, _, val_t, hidden = policy.step_actor_critic(
                            obs_t, hidden, critic_obs=c_obs_t, deterministic=False
                        )
                        dir_np = dir_t.cpu().numpy()
                        b_actions[step] = dir_np
                        if active_sensing and sense_t is not None and b_sense_actions is not None:
                            sense_np = sense_t.cpu().numpy()
                            b_sense_actions[step] = sense_np
                            step_actions = np.stack([dir_np, sense_np], axis=-1)
                        else:
                            step_actions = dir_np
                    else:
                        act_t, logp_t, _, val_t = policy.get_action_and_value(obs_t)
                        step_actions = act_t.cpu().numpy()
                        b_actions[step] = step_actions

                b_logprobs[step] = logp_t.cpu().numpy()
                b_values[step] = val_t.cpu().numpy()

                next_obs, rewards, terminateds, truncateds, infos = vec_env.step(step_actions)
                b_rewards[step] = rewards
                b_terminated[step] = terminateds.astype(np.float32)
                b_truncated[step] = truncateds.astype(np.float32)
                prev_done_vec = np.logical_or(terminateds, truncateds).astype(np.float32)

                if np.any(truncateds):
                    trunc_indices = [i for i, tr in enumerate(truncateds) if tr]
                    with torch.no_grad():
                        if isinstance(policy, MEDARecurrentPolicy):
                            if use_asym:
                                trunc_c = np.stack(
                                    [infos[i]["terminal_privileged_obs"] for i in trunc_indices], axis=0
                                )
                            else:
                                trunc_c = np.stack(
                                    [infos[i]["terminal_observation"] for i in trunc_indices], axis=0
                                )
                            trunc_vals = policy.forward_value(
                                torch.as_tensor(trunc_c, dtype=torch.float32, device=device)
                            )
                        else:
                            trunc_o = np.stack(
                                [infos[i]["terminal_observation"] for i in trunc_indices], axis=0
                            )
                            _, trunc_vals = policy.forward(
                                torch.as_tensor(trunc_o, dtype=torch.float32, device=device)
                            )
                    for k_idx, env_idx in enumerate(trunc_indices):
                        b_trunc_bootstrap[step, env_idx] = float(trunc_vals[k_idx].item())

                obs = next_obs

            with torch.no_grad():
                if isinstance(policy, MEDARecurrentPolicy):
                    c_next = (
                        vec_env.last_privileged_obs
                        if (use_asym and vec_env.last_privileged_obs is not None)
                        else obs
                    )
                    next_val = policy.forward_value(
                        torch.as_tensor(c_next, dtype=torch.float32, device=device)
                    ).cpu().numpy()
                else:
                    _, next_val_t = policy.forward(torch.as_tensor(obs, dtype=torch.float32, device=device))
                    next_val = next_val_t.cpu().numpy()

            # GAE advantage computation with exact truncation bootstrapping
            advantages = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                next_values_t = next_val if t == T - 1 else b_values[t + 1]
                effective_next_val = np.where(b_truncated[t] > 0.5, b_trunc_bootstrap[t], next_values_t)
                next_nonterminal = 1.0 - b_terminated[t]
                delta = b_rewards[t] + ppo_cfg.gamma * effective_next_val * next_nonterminal - b_values[t]
                gae_continue = 1.0 - np.maximum(b_terminated[t], b_truncated[t])
                last_gae = delta + ppo_cfg.gamma * ppo_cfg.gae_lambda * gae_continue * last_gae
                advantages[t] = last_gae
            returns = advantages + b_values

            if isinstance(policy, MEDARecurrentPolicy):
                assert b_hidden is not None
                seq_len = min(T, max(1, int(ppo_cfg.seq_len)))
                n_time_chunks = T // seq_len
                chunk_specs = [
                    (tc * seq_len, (tc + 1) * seq_len, env_i)
                    for tc in range(n_time_chunks)
                    for env_i in range(N)
                ]
                rem_start = n_time_chunks * seq_len
                rem_chunks = [(rem_start, T, env_i) for env_i in range(N)] if rem_start < T else []
                chunks_per_mb = max(1, ppo_cfg.minibatch_size // seq_len)

                def _run_seq_minibatch(batch_specs: Sequence[Tuple[int, int, int]]) -> None:
                    mb_obs = np.stack([b_obs[s:e, ei] for s, e, ei in batch_specs], axis=1)
                    mb_h0 = np.stack([b_hidden[s, ei] for s, _, ei in batch_specs], axis=0)
                    mb_pdone = np.stack([b_prev_done[s:e, ei] for s, e, ei in batch_specs], axis=1)
                    mb_act = np.stack([b_actions[s:e, ei] for s, e, ei in batch_specs], axis=1)
                    mb_old_lp = np.stack([b_logprobs[s:e, ei] for s, e, ei in batch_specs], axis=1)
                    mb_adv = np.stack([advantages[s:e, ei] for s, e, ei in batch_specs], axis=1)
                    mb_ret = np.stack([returns[s:e, ei] for s, e, ei in batch_specs], axis=1)
                    mb_old_v = np.stack([b_values[s:e, ei] for s, e, ei in batch_specs], axis=1)

                    mb_sense_t: Optional[torch.Tensor] = None
                    if active_sensing and b_sense_actions is not None:
                        mb_sense = np.stack([b_sense_actions[s:e, ei] for s, e, ei in batch_specs], axis=1)
                        mb_sense_t = torch.as_tensor(mb_sense, dtype=torch.int64, device=device)

                    mb_c_t: Optional[torch.Tensor] = None
                    if use_asym and b_priv is not None:
                        mb_priv = np.stack([b_priv[s:e, ei] for s, e, ei in batch_specs], axis=1)
                        mb_c_t = torch.as_tensor(mb_priv, dtype=torch.float32, device=device)

                    new_lp, ent, new_val, aux_logits = policy.evaluate_sequences(
                        obs_seq=torch.as_tensor(mb_obs, dtype=torch.float32, device=device),
                        h0=torch.as_tensor(mb_h0, dtype=torch.float32, device=device).unsqueeze(0),
                        prev_dones_seq=torch.as_tensor(mb_pdone, dtype=torch.float32, device=device),
                        dir_actions_seq=torch.as_tensor(mb_act, dtype=torch.int64, device=device),
                        sense_actions_seq=mb_sense_t,
                        critic_obs_seq=mb_c_t,
                    )

                    old_lp_t = torch.as_tensor(mb_old_lp, dtype=torch.float32, device=device)
                    adv_t = torch.as_tensor(mb_adv, dtype=torch.float32, device=device)
                    ret_t = torch.as_tensor(mb_ret, dtype=torch.float32, device=device)
                    old_v_t = torch.as_tensor(mb_old_v, dtype=torch.float32, device=device)

                    if adv_t.numel() > 1:
                        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

                    ratio = torch.exp(new_lp - old_lp_t)
                    pg1 = -adv_t * ratio
                    pg2 = -adv_t * torch.clamp(ratio, 1.0 - ppo_cfg.clip_range, 1.0 + ppo_cfg.clip_range)
                    pg_loss = torch.max(pg1, pg2).mean()

                    if ppo_cfg.clip_range_vf > 0.0:
                        v_clipped = old_v_t + torch.clamp(
                            new_val - old_v_t, -ppo_cfg.clip_range_vf, ppo_cfg.clip_range_vf
                        )
                        vf_loss = 0.5 * torch.max((new_val - ret_t) ** 2, (v_clipped - ret_t) ** 2).mean()
                    else:
                        vf_loss = 0.5 * ((new_val - ret_t) ** 2).mean()

                    ent_loss = ent.mean()
                    aux_loss_val = 0.0
                    loss = pg_loss + ppo_cfg.vf_coef * vf_loss - ppo_cfg.ent_coef * ent_loss

                    if use_aux and aux_logits is not None and b_aux is not None:
                        mb_aux = np.stack([b_aux[s:e, ei] for s, e, ei in batch_specs], axis=1)
                        aux_t = torch.as_tensor(mb_aux, dtype=torch.float32, device=device)
                        aux_loss = F.binary_cross_entropy_with_logits(aux_logits, aux_t)
                        loss = loss + ppo_cfg.aux_fault_coef * aux_loss
                        aux_loss_val = float(aux_loss.item())

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg.max_grad_norm)
                    optimizer.step()

                    epoch_pg_losses.append(float(pg_loss.item()))
                    epoch_vf_losses.append(float(vf_loss.item()))
                    epoch_entropies.append(float(ent_loss.item()))
                    epoch_aux_losses.append(aux_loss_val)

                for _ in range(ppo_cfg.ppo_epochs):
                    perm = np.random.permutation(len(chunk_specs))
                    for start in range(0, len(chunk_specs), chunks_per_mb):
                        mb_ids = perm[start : start + chunks_per_mb]
                        _run_seq_minibatch([chunk_specs[j] for j in mb_ids])
                    if rem_chunks:
                        _run_seq_minibatch(rem_chunks)
            else:
                flat_obs = torch.as_tensor(b_obs.reshape(-1, *obs_shape), dtype=torch.float32, device=device)
                flat_actions = torch.as_tensor(b_actions.reshape(-1), dtype=torch.int64, device=device)
                flat_logprobs = torch.as_tensor(b_logprobs.reshape(-1), dtype=torch.float32, device=device)
                flat_advantages = torch.as_tensor(advantages.reshape(-1), dtype=torch.float32, device=device)
                flat_returns = torch.as_tensor(returns.reshape(-1), dtype=torch.float32, device=device)
                flat_old_values = torch.as_tensor(b_values.reshape(-1), dtype=torch.float32, device=device)

                batch_size = flat_obs.shape[0]
                indices = np.arange(batch_size)
                for _ in range(ppo_cfg.ppo_epochs):
                    np.random.shuffle(indices)
                    for start in range(0, batch_size, ppo_cfg.minibatch_size):
                        mb_idx = indices[start : start + ppo_cfg.minibatch_size]
                        _, new_logp, entropy, new_val = policy.get_action_and_value(
                            flat_obs[mb_idx], flat_actions[mb_idx]
                        )
                        ratio = torch.exp(new_logp - flat_logprobs[mb_idx])
                        mb_adv = flat_advantages[mb_idx]
                        if mb_adv.numel() > 1:
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        pg_loss = torch.max(
                            -mb_adv * ratio,
                            -mb_adv * torch.clamp(ratio, 1.0 - ppo_cfg.clip_range, 1.0 + ppo_cfg.clip_range),
                        ).mean()
                        if ppo_cfg.clip_range_vf > 0.0:
                            v_clipped = flat_old_values[mb_idx] + torch.clamp(
                                new_val - flat_old_values[mb_idx],
                                -ppo_cfg.clip_range_vf,
                                ppo_cfg.clip_range_vf,
                            )
                            vf_loss = 0.5 * torch.max(
                                (new_val - flat_returns[mb_idx]) ** 2,
                                (v_clipped - flat_returns[mb_idx]) ** 2,
                            ).mean()
                        else:
                            vf_loss = 0.5 * ((new_val - flat_returns[mb_idx]) ** 2).mean()
                        ent_loss = entropy.mean()
                        loss = pg_loss + ppo_cfg.vf_coef * vf_loss - ppo_cfg.ent_coef * ent_loss

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg.max_grad_norm)
                        optimizer.step()

                        epoch_pg_losses.append(float(pg_loss.item()))
                        epoch_vf_losses.append(float(vf_loss.item()))
                        epoch_entropies.append(float(ent_loss.item()))
                        epoch_aux_losses.append(0.0)

            if verbose and ((upd_idx + 1) % max(1, updates_per_epoch // 4) == 0 or upd_idx + 1 == updates_per_epoch):
                print(
                    f"  [{ppo_cfg.arch} Epoch {epoch}/{n_epochs}] update {upd_idx + 1}/{updates_per_epoch} "
                    f"({(upd_idx + 1) * steps_per_update}/{ppo_cfg.steps_per_epoch} steps, "
                    f"{time.perf_counter() - t_epoch:.1f}s)",
                    flush=True,
                )

        t_train_done = time.perf_counter()
        if verbose:
            print(
                f"[{ppo_cfg.arch} Epoch {epoch}/{n_epochs}] rollout+ppo done in "
                f"{t_train_done - t_epoch:.1f}s; evaluating {ppo_cfg.eval_episodes_per_epoch} eps...",
                flush=True,
            )
        ev = evaluate_sensing_aware_policy(
            policy,
            biochip_cfg=biochip_cfg,
            degradation_cfg=degradation_cfg,
            reward_cfg=reward_cfg,
            unified_obs_size=ppo_cfg.unified_obs_size,
            sensing_fault_cfg=eval_cfg,
            use_belief_filter=use_belief,
            active_sensing=active_sensing,
            n_episodes=ppo_cfg.eval_episodes_per_epoch,
            deterministic=ppo_cfg.eval_deterministic,
            seed=ppo_cfg.seed + 99991,
            device=device,
        )
        history.epochs.append(
            EpochMetrics(
                epoch=epoch,
                mean_score=ev["mean_score"],
                mean_cycles=ev["mean_cycles"],
                success_rate=ev["success_rate"],
                learning_rate=current_lr,
                policy_loss=float(np.mean(epoch_pg_losses)),
                value_loss=float(np.mean(epoch_vf_losses)),
                entropy=float(np.mean(epoch_entropies)),
                false_term_rate=ev["false_term_rate"],
                mean_sense_frac=ev["mean_sense_frac"],
                mean_final_health=ev["mean_final_health"],
                aux_loss=float(np.mean(epoch_aux_losses)),
            )
        )
        if verbose:
            print(
                f"[{ppo_cfg.arch} Epoch {epoch}/{n_epochs}] score={ev['mean_score']:.2f} "
                f"cycles={ev['mean_cycles']:.2f} succ={ev['success_rate']:.3f} "
                f"false_term={ev['false_term_rate']:.3f} sense={ev['mean_sense_frac']:.2f} "
                f"lr={current_lr:.2e} ({time.perf_counter() - t_epoch:.1f}s)",
                flush=True,
            )

        metric_now = (float(ev["success_rate"]), float(ev["mean_score"]))
        if metric_now > best_metric:
            best_metric = metric_now
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

        if ppo_cfg.lr_schedule == "cosine":
            frac = float(epoch) / float(max(1, n_epochs))
            current_lr = ppo_cfg.lr_min + 0.5 * (ppo_cfg.lr_init - ppo_cfg.lr_min) * (
                1.0 + math.cos(math.pi * frac)
            )
        elif ppo_cfg.lr_schedule == "linear":
            frac = float(epoch) / float(max(1, n_epochs))
            current_lr = max(ppo_cfg.lr_min, ppo_cfg.lr_init * (1.0 - frac))
        else:
            current_lr = update_learning_rate(current_lr, ev["success_rate"], ppo_cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

    if best_state is not None:
        policy.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if verbose:
            print(
                f"[{ppo_cfg.arch}] Restored best validation checkpoint from Epoch {best_epoch}/{n_epochs} "
                f"(succ={best_metric[0]:.3f}, score={best_metric[1]:.2f})",
                flush=True,
            )

    return policy, history


def run_transfer_learning_pipeline(
    sizes: Sequence[int] = (30, 60, 90, 120, 150, 180),
    fault_rates: Sequence[float] = (0.0, 0.1, 0.2),
    healthy_epochs_base: int = 25,
    transfer_epochs: int = 10,
    degradation_cfg: DegradationConfig | None = None,
    reward_cfg: RewardConfig | None = None,
    ppo_cfg: PPOConfig | None = None,
    output_dir: str | Path = "checkpoints/transfer",
    verbose: bool = True,
) -> Dict[Tuple[int, float], Tuple[MEDACnnPolicy, TrainingHistory]]:
    """Execute the transfer learning dataflow from Fig. 3(b) and Sec. IV-C / V-B."""
    base_deg = degradation_cfg or DegradationConfig()
    rew_cfg = reward_cfg or RewardConfig()
    base_ppo = ppo_cfg or PPOConfig(unified_obs_size=(30, 30))
    if base_ppo.unified_obs_size is None:
        raise ValueError("Transfer learning requires unified_obs_size=(30, 30).")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results: Dict[Tuple[int, float], Tuple[MEDACnnPolicy, TrainingHistory]] = {}

    prev_healthy_policy: MEDACnnPolicy | None = None
    for size in sizes:
        b_cfg = BiochipConfig(width=size, height=size)
        d_cfg_healthy = DegradationConfig(
            tau_min=base_deg.tau_min,
            tau_max=base_deg.tau_max,
            c_min=base_deg.c_min,
            c_max=base_deg.c_max,
            health_bits=base_deg.health_bits,
            fault_rate=0.0,
            fault_cluster_size=base_deg.fault_cluster_size,
            transition_mode=base_deg.transition_mode,
        )
        n_ep = healthy_epochs_base if prev_healthy_policy is None else transfer_epochs
        if verbose:
            mode = "from scratch" if prev_healthy_policy is None else "transfer from previous size"
            print(f"\n=== Training {size}x{size}, fault=0% ({mode}) ===")
        policy_healthy, hist_healthy = train_ppo(
            b_cfg,
            d_cfg_healthy,
            rew_cfg,
            base_ppo,
            n_epochs=n_ep,
            pretrained_policy=prev_healthy_policy,
            verbose=verbose,
        )
        save_checkpoint(
            policy_healthy,
            out_path / f"meda_{size}x{size}_fault0.pt",
            metadata={"size": size, "fault_rate": 0.0},
        )
        results[(size, 0.0)] = (policy_healthy, hist_healthy)
        prev_healthy_policy = policy_healthy

        prev_fault_policy = policy_healthy
        for fr in fault_rates:
            if fr <= 0.0:
                continue
            d_cfg_fault = DegradationConfig(
                tau_min=base_deg.tau_min,
                tau_max=base_deg.tau_max,
                c_min=base_deg.c_min,
                c_max=base_deg.c_max,
                health_bits=base_deg.health_bits,
                fault_rate=fr,
                fault_cluster_size=base_deg.fault_cluster_size,
                exclude_endpoints_from_faults=base_deg.exclude_endpoints_from_faults,
                ensure_reachable=base_deg.ensure_reachable,
                transition_mode=base_deg.transition_mode,
            )
            if verbose:
                print(f"\n=== Training {size}x{size}, fault={int(fr*100)}% (transfer) ===")
            policy_fault, hist_fault = train_ppo(
                b_cfg,
                d_cfg_fault,
                rew_cfg,
                base_ppo,
                n_epochs=transfer_epochs,
                pretrained_policy=prev_fault_policy,
                verbose=verbose,
            )
            save_checkpoint(
                policy_fault,
                out_path / f"meda_{size}x{size}_fault{int(round(fr*100))}.pt",
                metadata={"size": size, "fault_rate": fr},
            )
            results[(size, fr)] = (policy_fault, hist_fault)
            prev_fault_policy = policy_fault

    return results
