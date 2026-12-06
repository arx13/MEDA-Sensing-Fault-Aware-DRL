"""PPO2 training loop, dynamic LR scheduler, and traditional/transfer learning pipelines (Sec. IV)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from drl_meda.config import BiochipConfig, DegradationConfig, PPOConfig, RewardConfig
from drl_meda.env import VecMEDAEnv
from drl_meda.model import MEDACnnPolicy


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
            seed=ppo_cfg.seed + 99991 + epoch * 1000,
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
    policy: MEDACnnPolicy,
    path: str | Path,
    metadata: Optional[Dict] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "obs_shape": policy.obs_shape,
        "num_actions": policy.num_actions,
        "shared_backbone": policy.shared_backbone,
        "state_dict": policy.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, device: str = "cpu") -> Tuple[MEDACnnPolicy, Dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    policy = MEDACnnPolicy(
        obs_shape=tuple(payload["obs_shape"]),
        num_actions=int(payload["num_actions"]),
        shared_backbone=bool(payload.get("shared_backbone", False)),
    ).to(device)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, dict(payload.get("metadata", {}))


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
