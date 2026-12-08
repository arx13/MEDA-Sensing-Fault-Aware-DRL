"""CNN actor-critic policy matching Table I of Elfar et al. (IEEE TCAD 2023)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _init_orthogonal(layer: nn.Module, gain: float) -> nn.Module:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0.0)
    return layer


def _build_cnn_trunk(in_channels: int) -> nn.Sequential:
    """Build Table I CNN layers L1-L3 (64, 128, 128 channels, stride=3, padding=1)."""
    return nn.Sequential(
        _init_orthogonal(nn.Conv2d(in_channels, 64, kernel_size=3, stride=3, padding=1), np.sqrt(2.0)),
        nn.ReLU(),
        _init_orthogonal(nn.Conv2d(64, 128, kernel_size=3, stride=3, padding=1), np.sqrt(2.0)),
        nn.ReLU(),
        _init_orthogonal(nn.Conv2d(128, 128, kernel_size=3, stride=3, padding=1), np.sqrt(2.0)),
        nn.ReLU(),
    )


class MEDACnnPolicy(nn.Module):
    """Actor-Critic CNN policy (Table I, Sec. IV-A).

    Architecture (both policy and critic follow Table I):
    - L1: Conv2d(3 -> 64, kernel=3, stride=3, padding=1) + ReLU
    - L2: Conv2d(64 -> 128, kernel=3, stride=3, padding=1) + ReLU
    - L3: Conv2d(128 -> 128, kernel=3, stride=3, padding=1) + ReLU
    - L4: Linear(flat_dim -> 256) + ReLU
    - L5 (actor logits): Linear(256 -> 8)
    - Value head (critic): Linear(256 -> 1)
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (30, 30, 3),
        num_actions: int = 8,
        shared_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.obs_shape = obs_shape
        self.num_actions = num_actions
        self.shared_backbone = shared_backbone
        h, w, c = obs_shape

        self.conv = _build_cnn_trunk(c)
        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w, dtype=torch.float32)
            flat_dim = int(self.conv(dummy).numel())

        self.fc = nn.Sequential(
            nn.Flatten(),
            _init_orthogonal(nn.Linear(flat_dim, 256), np.sqrt(2.0)),
            nn.ReLU(),
        )
        if not shared_backbone:
            self.v_conv = _build_cnn_trunk(c)
            self.v_fc = nn.Sequential(
                nn.Flatten(),
                _init_orthogonal(nn.Linear(flat_dim, 256), np.sqrt(2.0)),
                nn.ReLU(),
            )
        else:
            self.v_conv = None
            self.v_fc = None

        self.policy_head = _init_orthogonal(nn.Linear(256, num_actions), 0.01)
        self.value_head = _init_orthogonal(nn.Linear(256, 1), 1.0)

    def _to_nchw(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        return obs.permute(0, 3, 1, 2).contiguous()

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._to_nchw(obs)
        actor_features = self.fc(self.conv(x))
        logits = self.policy_head(actor_features)
        if self.shared_backbone or self.v_conv is None or self.v_fc is None:
            values = self.value_head(actor_features).squeeze(-1)
        else:
            critic_features = self.v_fc(self.v_conv(x))
            values = self.value_head(critic_features).squeeze(-1)
        return logits, values

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.forward(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, values

    @torch.no_grad()
    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
        device: torch.device | str = "cpu",
    ) -> int:
        """Predict single action for a (H, W, 3) NumPy observation."""
        self.eval()
        tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
        logits, _ = self.forward(tensor)
        if deterministic:
            return int(torch.argmax(logits, dim=-1).item())
        dist = Categorical(logits=logits)
        return int(dist.sample().item())

    def clone_for_transfer(self, device: torch.device | str = "cpu") -> "MEDACnnPolicy":
        """Create an independent copy initialized with this network's weights (Sec. IV-C)."""
        cloned = MEDACnnPolicy(
            obs_shape=self.obs_shape,
            num_actions=self.num_actions,
            shared_backbone=self.shared_backbone,
        ).to(device)
        cloned.load_state_dict({k: v.clone() for k, v in self.state_dict().items()})
        return cloned

    def init_from_pretrained_cnn(
        self,
        src_policy: "MEDACnnPolicy",
        channel_map: Tuple[int, int, int] = (0, 2, 3),
    ) -> None:
        """Transfer weights from a 3-channel Elfar CNN into a 3-ch or 6-ch MEDACnnPolicy."""
        with torch.no_grad():
            src_c = src_policy.obs_shape[2]
            dst_c = self.obs_shape[2]
            if src_c == dst_c:
                self.load_state_dict({k: v.clone() for k, v in src_policy.state_dict().items()})
                return

            def _copy_trunk(dst_seq: nn.Sequential, src_seq: nn.Sequential) -> None:
                # L1 Conv2d: map 3 source channels into channel_map positions, zero-init others
                dst_conv1: nn.Conv2d = dst_seq[0]  # type: ignore[assignment]
                src_conv1: nn.Conv2d = src_seq[0]  # type: ignore[assignment]
                dst_conv1.weight.zero_()
                for s_idx, d_idx in enumerate(channel_map):
                    dst_conv1.weight[:, d_idx, :, :].copy_(src_conv1.weight[:, s_idx, :, :])
                if dst_conv1.bias is not None and src_conv1.bias is not None:
                    dst_conv1.bias.copy_(src_conv1.bias)
                # L2 & L3 Conv2d: direct copy
                for layer_idx in (2, 4):
                    dst_seq[layer_idx].load_state_dict(src_seq[layer_idx].state_dict())

            _copy_trunk(self.conv, src_policy.conv)
            self.fc.load_state_dict(src_policy.fc.state_dict())
            self.policy_head.load_state_dict(src_policy.policy_head.state_dict())
            if self.v_conv is not None and src_policy.v_conv is not None:
                _copy_trunk(self.v_conv, src_policy.v_conv)
                if self.v_fc is not None and src_policy.v_fc is not None:
                    self.v_fc.load_state_dict(src_policy.v_fc.state_dict())
            self.value_head.load_state_dict(src_policy.value_head.state_dict())


class MEDARecurrentPolicy(nn.Module):
    """Recurrent / Hybrid / Active-Sensing Actor-Critic Policy for MEDA POMDP routing (M2, M3, M4).

    Architecture:
    - Actor CNN (L1: 64, L2: 128, L3: 128, stride=3, padding=1) + FC(256)
    - Residual GRU memory: actor_repr = feat + gru_proj(GRU(feat, h))
      (ensures smooth transfer from pretrained CNNs while giving full BPTT gradient flow)
    - Direction head: Linear(256 -> 8)
    - Optional Active Sensing head (M4): Linear(256 -> 3) for {SKIP, LOCAL_ROI, FULL_SCAN}
    - Optional Asymmetric Critic (M2/M3/M4): separate CNN + FC(256) operating on privileged
      6-channel ground-truth state during offline training (unused at test time!)
    - Optional Auxiliary Spatial Fault-Mask Head (M3/M4): lightweight Conv decoder tapping
      L1 (10x10) to predict (H_fault_mask, Y_fault_mask) during training (discarded at inference!)
    """

    def __init__(
        self,
        obs_shape: Tuple[int, int, int] = (30, 30, 6),
        num_actions: int = 8,
        critic_obs_shape: Tuple[int, int, int] | None = None,
        gru_hidden_size: int = 256,
        use_aux_fault_head: bool = False,
        active_sensing: bool = False,
        num_sense_modes: int = 3,
        use_belief_filter: bool = False,
    ) -> None:
        super().__init__()
        self.obs_shape = obs_shape
        self.num_actions = num_actions
        self.critic_obs_shape = critic_obs_shape or obs_shape
        self.gru_hidden_size = gru_hidden_size
        self.use_aux_fault_head = use_aux_fault_head
        self.active_sensing = active_sensing
        self.num_sense_modes = num_sense_modes
        self.use_belief_filter = use_belief_filter

        h, w, c = obs_shape
        self.conv1 = nn.Sequential(
            _init_orthogonal(nn.Conv2d(c, 64, kernel_size=3, stride=3, padding=1), np.sqrt(2.0)),
            nn.ReLU(),
        )
        self.conv23 = nn.Sequential(
            _init_orthogonal(nn.Conv2d(64, 128, kernel_size=3, stride=3, padding=1), np.sqrt(2.0)),
            nn.ReLU(),
            _init_orthogonal(nn.Conv2d(128, 128, kernel_size=3, stride=3, padding=1), np.sqrt(2.0)),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w, dtype=torch.float32)
            l1_feat = self.conv1(dummy)
            self.aux_spatial_size: Tuple[int, int] = (int(l1_feat.shape[2]), int(l1_feat.shape[3]))
            flat_dim = int(self.conv23(l1_feat).numel())

        self.fc = nn.Sequential(
            nn.Flatten(),
            _init_orthogonal(nn.Linear(flat_dim, 256), np.sqrt(2.0)),
            nn.ReLU(),
        )

        self.gru = nn.GRU(input_size=256, hidden_size=gru_hidden_size, num_layers=1, batch_first=False)
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
        self.gru_proj = _init_orthogonal(nn.Linear(gru_hidden_size, 256), gain=0.15)

        self.policy_head = _init_orthogonal(nn.Linear(256, num_actions), 0.01)
        self.sense_head: Optional[nn.Linear] = (
            _init_orthogonal(nn.Linear(256, num_sense_modes), 0.01) if active_sensing else None
        )

        # Auxiliary spatial fault-mask decoder on L1 features (training-only)
        self.aux_fault_head: Optional[nn.Sequential] = (
            nn.Sequential(
                _init_orthogonal(nn.Conv2d(64, 32, kernel_size=3, padding=1), np.sqrt(2.0)),
                nn.ReLU(),
                _init_orthogonal(nn.Conv2d(32, 2, kernel_size=1), 0.1),
            )
            if use_aux_fault_head
            else None
        )

        # Separate (potentially asymmetric/privileged) critic trunk
        ch, cw, cc = self.critic_obs_shape
        self.v_conv = _build_cnn_trunk(cc)
        with torch.no_grad():
            v_dummy = torch.zeros(1, cc, ch, cw, dtype=torch.float32)
            v_flat = int(self.v_conv(v_dummy).numel())
        self.v_fc = nn.Sequential(
            nn.Flatten(),
            _init_orthogonal(nn.Linear(v_flat, 256), np.sqrt(2.0)),
            nn.ReLU(),
        )
        self.value_head = _init_orthogonal(nn.Linear(256, 1), 1.0)

    def init_hidden(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_hidden_size, dtype=torch.float32, device=device)

    def _to_nchw(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        return obs.permute(0, 3, 1, 2).contiguous()

    def encode_actor(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._to_nchw(obs)
        l1 = self.conv1(x)
        feat = self.fc(self.conv23(l1))
        return feat, l1

    def forward_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        vx = self._to_nchw(critic_obs)
        return self.value_head(self.v_fc(self.v_conv(vx))).squeeze(-1)

    def step_actor_critic(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step rollout forward pass for (B, H, W, C) observations.

        Returns (dir_action, sense_action_or_None, total_log_prob, total_entropy, value, next_hidden).
        """
        feat, _ = self.encode_actor(obs)
        gru_out, next_hidden = self.gru(feat.unsqueeze(0), hidden)
        actor_repr = feat + self.gru_proj(gru_out.squeeze(0))

        dir_logits = self.policy_head(actor_repr)
        dir_dist = Categorical(logits=dir_logits)
        dir_act = torch.argmax(dir_logits, dim=-1) if deterministic else dir_dist.sample()
        log_prob = dir_dist.log_prob(dir_act)
        entropy = dir_dist.entropy()

        sense_act: Optional[torch.Tensor] = None
        if self.active_sensing and self.sense_head is not None:
            sense_logits = self.sense_head(actor_repr)
            sense_dist = Categorical(logits=sense_logits)
            sense_act = torch.argmax(sense_logits, dim=-1) if deterministic else sense_dist.sample()
            log_prob = log_prob + sense_dist.log_prob(sense_act)
            entropy = entropy + sense_dist.entropy()

        c_obs = critic_obs if critic_obs is not None else obs
        if c_obs.shape[-1] == self.critic_obs_shape[2]:
            values = self.forward_value(c_obs)
        else:
            values = torch.zeros(obs.shape[0], dtype=torch.float32, device=obs.device)
        return dir_act, sense_act, log_prob, entropy, values, next_hidden

    def evaluate_sequences(
        self,
        obs_seq: torch.Tensor,
        h0: torch.Tensor,
        prev_dones_seq: torch.Tensor,
        dir_actions_seq: torch.Tensor,
        sense_actions_seq: Optional[torch.Tensor] = None,
        critic_obs_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Evaluate (T, B, ...) sequence chunks with exact episode-boundary GRU hidden resets.

        Returns (total_log_probs [T, B], total_entropies [T, B], values [T, B], aux_logits [T, B, H1, W1, 2] | None).
        """
        T, B = obs_seq.shape[:2]
        flat_obs = obs_seq.reshape(T * B, *obs_seq.shape[2:])
        flat_feat, flat_l1 = self.encode_actor(flat_obs)
        feat_seq = flat_feat.reshape(T, B, 256)

        # Unroll GRU step-by-step so hidden state resets cleanly whenever prev_dones_seq[t, b] == 1
        h = h0
        gru_outs = []
        for t in range(T):
            reset_mask = (1.0 - prev_dones_seq[t]).view(1, B, 1)
            h = h * reset_mask
            out_t, h = self.gru(feat_seq[t : t + 1], h)
            gru_outs.append(out_t.squeeze(0))
        gru_seq = torch.stack(gru_outs, dim=0)  # (T, B, H)

        actor_repr = feat_seq + self.gru_proj(gru_seq)
        dir_logits = self.policy_head(actor_repr)
        dir_dist = Categorical(logits=dir_logits)
        log_probs = dir_dist.log_prob(dir_actions_seq)
        entropies = dir_dist.entropy()

        if self.active_sensing and self.sense_head is not None and sense_actions_seq is not None:
            sense_logits = self.sense_head(actor_repr)
            sense_dist = Categorical(logits=sense_logits)
            log_probs = log_probs + sense_dist.log_prob(sense_actions_seq)
            entropies = entropies + sense_dist.entropy()

        c_seq = critic_obs_seq if critic_obs_seq is not None else obs_seq
        flat_c = c_seq.reshape(T * B, *c_seq.shape[2:])
        values = self.forward_value(flat_c).reshape(T, B)

        aux_logits: Optional[torch.Tensor] = None
        if self.use_aux_fault_head and self.aux_fault_head is not None:
            # (T*B, 2, H1, W1) -> (T, B, H1, W1, 2)
            raw_aux = self.aux_fault_head(flat_l1).permute(0, 2, 3, 1).contiguous()
            aux_logits = raw_aux.reshape(T, B, self.aux_spatial_size[0], self.aux_spatial_size[1], 2)

        return log_probs, entropies, values, aux_logits

    def init_from_pretrained_cnn(
        self,
        src_policy: MEDACnnPolicy,
        channel_map: Tuple[int, int, int] = (0, 2, 3),
        critic_channel_map: Tuple[int, int, int] | None = None,
    ) -> None:
        """Warm-start actor CNN & policy head from a pretrained 3-channel Elfar MEDACnnPolicy."""
        with torch.no_grad():
            src_c = src_policy.obs_shape[2]
            dst_c = self.obs_shape[2]
            src_conv1: nn.Conv2d = src_policy.conv[0]  # type: ignore[assignment]
            dst_conv1: nn.Conv2d = self.conv1[0]       # type: ignore[assignment]
            if src_c == dst_c:
                dst_conv1.load_state_dict(src_conv1.state_dict())
            else:
                dst_conv1.weight.zero_()
                for s_idx, d_idx in enumerate(channel_map):
                    dst_conv1.weight[:, d_idx, :, :].copy_(src_conv1.weight[:, s_idx, :, :])
                if dst_conv1.bias is not None and src_conv1.bias is not None:
                    dst_conv1.bias.copy_(src_conv1.bias)

            # Copy L2 & L3 conv layers
            self.conv23[0].load_state_dict(src_policy.conv[2].state_dict())
            self.conv23[2].load_state_dict(src_policy.conv[4].state_dict())
            self.fc.load_state_dict(src_policy.fc.state_dict())
            self.policy_head.load_state_dict(src_policy.policy_head.state_dict())

            # Warm-start critic with explicit channel alignment (privileged: (0,1,2); belief: (0,2,3))
            if src_policy.v_conv is not None:
                v_dst_c = self.critic_obs_shape[2]
                v_src_conv1: nn.Conv2d = src_policy.v_conv[0]  # type: ignore[assignment]
                v_dst_conv1: nn.Conv2d = self.v_conv[0]        # type: ignore[assignment]
                if src_c == v_dst_c:
                    v_dst_conv1.load_state_dict(v_src_conv1.state_dict())
                else:
                    v_dst_conv1.weight.zero_()
                    c_map = critic_channel_map if critic_channel_map is not None else (0, 1, 2)
                    for s_idx, d_idx in enumerate(c_map):
                        if s_idx < src_c and d_idx < v_dst_c:
                            v_dst_conv1.weight[:, d_idx, :, :].copy_(v_src_conv1.weight[:, s_idx, :, :])
                    if v_dst_conv1.bias is not None and v_src_conv1.bias is not None:
                        v_dst_conv1.bias.copy_(v_src_conv1.bias)
                self.v_conv[2].load_state_dict(src_policy.v_conv[2].state_dict())
                self.v_conv[4].load_state_dict(src_policy.v_conv[4].state_dict())
                if src_policy.v_fc is not None:
                    self.v_fc.load_state_dict(src_policy.v_fc.state_dict())
                self.value_head.load_state_dict(src_policy.value_head.state_dict())
