"""CNN actor-critic policy matching Table I of Elfar et al. (IEEE TCAD 2023)."""

from __future__ import annotations

from typing import Tuple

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
