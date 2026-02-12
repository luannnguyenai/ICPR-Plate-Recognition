"""Sparse Mixture of Experts (MoE) module for multi-frame feature processing.

Inserts at the feature bottleneck between the backbone (ResNet34/CNN) and
AttentionFusion.  Each spatial position (width-token) in each frame's feature
map is independently routed to the top-K experts via a learned gating network.

Reference: Shazeer et al., "Outrageously Large Neural Networks: The
Sparsely-Gated Mixture-of-Experts Layer", ICLR 2017.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """A lightweight feed-forward expert operating on per-token features.

    Architecture: Linear → GELU → Linear (channel-wise FFN per spatial position).
    """

    def __init__(self, in_features: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, in_features]  (flattened tokens selected for this expert)
        Returns:
            [N, in_features]
        """
        return self.net(x)


class SparseMoE(nn.Module):
    """Sparse Mixture of Experts layer with top-K gating and load-balancing loss.

    Designed to operate on backbone feature maps of shape [B*F, C, 1, W'].
    Each width-position is treated as an independent token that gets routed to
    the top-K experts via a learned linear gate.

    Attributes:
        num_experts: Total number of expert networks.
        top_k: Number of experts activated per token.
    """

    def __init__(
        self,
        in_features: int = 512,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int = 1024,
    ):
        super().__init__()
        assert top_k <= num_experts, "top_k must be <= num_experts"

        self.in_features = in_features
        self.num_experts = num_experts
        self.top_k = top_k

        # Gating network: projects each token to expert logits
        self.gate = nn.Linear(in_features, num_experts, bias=False)

        # Expert pool
        self.experts = nn.ModuleList(
            [Expert(in_features, expert_hidden_dim) for _ in range(num_experts)]
        )

    def _compute_aux_loss(
        self, gate_probs: torch.Tensor, expert_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute load-balancing auxiliary loss (Switch Transformer style).

        Encourages uniform expert utilization across tokens.

        Args:
            gate_probs: Softmax gating probabilities [num_tokens, num_experts]
            expert_mask: One-hot top-K mask          [num_tokens, num_experts]
        Returns:
            Scalar auxiliary loss.
        """
        # f_i: fraction of tokens dispatched to expert i
        # P_i: mean gate probability assigned to expert i
        num_tokens = gate_probs.size(0)
        f = expert_mask.float().sum(dim=0) / num_tokens   # [num_experts]
        P = gate_probs.mean(dim=0)                         # [num_experts]
        aux_loss = (f * P).sum() * self.num_experts
        return aux_loss

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Feature maps from backbone [B*F, C, H, W'] where H is typically 1.
        Returns:
            out: Processed feature maps, same shape as input [B*F, C, H, W'].
            aux_loss: Scalar load-balancing loss (0 when not training).
        """
        bf, c, h, w = x.shape

        # Reshape to tokens: [B*F, C, H, W'] → [B*F * H * W', C]
        tokens = x.permute(0, 2, 3, 1).reshape(-1, c)  # [N, C]
        num_tokens = tokens.size(0)

        # Gate logits and probabilities
        gate_logits = self.gate(tokens)                  # [N, num_experts]
        gate_probs = F.softmax(gate_logits, dim=-1)      # [N, num_experts]

        # Top-K selection
        top_k_probs, top_k_indices = torch.topk(
            gate_probs, self.top_k, dim=-1
        )  # both [N, top_k]

        # Normalize selected probabilities to sum to 1
        top_k_weights = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-9)

        # Compute auxiliary loss (only during training)
        if self.training:
            expert_mask = torch.zeros_like(gate_probs)
            expert_mask.scatter_(1, top_k_indices, 1.0)
            aux_loss = self._compute_aux_loss(gate_probs, expert_mask)
        else:
            aux_loss = torch.tensor(0.0, device=x.device)

        # Dispatch tokens to experts and combine
        output = torch.zeros_like(tokens)  # [N, C]

        for expert_idx in range(self.num_experts):
            # Find which tokens selected this expert, and which k-slot it's in
            # expert_mask_k[i, j] = True if token i chose this expert at slot j
            mask = top_k_indices == expert_idx  # [N, top_k]
            token_mask = mask.any(dim=-1)       # [N]

            if not token_mask.any():
                continue

            # Gather the selected tokens
            selected_tokens = tokens[token_mask]         # [S, C]
            expert_out = self.experts[expert_idx](selected_tokens)  # [S, C]

            # Determine weights for this expert across k-slots
            # For each selected token, sum the weights from all slots where
            # this expert was chosen (usually just one slot)
            weights_for_expert = (
                (mask[token_mask].float() * top_k_weights[token_mask])
                .sum(dim=-1, keepdim=True)
            )  # [S, 1]

            output[token_mask] += expert_out * weights_for_expert

        # Reshape back to feature map: [N, C] → [B*F, C, H, W']
        output = output.reshape(bf, h, w, c).permute(0, 3, 1, 2)

        return output, aux_loss
