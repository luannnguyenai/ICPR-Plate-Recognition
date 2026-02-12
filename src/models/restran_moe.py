"""ResTranMoE: ResNet34 + Sparse MoE + Transformer architecture with STN.

Extends the ResTranOCR pipeline by inserting a Sparse Mixture of Experts
layer between the ResNet34 backbone and AttentionFusion.

Pipeline:
    Input (5 frames)
      → [Optional STN alignment]
      → ResNet34 backbone          → [B*F, 512, 1, W']
      → **Sparse MoE**            → [B*F, 512, 1, W']
      → Attention Fusion           → [B, 512, 1, W']
      → Positional Encoding + Transformer Encoder
      → CTC Head
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components import (
    AttentionFusion,
    PositionalEncoding,
    ResNetFeatureExtractor,
    STNBlock,
)
from src.models.sparse_moe import SparseMoE


class ResTranMoE(nn.Module):
    """ResNet34 + Sparse MoE + Transformer OCR model for multi-frame input.

    During training, ``forward()`` returns ``(log_probs, aux_loss)`` where
    ``aux_loss`` is the MoE load-balancing loss.  During evaluation it returns
    only ``log_probs`` to stay compatible with the existing inference pipeline.
    """

    def __init__(
        self,
        num_classes: int,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int = 1024,
        transformer_heads: int = 8,
        transformer_layers: int = 3,
        transformer_ff_dim: int = 2048,
        dropout: float = 0.1,
        use_stn: bool = True,
    ):
        super().__init__()
        self.cnn_channels = 512
        self.use_stn = use_stn

        # 1. Spatial Transformer Network (optional)
        if self.use_stn:
            self.stn = STNBlock(in_channels=3)

        # 2. Backbone: ResNet34
        self.backbone = ResNetFeatureExtractor(pretrained=False)

        # 3. ★ Sparse Mixture of Experts ★
        self.moe = SparseMoE(
            in_features=self.cnn_channels,
            num_experts=num_experts,
            top_k=top_k,
            expert_hidden_dim=expert_hidden_dim,
        )

        # 4. Attention Fusion
        self.fusion = AttentionFusion(channels=self.cnn_channels)

        # 5. Transformer Encoder
        self.pos_encoder = PositionalEncoding(
            d_model=self.cnn_channels, dropout=dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.cnn_channels,
            nhead=transformer_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=transformer_layers
        )

        # 6. Prediction Head
        self.head = nn.Linear(self.cnn_channels, num_classes)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [Batch, Frames, 3, H, W]
        Returns:
            Training:  (log_probs [B, W', C], aux_loss scalar)
            Eval:      log_probs  [B, W', C]
        """
        b, f, c, h, w = x.size()
        x_flat = x.view(b * f, c, h, w)  # [B*F, C, H, W]

        # 1. Optional STN alignment
        if self.use_stn:
            theta = self.stn(x_flat)  # [B*F, 2, 3]
            grid = F.affine_grid(theta, x_flat.size(), align_corners=False)
            x_aligned = F.grid_sample(x_flat, grid, align_corners=False)
        else:
            x_aligned = x_flat

        # 2. Backbone features
        features = self.backbone(x_aligned)  # [B*F, 512, 1, W']

        # 3. Sparse MoE (per-frame, per-position expert routing)
        features, aux_loss = self.moe(features)  # [B*F, 512, 1, W'], scalar

        # 4. Attention Fusion across frames
        fused = self.fusion(features)  # [B, 512, 1, W']

        # 5. Prepare for Transformer: [B, C, 1, W'] → [B, W', C]
        seq_input = fused.squeeze(2).permute(0, 2, 1)

        # 6. Positional encoding + Transformer
        seq_input = self.pos_encoder(seq_input)
        seq_out = self.transformer(seq_input)  # [B, W', C]

        # 7. CTC prediction head
        out = self.head(seq_out)  # [B, W', Num_Classes]
        log_probs = out.log_softmax(2)

        if self.training:
            return log_probs, aux_loss
        return log_probs
