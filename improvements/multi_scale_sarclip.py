"""
Multi-Scale SAR-CLIP Implementation
Addresses Research Gap: Limited single-scale understanding

This implementation extends SAR-CLIP with pyramid vision transformers
to handle SAR images at multiple resolutions simultaneously.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import open_clip


class PyramidVisionEncoder(nn.Module):
    """
    Multi-scale vision encoder that processes SAR images at different resolutions
    """
    def __init__(
        self,
        base_model: str = "ViT-L-14",
        scales: List[int] = [224, 384, 512],
        fusion_method: str = "attention"
    ):
        super().__init__()
        self.scales = scales
        self.fusion_method = fusion_method

        # Create encoders for each scale
        self.encoders = nn.ModuleList()
        for scale in scales:
            encoder, _, transform = open_clip.create_model_and_transforms(
                base_model,
                pretrained='openai'
            )
            self.encoders.append(encoder.visual)

        # Fusion module
        embed_dim = self.encoders[0].output_dim
        if fusion_method == "attention":
            self.fusion = MultiScaleAttentionFusion(
                embed_dim=embed_dim,
                num_scales=len(scales)
            )
        elif fusion_method == "concat":
            self.fusion = nn.Linear(embed_dim * len(scales), embed_dim)
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: Input SAR image [B, C, H, W]
        Returns:
            Multi-scale fused features [B, embed_dim]
        """
        # Extract features at each scale
        scale_features = []
        for encoder, target_size in zip(self.encoders, self.scales):
            # Resize to target scale
            resized = F.interpolate(
                image,
                size=(target_size, target_size),
                mode='bilinear',
                align_corners=False
            )
            # Encode
            features = encoder(resized)
            scale_features.append(features)

        # Fuse multi-scale features
        if self.fusion_method == "attention":
            fused = self.fusion(scale_features)
        else:  # concat
            fused = self.fusion(torch.cat(scale_features, dim=-1))

        return fused


class MultiScaleAttentionFusion(nn.Module):
    """
    Attention-based fusion of multi-scale features
    """
    def __init__(self, embed_dim: int, num_scales: int):
        super().__init__()
        self.num_scales = num_scales
        self.embed_dim = embed_dim

        # Scale importance predictor
        self.scale_attention = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.ReLU(),
            nn.Linear(embed_dim // 4, 1)
        )

        # Feature refinement
        self.refinement = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

    def forward(self, scale_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            scale_features: List of [B, embed_dim] tensors
        Returns:
            Fused features [B, embed_dim]
        """
        # Stack features
        stacked = torch.stack(scale_features, dim=1)  # [B, num_scales, embed_dim]

        # Compute attention weights for each scale
        attn_logits = self.scale_attention(stacked)  # [B, num_scales, 1]
        attn_weights = F.softmax(attn_logits, dim=1)  # [B, num_scales, 1]

        # Weighted sum
        fused = (stacked * attn_weights).sum(dim=1)  # [B, embed_dim]

        # Refine
        fused = self.refinement(fused)

        return fused


class MultiScaleSARCLIP(nn.Module):
    """
    Complete Multi-Scale SAR-CLIP model
    """
    def __init__(
        self,
        base_model: str = "ViT-L-14",
        scales: List[int] = [224, 384, 512],
        fusion_method: str = "attention"
    ):
        super().__init__()

        # Multi-scale vision encoder
        self.visual = PyramidVisionEncoder(base_model, scales, fusion_method)

        # Text encoder (standard CLIP)
        clip_model, _, _ = open_clip.create_model_and_transforms(
            base_model,
            pretrained='openai'
        )
        self.text = clip_model.text

        # Temperature parameter
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)  # ln(1/0.07)

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        return self.visual(image)

    def encode_text(self, text: torch.Tensor) -> torch.Tensor:
        return self.text(text)

    def forward(
        self,
        image: torch.Tensor,
        text: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            image: [B, C, H, W]
            text: [B, seq_len]
        Returns:
            image_features: [B, embed_dim]
            text_features: [B, embed_dim]
            logit_scale: scalar
        """
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        # Normalize
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        return image_features, text_features, self.logit_scale.exp()


# Training script
def train_multiscale_sarclip():
    """
    Example training loop for Multi-Scale SAR-CLIP
    """
    import open_clip
    from torch.utils.data import DataLoader

    # Initialize model
    model = MultiScaleSARCLIP(
        base_model="ViT-L-14",
        scales=[224, 384, 512],
        fusion_method="attention"
    )
    model = model.cuda()

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,
        weight_decay=0.5
    )

    # Tokenizer
    tokenizer = open_clip.get_tokenizer("ViT-L-14")

    # Training loop
    for epoch in range(32):
        for batch_idx, (images, captions) in enumerate(train_loader):
            images = images.cuda()
            texts = tokenizer(captions).cuda()

            # Forward pass
            image_features, text_features, logit_scale = model(images, texts)

            # Compute contrastive loss
            logits_per_image = logit_scale * image_features @ text_features.t()
            logits_per_text = logits_per_image.t()

            labels = torch.arange(len(images)).cuda()
            loss_i = F.cross_entropy(logits_per_image, labels)
            loss_t = F.cross_entropy(logits_per_text, labels)
            loss = (loss_i + loss_t) / 2

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")


if __name__ == "__main__":
    # Test the model
    model = MultiScaleSARCLIP()

    # Dummy inputs
    image = torch.randn(2, 3, 512, 512)
    text = torch.randint(0, 49408, (2, 77))

    # Forward pass
    image_feat, text_feat, scale = model(image, text)

    print(f"Image features: {image_feat.shape}")
    print(f"Text features: {text_feat.shape}")
    print(f"Logit scale: {scale.item():.4f}")
