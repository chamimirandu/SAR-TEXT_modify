"""
Cross-Modal SAR-Optical Fusion
Addresses Research Gap: Single modality limitation

Fuses SAR and optical imagery for enhanced understanding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import open_clip


class CrossModalAttention(nn.Module):
    """
    Cross-attention mechanism for SAR-Optical fusion
    """
    def __init__(self, embed_dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        # Query, Key, Value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Layer norm
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, query_feat: torch.Tensor, context_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query_feat: [B, embed_dim] - SAR features
            context_feat: [B, embed_dim] - Optical features
        Returns:
            Fused features [B, embed_dim]
        """
        B = query_feat.size(0)

        # Project to Q, K, V
        Q = self.q_proj(query_feat).view(B, self.num_heads, self.head_dim)
        K = self.k_proj(context_feat).view(B, self.num_heads, self.head_dim)
        V = self.v_proj(context_feat).view(B, self.num_heads, self.head_dim)

        # Scaled dot-product attention
        attn_scores = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)

        # Apply attention
        attn_output = attn_weights @ V
        attn_output = attn_output.view(B, self.embed_dim)
        attn_output = self.out_proj(attn_output)

        # Residual connection and norm
        query_feat = self.norm1(query_feat + attn_output)

        # FFN
        ffn_output = self.ffn(query_feat)
        output = self.norm2(query_feat + ffn_output)

        return output


class SAROpticalFusionEncoder(nn.Module):
    """
    Dual-encoder architecture with cross-modal fusion
    """
    def __init__(
        self,
        model_name: str = "ViT-L-14",
        fusion_layers: int = 2,
        shared_weights: bool = False
    ):
        super().__init__()
        self.fusion_layers = fusion_layers
        self.shared_weights = shared_weights

        # Create SAR encoder
        sar_model, _, _ = open_clip.create_model_and_transforms(
            model_name,
            pretrained='openai'
        )
        self.sar_encoder = sar_model.visual

        # Create Optical encoder
        if shared_weights:
            self.optical_encoder = self.sar_encoder
        else:
            opt_model, _, _ = open_clip.create_model_and_transforms(
                model_name,
                pretrained='openai'
            )
            self.optical_encoder = opt_model.visual

        # Cross-modal fusion blocks
        embed_dim = self.sar_encoder.output_dim
        self.sar_to_optical = nn.ModuleList([
            CrossModalAttention(embed_dim) for _ in range(fusion_layers)
        ])
        self.optical_to_sar = nn.ModuleList([
            CrossModalAttention(embed_dim) for _ in range(fusion_layers)
        ])

        # Final fusion
        self.final_fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

    def forward(
        self,
        sar_image: torch.Tensor,
        optical_image: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            sar_image: [B, 3, H, W] - SAR imagery
            optical_image: [B, 3, H, W] - Optical imagery (optional)
        Returns:
            Fused features [B, embed_dim]
        """
        # Encode both modalities
        sar_feat = self.sar_encoder(sar_image)

        # If no optical image, return SAR features only
        if optical_image is None:
            return sar_feat

        optical_feat = self.optical_encoder(optical_image)

        # Iterative cross-modal fusion
        for sar_attn, opt_attn in zip(self.sar_to_optical, self.optical_to_sar):
            # SAR attends to optical
            sar_fused = sar_attn(sar_feat, optical_feat)
            # Optical attends to SAR
            optical_fused = opt_attn(optical_feat, sar_feat)
            # Update features
            sar_feat = sar_fused
            optical_feat = optical_fused

        # Final fusion
        combined = torch.cat([sar_feat, optical_feat], dim=-1)
        fused = self.final_fusion(combined)

        return fused


class SAROpticalCLIP(nn.Module):
    """
    Complete SAR-Optical CLIP model with cross-modal fusion
    """
    def __init__(
        self,
        model_name: str = "ViT-L-14",
        fusion_layers: int = 2,
        shared_weights: bool = False
    ):
        super().__init__()

        # Dual-modal vision encoder
        self.visual = SAROpticalFusionEncoder(
            model_name,
            fusion_layers,
            shared_weights
        )

        # Text encoder
        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name,
            pretrained='openai'
        )
        self.text = clip_model.text

        # Temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)

    def encode_image(
        self,
        sar_image: torch.Tensor,
        optical_image: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.visual(sar_image, optical_image)

    def encode_text(self, text: torch.Tensor) -> torch.Tensor:
        return self.text(text)

    def forward(
        self,
        sar_image: torch.Tensor,
        text: torch.Tensor,
        optical_image: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            sar_image: [B, 3, H, W]
            text: [B, seq_len]
            optical_image: [B, 3, H, W] (optional)
        Returns:
            image_features, text_features, logit_scale
        """
        image_features = self.encode_image(sar_image, optical_image)
        text_features = self.encode_text(text)

        # Normalize
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        return image_features, text_features, self.logit_scale.exp()


# Dataset for SAR-Optical pairs
class SAROpticalDataset(torch.utils.data.Dataset):
    """
    Dataset loader for paired SAR-Optical images
    """
    def __init__(
        self,
        csv_path: str,
        sar_transform,
        optical_transform,
        has_optical: bool = True
    ):
        import pandas as pd
        self.data = pd.read_csv(csv_path)
        self.sar_transform = sar_transform
        self.optical_transform = optical_transform
        self.has_optical = has_optical

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        from PIL import Image
        row = self.data.iloc[idx]

        # Load SAR image
        sar_path = row['sar_filepath']
        sar_image = Image.open(sar_path).convert('RGB')
        sar_image = self.sar_transform(sar_image)

        # Load optical image if available
        optical_image = None
        if self.has_optical and 'optical_filepath' in row:
            optical_path = row['optical_filepath']
            optical_image = Image.open(optical_path).convert('RGB')
            optical_image = self.optical_transform(optical_image)

        caption = row['caption']

        return sar_image, optical_image, caption


# Training function
def train_cross_modal_clip():
    """
    Training script for SAR-Optical CLIP
    """
    import open_clip
    from torch.utils.data import DataLoader

    # Model
    model = SAROpticalCLIP(
        model_name="ViT-L-14",
        fusion_layers=2,
        shared_weights=False
    )
    model = model.cuda()

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,
        weight_decay=0.5
    )

    tokenizer = open_clip.get_tokenizer("ViT-L-14")

    # Training loop
    for epoch in range(32):
        for sar_images, optical_images, captions in train_loader:
            sar_images = sar_images.cuda()
            optical_images = optical_images.cuda() if optical_images is not None else None
            texts = tokenizer(captions).cuda()

            # Forward
            image_features, text_features, logit_scale = model(
                sar_images, texts, optical_images
            )

            # Contrastive loss
            logits_per_image = logit_scale * image_features @ text_features.t()
            logits_per_text = logits_per_image.t()

            labels = torch.arange(len(sar_images)).cuda()
            loss = (
                F.cross_entropy(logits_per_image, labels) +
                F.cross_entropy(logits_per_text, labels)
            ) / 2

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


if __name__ == "__main__":
    # Test
    model = SAROpticalCLIP()

    sar_img = torch.randn(2, 3, 224, 224)
    opt_img = torch.randn(2, 3, 224, 224)
    text = torch.randint(0, 49408, (2, 77))

    img_feat, txt_feat, scale = model(sar_img, text, opt_img)

    print(f"Image features: {img_feat.shape}")
    print(f"Text features: {txt_feat.shape}")
