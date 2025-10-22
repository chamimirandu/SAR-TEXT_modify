"""
Explainable SAR Retrieval
Addresses Research Gap: Black-box model behavior

Provides interpretability through attention visualization and textual explanations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple
import open_clip
from PIL import Image
import matplotlib.pyplot as plt


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for Vision Transformers
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(
        self,
        image: torch.Tensor,
        text_features: torch.Tensor
    ) -> np.ndarray:
        """
        Generate CAM heatmap

        Args:
            image: [1, 3, H, W]
            text_features: [1, embed_dim]
        Returns:
            heatmap: [H, W]
        """
        self.model.zero_grad()

        # Forward pass
        image_features = self.model.encode_image(image)

        # Compute similarity with text
        similarity = (image_features @ text_features.t()).squeeze()

        # Backward pass
        similarity.backward()

        # Get gradients and activations
        gradients = self.gradients.detach()
        activations = self.activations.detach()

        # For ViT, reshape to spatial grid
        # Assuming activations are [B, num_patches, embed_dim]
        B, num_patches, C = activations.shape
        grid_size = int(num_patches ** 0.5)

        # Pool gradients to get weights
        weights = gradients.mean(dim=(0, 1), keepdim=True)  # [1, 1, C]

        # Weighted combination
        cam = (weights * activations).sum(dim=-1)  # [B, num_patches]
        cam = cam.reshape(B, grid_size, grid_size)

        # Normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / cam.max()

        return cam[0].cpu().numpy()


class AttentionRollout:
    """
    Attention rollout for ViT interpretability
    """
    def __init__(self, model):
        self.model = model
        self.attentions = []

        # Hook attention layers
        for layer in self.model.visual.transformer.resblocks:
            layer.attn.register_forward_hook(self.save_attention)

    def save_attention(self, module, input, output):
        # Save attention weights
        self.attentions.append(output[1])  # Assuming output[1] contains attention weights

    def generate_rollout(self, image: torch.Tensor) -> np.ndarray:
        """
        Generate attention rollout visualization

        Args:
            image: [1, 3, H, W]
        Returns:
            attention_map: [H, W]
        """
        self.attentions = []

        with torch.no_grad():
            _ = self.model.encode_image(image)

        # Combine attention from all layers
        # Each attention: [B, num_heads, num_patches, num_patches]
        attentions = torch.stack(self.attentions)  # [num_layers, B, num_heads, N, N]

        # Average over heads
        attentions = attentions.mean(dim=2)  # [num_layers, B, N, N]

        # Add identity matrix (residual connections)
        residual_att = torch.eye(attentions.size(-1)).to(attentions.device)
        attentions = attentions + residual_att

        # Normalize
        attentions = attentions / attentions.sum(dim=-1, keepdim=True)

        # Multiply attention matrices (rollout)
        rollout = attentions[0]
        for i in range(1, len(attentions)):
            rollout = torch.matmul(attentions[i], rollout)

        # Extract CLS token attention
        cls_attention = rollout[0, 0, 1:]  # Exclude CLS token itself

        # Reshape to spatial grid
        grid_size = int(cls_attention.size(0) ** 0.5)
        attention_map = cls_attention.reshape(grid_size, grid_size)

        return attention_map.cpu().numpy()


class ExplainableSARRetrieval:
    """
    Complete explainable retrieval system
    """
    def __init__(self, model_path: str, model_name: str = "ViT-L-14"):
        # Load model
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained='openai'
        )

        # Load fine-tuned weights
        checkpoint = torch.load(model_path)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()
        self.model = self.model.cuda()

        self.tokenizer = open_clip.get_tokenizer(model_name)

        # Initialize explainability modules
        target_layer = self.model.visual.transformer.resblocks[-1]
        self.gradcam = GradCAM(self.model, target_layer)
        self.attention_rollout = AttentionRollout(self.model)

    def retrieve_with_explanation(
        self,
        query_image_path: str,
        candidate_texts: List[str],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Retrieve top-k texts with explanations

        Args:
            query_image_path: Path to SAR image
            candidate_texts: List of text descriptions
            top_k: Number of results to return
        Returns:
            List of dicts with text, score, and explanation
        """
        # Load and preprocess image
        image = Image.open(query_image_path).convert('RGB')
        image_tensor = self.preprocess(image).unsqueeze(0).cuda()

        # Encode
        with torch.no_grad():
            image_features = self.model.encode_image(image_tensor)
            image_features = F.normalize(image_features, dim=-1)

            text_tokens = self.tokenizer(candidate_texts).cuda()
            text_features = self.model.encode_text(text_tokens)
            text_features = F.normalize(text_features, dim=-1)

        # Compute similarities
        similarities = (image_features @ text_features.t()).squeeze()
        top_indices = similarities.topk(top_k).indices

        # Generate explanations for top-k
        results = []
        for idx in top_indices:
            text = candidate_texts[idx]
            score = similarities[idx].item()

            # Generate visual explanation
            text_feat = text_features[idx:idx+1]

            # GradCAM heatmap
            heatmap = self.gradcam.generate_cam(image_tensor, text_feat)

            # Attention rollout
            attention_map = self.attention_rollout.generate_rollout(image_tensor)

            # Generate textual explanation
            explanation = self._generate_textual_explanation(
                image_features[0],
                text_feat[0],
                score
            )

            results.append({
                'text': text,
                'score': score,
                'heatmap': heatmap,
                'attention_map': attention_map,
                'explanation': explanation
            })

        return results

    def _generate_textual_explanation(
        self,
        image_feat: torch.Tensor,
        text_feat: torch.Tensor,
        similarity: float
    ) -> str:
        """
        Generate human-readable explanation
        """
        # Analyze feature alignment
        feat_diff = (image_feat - text_feat).abs()
        aligned_dims = (feat_diff < 0.1).sum().item()
        total_dims = image_feat.size(0)

        alignment_pct = (aligned_dims / total_dims) * 100

        # Generate explanation
        if similarity > 0.8:
            confidence = "very high"
        elif similarity > 0.6:
            confidence = "high"
        elif similarity > 0.4:
            confidence = "moderate"
        else:
            confidence = "low"

        explanation = (
            f"The retrieval confidence is {confidence} (score: {similarity:.3f}). "
            f"Approximately {alignment_pct:.1f}% of visual features align with the text description. "
        )

        if similarity > 0.6:
            explanation += "The SAR signatures strongly match the textual semantics."
        else:
            explanation += "There is limited alignment between SAR features and text."

        return explanation

    def visualize_explanation(
        self,
        image_path: str,
        result: Dict,
        save_path: str = None
    ):
        """
        Create visualization of explanation
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original image
        image = Image.open(image_path)
        axes[0].imshow(image)
        axes[0].set_title("Original SAR Image")
        axes[0].axis('off')

        # GradCAM heatmap
        heatmap = result['heatmap']
        axes[1].imshow(image)
        axes[1].imshow(heatmap, cmap='jet', alpha=0.5)
        axes[1].set_title(f"GradCAM (Score: {result['score']:.3f})")
        axes[1].axis('off')

        # Attention rollout
        attention = result['attention_map']
        axes[2].imshow(image)
        axes[2].imshow(attention, cmap='jet', alpha=0.5)
        axes[2].set_title("Attention Rollout")
        axes[2].axis('off')

        # Add text and explanation
        fig.suptitle(f"Retrieved Text: {result['text']}", fontsize=12, fontweight='bold')
        fig.text(0.5, 0.02, result['explanation'], ha='center', wrap=True, fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()


# Example usage
def main():
    # Initialize explainable retrieval system
    explainer = ExplainableSARRetrieval(
        model_path="./checkpoints/sarclip_best.pt",
        model_name="ViT-L-14"
    )

    # Candidate texts
    candidate_texts = [
        "A large cargo ship traveling through open water",
        "Two small boats near the coastline",
        "An aircraft carrier with multiple vessels nearby",
        "A container ship docked at a port",
        "Several fishing boats in formation"
    ]

    # Retrieve with explanations
    results = explainer.retrieve_with_explanation(
        query_image_path="./test_images/ship001.jpg",
        candidate_texts=candidate_texts,
        top_k=3
    )

    # Visualize top result
    explainer.visualize_explanation(
        image_path="./test_images/ship001.jpg",
        result=results[0],
        save_path="./explanation_visualization.png"
    )

    # Print explanations
    for i, result in enumerate(results):
        print(f"\n--- Rank {i+1} ---")
        print(f"Text: {result['text']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Explanation: {result['explanation']}")


if __name__ == "__main__":
    main()
