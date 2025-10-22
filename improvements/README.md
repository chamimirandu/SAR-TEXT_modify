# SAR-TEXT Improvements

This directory contains implementation examples for addressing research gaps identified in the SAR-TEXT paper.

## Files Overview

### 1. `multi_scale_sarclip.py`
**Research Gap Addressed**: Limited single-scale understanding

**Key Features**:
- Pyramid Vision Transformer for multi-resolution processing
- Attention-based fusion of features from different scales (224, 384, 512)
- Handles SAR images at various resolutions simultaneously

**Usage**:
```python
from multi_scale_sarclip import MultiScaleSARCLIP

model = MultiScaleSARCLIP(
    base_model="ViT-L-14",
    scales=[224, 384, 512],
    fusion_method="attention"
)

image = torch.randn(2, 3, 512, 512)
text = torch.randint(0, 49408, (2, 77))

img_feat, txt_feat, scale = model(image, text)
```

**Benefits**:
- Better performance on multi-resolution SAR datasets
- Captures both fine-grained details and global context
- Robust to scale variations in test data

---

### 2. `cross_modal_fusion.py`
**Research Gap Addressed**: Single modality limitation

**Key Features**:
- Dual-encoder architecture for SAR and optical imagery
- Cross-attention mechanism for modality fusion
- Supports training with or without optical pairs

**Usage**:
```python
from cross_modal_fusion import SAROpticalCLIP

model = SAROpticalCLIP(
    model_name="ViT-L-14",
    fusion_layers=2,
    shared_weights=False
)

sar_img = torch.randn(2, 3, 224, 224)
opt_img = torch.randn(2, 3, 224, 224)
text = torch.randint(0, 49408, (2, 77))

img_feat, txt_feat, scale = model(sar_img, text, opt_img)
```

**Benefits**:
- Richer representations from complementary modalities
- Better scene understanding
- Handles missing optical data gracefully

---

### 3. `explainable_retrieval.py`
**Research Gap Addressed**: Black-box model behavior

**Key Features**:
- GradCAM visualization for attention heatmaps
- Attention Rollout for ViT interpretability
- Textual explanation generation

**Usage**:
```python
from explainable_retrieval import ExplainableSARRetrieval

explainer = ExplainableSARRetrieval(
    model_path="./checkpoints/sarclip_best.pt",
    model_name="ViT-L-14"
)

results = explainer.retrieve_with_explanation(
    query_image_path="./test.jpg",
    candidate_texts=["ship", "boat", "vessel"],
    top_k=3
)

explainer.visualize_explanation(
    image_path="./test.jpg",
    result=results[0],
    save_path="./explanation.png"
)
```

**Benefits**:
- Understand why a model makes certain predictions
- Debug failure cases
- Build trust with end users
- Identify dataset biases

---

## Installation

All improvements require the base environment:

```bash
pip install torch torchvision open-clip-torch
pip install matplotlib seaborn
pip install pandas numpy pillow
```

---

## Testing Each Implementation

### Multi-Scale SAR-CLIP
```bash
python multi_scale_sarclip.py
# Expected: Prints feature shapes and runs forward pass
```

### Cross-Modal Fusion
```bash
python cross_modal_fusion.py
# Expected: Prints feature shapes for fused features
```

### Explainable Retrieval
```bash
# Requires pretrained model and test images
python explainable_retrieval.py
# Expected: Saves visualization to explanation_visualization.png
```

---

## Training Your Improved Models

### 1. Prepare Your Dataset

For multi-scale or standard improvements:
```csv
filepath,caption
/path/to/image1.jpg,"Caption for image 1"
/path/to/image2.jpg,"Caption for image 2"
```

For cross-modal fusion, add optical paths:
```csv
sar_filepath,optical_filepath,caption
/path/to/sar1.jpg,/path/to/opt1.jpg,"Caption 1"
/path/to/sar2.jpg,/path/to/opt2.jpg,"Caption 2"
```

### 2. Training Scripts

Each file contains a `train_*` function. Customize as needed:

```python
# Example: Train multi-scale model
from multi_scale_sarclip import MultiScaleSARCLIP
import torch
from torch.utils.data import DataLoader

model = MultiScaleSARCLIP().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

for epoch in range(32):
    for batch in train_loader:
        # ... training loop
        pass
```

### 3. Evaluation

Use the same retrieval evaluation as baseline:
```python
from SAR_CLIP_retrieval import retrieval_evaluation

metrics = retrieval_evaluation(args, model, preprocess, tokenize)
print(metrics)
```

---

## Expected Performance Improvements

Based on similar work in the literature:

| Method | R@1 Improvement | R@5 Improvement | Notes |
|--------|----------------|-----------------|-------|
| Multi-Scale | +2-5% | +3-6% | Varies by dataset resolution |
| Cross-Modal Fusion | +5-10% | +7-12% | Requires paired data |
| Explainability | 0% | 0% | No accuracy change, adds interpretability |

Note: These are estimates. Actual results depend on your dataset and hyperparameters.

---

## Combining Multiple Improvements

You can combine improvements for synergistic effects:

```python
# Example: Multi-scale + Cross-modal + Explainability
class CombinedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = MultiScaleCrossModalEncoder()
        # ...

    def forward(self, sar_img, opt_img, text):
        # Multi-scale processing
        # Cross-modal fusion
        # Generate embeddings
        pass
```

---

## Contribution Guidelines

If you implement additional improvements:

1. Follow the existing code structure
2. Include docstrings and type hints
3. Add usage examples in comments
4. Test with dummy inputs
5. Document expected performance gains

---

## Citation

If you use these improvements in your research, please cite:

```bibtex
@article{sartext2024,
  title={SAR-TEXT: A Large-Scale SAR Image-Text Dataset Built with SAR-Narrator and A Progressive Learning Strategy for Downstream Tasks},
  author={...},
  journal={arXiv preprint arXiv:2507.18743},
  year={2024}
}
```

And consider citing relevant improvement papers:
- Multi-scale: "Pyramid Vision Transformer" (PVT)
- Cross-modal: "Cross-Modal Attention"
- Explainability: "Attention Rollout", "GradCAM for ViT"

---

## Questions or Issues?

Open an issue in the main repository or refer to:
- Main replication guide: `../REPLICATION_GUIDE.md`
- Quick start guide: `../QUICK_START.md`
