# Quick Start Guide for SAR-TEXT Replication

## Prerequisites Checklist

Before starting, ensure you have:
- [ ] NVIDIA GPU with 16GB+ VRAM (24GB recommended)
- [ ] 64GB+ system RAM
- [ ] 500GB+ free disk space
- [ ] Linux OS (Ubuntu 20.04+ recommended)
- [ ] CUDA 11.8+ installed
- [ ] Python 3.9+ installed

---

## Step 1: Environment Setup (15 minutes)

### Option A: Using Conda (Recommended)

```bash
# Create environment
conda create -n sar-text python=3.9 -y
conda activate sar-text

# Install PyTorch with CUDA
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# Install OpenCLIP and dependencies
pip install open-clip-torch==2.24.0
pip install clip-benchmark
pip install pandas pillow tqdm numpy
pip install matplotlib seaborn scikit-learn

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Option B: Using pip + venv

```bash
python3.9 -m venv sar-text-env
source sar-text-env/bin/activate

pip install --upgrade pip
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install open-clip-torch==2.24.0 clip-benchmark pandas pillow tqdm numpy matplotlib seaborn scikit-learn
```

---

## Step 2: Download Pretrained Models (30 minutes)

The models are hosted on Baidu NetDisk. You'll need to download them manually.

### SAR-CLIP
```bash
# Download link: https://pan.baidu.com/s/1jbbAswSlHEi4j-2oAckiJQ?pwd=1472
# Extraction code: 1472
mkdir -p checkpoints
# After download, move to:
# checkpoints/SAR-RS-CLIP.pt
```

### SAR-CoCa
```bash
# Download link: https://pan.baidu.com/s/1QqsCaQjBJWHGrWqQCIsMOQ?pwd=g4x3
# Extraction code: g4x3
# After download, move to:
# checkpoints/SAR-RS-CoCa.pt
```

### SAR-GPT
```bash
# Download link: https://pan.baidu.com/s/1fEOdJ_cQTmjto4oH6YAPew?pwd=aqjy
# Extraction code: aqjy
# After download, move to:
# checkpoints/SAR-GPT.pth
```

**Alternative**: If you cannot access Baidu NetDisk, you can:
1. Train from scratch (requires ~1 week on 4x A100s)
2. Request the authors to upload to Google Drive/Dropbox

---

## Step 3: Download Test Dataset (10 minutes)

### HRSID Test Images
```bash
# Download link: https://pan.baidu.com/s/1nYPPLu5KhZbF96czWcArvg?pwd=i4xf
# Extraction code: i4xf

# After download:
unrar x HRSID_JPG.rar
# Or: unzip HRSID_JPG.zip

# Verify structure
ls HRSID_JPG/  # Should show .jpg files
```

The CSV file `HRSID_test_caption.csv` is already included in this repository.

---

## Step 4: Run Baseline Evaluation (5 minutes)

### Test SAR-CLIP Retrieval

```bash
python SAR-CLIP-retrieval.py \
    --model-name ViT-L-14 \
    --retrieval-csv-path ./HRSID_test_caption.csv \
    --sarclip-path ./checkpoints/SAR-RS-CLIP.pt \
    --batch-size 64 \
    --workers 8
```

**Expected Output**:
```
retrieval-image2text-R@1 XX.XX
retrieval-image2text-R@5 XX.XX
retrieval-image2text-R@10 XX.XX
retrieval-text2image-R@1 XX.XX
retrieval-text2image-R@5 XX.XX
retrieval-text2image-R@10 XX.XX
retrieval-mean-recall XX.XX
```

**Troubleshooting**:
- If CUDA OOM: Reduce `--batch-size` to 32 or 16
- If slow: Increase `--workers` to match your CPU cores
- If file not found: Check paths in CSV match actual image locations

---

### Test SAR-CoCa Caption Generation

```bash
# First, create a test images folder
mkdir -p test_images
cp HRSID_JPG/*.jpg test_images/  # Copy a few test images

# Edit the script to set folder path
nano SAR-CoCa-generate-caption.py
# Change line 65: folder_path = "./test_images"
# Change line 11: pretrained="./checkpoints/SAR-RS-CoCa.pt"

# Run caption generation
python SAR-CoCa-generate-caption.py
```

**Expected Output**:
- Creates `SAR-CoCa-caption.csv` with generated captions
- Example: "A ship appears in open water."

---

## Step 5: Try Improvement Implementations (Optional)

### Multi-Scale SAR-CLIP

```bash
cd improvements/

# Test the multi-scale implementation
python multi_scale_sarclip.py
```

### Cross-Modal Fusion

```bash
# Note: Requires SAR-Optical paired dataset (not included)
python cross_modal_fusion.py
```

### Explainable Retrieval

```bash
python explainable_retrieval.py
```

---

## Step 6: Download Full Training Data (for replication)

For full replication, you need the complete SAR-TEXT dataset:

```bash
# Download link: https://pan.baidu.com/s/1cn3VZ0MIvvTaOkPAo_dBog?pwd=fw5a
# Extraction code: fw5a
# Size: ~50GB (compressed)

unzip SAR-TEXT-data.zip

# Expected structure:
# SAR-TEXT-data/
# ├── train/
# │   ├── images/
# │   └── captions.csv
# ├── val/
# │   ├── images/
# │   └── captions.csv
# └── test/
#     ├── images/
#     └── captions.csv
```

---

## Step 7: Train from Scratch (Optional, ~1 week)

### Train SAR-CLIP

```bash
# Clone OpenCLIP repository
git clone https://github.com/mlfoundations/open_clip.git
cd open_clip

# Install training dependencies
pip install -r requirements-training.txt

# Run training
python -m training.main \
    --save-frequency 1 \
    --train-data="../SAR-TEXT-data/train/captions.csv" \
    --val-data="../SAR-TEXT-data/val/captions.csv" \
    --csv-img-key filepath \
    --csv-caption-key caption \
    --warmup 2000 \
    --batch-size 256 \
    --lr 5e-4 \
    --wd 0.5 \
    --epochs 32 \
    --workers 8 \
    --model ViT-L-14 \
    --pretrained openai \
    --output ../checkpoints/sarclip_training/
```

**Training Time Estimates**:
- 4x A100 (40GB): ~5 days
- 8x V100 (32GB): ~7 days
- 1x RTX 3090: ~3 weeks

---

## Common Issues and Solutions

### Issue 1: CUDA Out of Memory
```bash
# Solution: Reduce batch size
--batch-size 32  # Instead of 64
# Or use gradient accumulation
--grad-accumulation-steps 2
```

### Issue 2: Baidu NetDisk Download Fails
```bash
# Solution 1: Use a download manager
# - baidudl (Python): pip install baidudl
# - aria2c (CLI): aria2c -x 16 -s 16 <url>

# Solution 2: Contact authors for alternative links
# Email: (check paper for contact)
```

### Issue 3: CSV Paths Don't Match Images
```bash
# Solution: Update paths in CSV
python << EOF
import pandas as pd
df = pd.read_csv('HRSID_test_caption.csv')
df['filepath'] = df['filepath'].apply(lambda x: x.replace('old_path', 'new_path'))
df.to_csv('HRSID_test_caption_fixed.csv', index=False)
EOF
```

### Issue 4: Slow Data Loading
```bash
# Solution: Increase number of workers
--workers 16  # Match your CPU cores

# Or use faster storage (SSD vs HDD)
```

---

## Verification Checklist

Before proceeding with research, verify:

- [ ] Environment installed correctly (torch.cuda.is_available() == True)
- [ ] Pretrained models downloaded (checkpoints/ folder)
- [ ] Test images accessible (HRSID_JPG/)
- [ ] SAR-CLIP retrieval runs without errors
- [ ] SAR-CoCa generates captions
- [ ] Baseline metrics match expected ranges

---

## Next Steps

Once you've completed the quick start:

1. **Read the full replication guide**: `REPLICATION_GUIDE.md`
2. **Identify a research gap** to focus on (see Section 2 in guide)
3. **Start with a quick win** (see Section 4 in guide)
4. **Implement and evaluate** your improvements
5. **Document results** and prepare for publication

---

## Resource Links

- **OpenCLIP Documentation**: https://github.com/mlfoundations/open_clip
- **TinyGPT-V**: https://github.com/DLYuanGod/TinyGPT-V
- **CLIP Benchmark**: https://github.com/LAION-AI/CLIP_benchmark
- **Original Paper**: https://arxiv.org/pdf/2507.18743

---

## Getting Help

If you encounter issues:

1. Check the troubleshooting section above
2. Review the full replication guide
3. Search GitHub issues in related repositories
4. Open an issue in this repository
5. Contact the original authors (email in paper)

---

## Estimated Time to Complete

- **Quick Start Only**: 1-2 hours
- **With Baseline Evaluation**: 3-4 hours
- **With Full Data Download**: 1 day
- **With Training from Scratch**: 1-2 weeks

Good luck with your research!
