# 3D Gaussian Splatting Pipeline

Automated pipeline: EXR/PNG images → 3D Gaussian Splatting model

---

## Local (với NVIDIA GPU)

```bash
python pipeline.py \
  --input images/env_light_00001 \
  --output output/env_light_00001 \
  --train-iterations 30000
```

---

## Google Colab (khuyến nghị)

### Setup
1. Upload folder `Gaussian Splatting` lên `MyDrive/` trong Google Drive
2. Mở https://colab.research.google.com
3. Upload `colab_pipeline.ipynb`
4. Runtime → Change runtime type → GPU
5. Run all cells

### Config
Sửa cell 9 để thay đổi:
```python
INPUT_DIR = "images/env_light_00001"    # Input images
OUTPUT_DIR = "output/env_light_00001"   # Output model
ITERATIONS = 30000                       # Training iterations
```

---

## Pipeline Flow

```
Input Images (EXR/PNG)
    ↓
Convert EXR → PNG (OpenImageIO)
    ↓
COLMAP Reconstruction
    ↓
Training (30k iterations)
    ↓
Output: 3D Gaussian Model
```

---

## Time Estimate (Colab T4)
- Setup: 10 min
- COLMAP: 2-5 min  
- Training: 45-90 min
- **Total: ~60-105 min**

---

## Output

```
output/env_light_00001/
├── point_cloud/
│   └── iteration_30000/
│       └── point_cloud.ply    # 3D Gaussians
├── cameras.json
└── cfg_args
```

