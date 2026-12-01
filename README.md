# PlosOne
# PM2.5 Forecasting with Wrapped Loss & Neural Networks (1h–64h)

Code implementation for **"Enhancing PM2.5 prediction by mitigating annual data drift using wrapped loss and neural networks"** (*PLOS ONE*, 2025).  
- **Paper:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0314327
- **Forecast Horizons:** `1h` to `64h` ahead

## Model Legend

| Model | Type | Wrapped Loss (`W`) | Key Idea |
| :--- | :--- | :---: | :--- |
| `LSTM` | Baseline LSTM | No | Standard sequence model |
| `WLSTM` | Wrapped Loss LSTM | Yes | Mitigates annual data drift via wrapped loss |
| `BILSTM` | Bidirectional LSTM | No | Processes sequences in both forward and backward directions |
| `WBILSTM` | Wrapped Loss BiLSTM | Yes | Bidirectional LSTM trained with wrapped loss |
| `LSTM-AT` | Attention LSTM | No | Adds attention weighting over sequence steps |
| `WLSTM-AT` | Wrapped Loss Attention LSTM | Yes | Attention LSTM trained with wrapped loss |
| `FLC` | Front-Loaded Connection | No | Heavy per-year representation learning before concatenation |
| `WFLC` | Wrapped Loss FLC | Yes | Front-loaded multi-year architecture with wrapped loss |
| `BLC` | Back-Loaded Connection | No | Back-loaded multi-year connection architecture |
| `WBLC` | Wrapped Loss BLC | Yes | Back-loaded multi-year architecture with wrapped loss |

## Repository Structure

Update the paths below to match your actual files:

```text
.
├── data/                  # Input datasets (place preprocessed CSV/Parquet files here)
├── models/                # Model definitions & horizon scripts (1h to 64h)
│   ├── 1h/
│   ├── ...
│   └── 64h/
├── results/               # Saved predictions, checkpoints, and metrics (e.g., RMSE)
├── requirements.txt
└── README.md
```

## Hardware & GPU Environment

All models across the `1h`–`64h` forecast horizons were trained and evaluated using **GPU acceleration**.

- **GPU:** `<e.g., NVIDIA GeForce RTX 3090 / Tesla V100 / A100 (24 GB VRAM)>`
- **CUDA / cuDNN:** `<e.g., CUDA 11.8 / cuDNN 8.6>`
- **Framework:** `<e.g., TensorFlow 2.x / PyTorch 2.x>`

> **Note:** Running all 10 architectures across all 64 hourly horizons (`640` total runs) is compute-intensive. A CUDA-enabled GPU is strongly recommended, though individual horizons (such as `1h`) can be tested on CPU for debugging.

## Installation

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
```

Verify that your deep learning framework detects the GPU before launching full multi-horizon runs:

```bash
# For TensorFlow
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# For PyTorch
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Usage

### Run a Single Model & Horizon
```bash
# Example: run WFLC for a 24-hour horizon
python <path_to_script> --model WFLC --horizon 24
```

### Run Across Horizons (`1h`–`64h`)
```bash
for h in $(seq 1 64); do
  python <path_to_script> --model WFLC --horizon "${h}h"
done
```

## Citation

If you use this code or reference the methodology, please cite:

```bibtex
@article{hossen2025enhancing,
  title={Enhancing PM2.5 prediction by mitigating annual data drift using wrapped loss and neural networks},
  author={Hossen, Md Khalid and Lasko, Kristofer and Peng, Yan-Tsung and Chen, Meng Chang},
  journal={PLOS ONE},
  volume={20},
  number={2},
  pages={e0314327},
  year={2025},
  doi={10.1371/journal.pone.0314327}
}
```
