<h1 align="center">PULSAR-Net</h1>

<p align="center"><b>Neural Reconstruction of LiDAR Point Clouds under Jamming Attacks<br>via Full-Waveform Representation and Simultaneous Laser Sensing</b></p>

<p align="center">
Ryo Yoshida, Takami Sato, Wenlun Zhang, Yuki Hayakawa, Shota Nagai, Kentaro Yoshioka<br>
Keio University &nbsp;·&nbsp; NeurIPS 2026
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2604.00371"><img src="https://img.shields.io/badge/arXiv-2604.00371-b31b1b.svg" alt="arXiv"></a>
  <a href="https://keio-csg.github.io/PULSAR_Net_project_page/"><img src="https://img.shields.io/badge/Project-Page-4b8bbe.svg" alt="Project Page"></a>
  <a href="https://www.youtube.com/watch?v=NEBLLA7JcmY"><img src="https://img.shields.io/badge/Video-YouTube-red.svg" alt="Video"></a>
</p>

<p align="center"><img src="docs/demo.gif" alt="PULSAR-Net on a real LiDAR under a jamming attack" width="640"></p>

![Teaser](https://keio-csg.github.io/PULSAR_Net_project_page/static/images/fig1_teaser.png)

Jamming attacks inject high-frequency laser pulses that hide the legitimate returns of a LiDAR. The point cloud becomes random, but the legitimate echo is still present in the full waveform. PULSAR-Net labels every sample of the full waveform as **background**, **legitimate return** or **jamming pulse**; zeroing the jamming pulses and running peak detection on the cleaned waveform recovers the point cloud.

This repository contains the PULSAR-Net model and the scripts to train it, evaluate it and denoise full-waveform frames with it.

## Setup

Create an environment (Python 3.10 or later):
```bash
conda create -n pulsarnet python=3.10
conda activate pulsarnet
```

Install PyTorch (>= 2.0) for your CUDA version following [pytorch.org](https://pytorch.org/get-started/locally/), and then:
```bash
pip install -r requirements.txt
```

## Data

### Format

Training, evaluation and inference read one `.npz` file with the following keys:

| Key       | Shape          | dtype | Description                                      |
|-----------|----------------|-------|--------------------------------------------------|
| `signals` | `(N, H, W, D)` | float | Full-waveform histograms (elevation, azimuth, time) |
| `labels`  | `(N, H, W, D)` | uint8 | Per-sample labels: 0 = background, 1 = object, 2 = jamming |

`labels` is only needed for training and evaluation. The model is designed for `H = 32`, `W = 1800` (360° azimuth, circular padding), `D = 800` time bins, and adapts to other sizes.

### Download

- Synthetic jamming datasets (nuScenes-J, KITTI-J): [download link](#) *(coming soon)*

## Pretrained Model

| Model | Training data | Axial attention | Download |
|-------|---------------|-----------------|----------|
| PULSAR-Net | nuScenes-J | W, H, D | [download link](#) *(coming soon)* |

Place the checkpoint at `checkpoints/pulsar_net.pt`. A checkpoint stores the model configuration and the normalization scale, so no other settings are needed at inference.

## Training

```bash
python src/src_train.py \
    --npz /path/to/train.npz \
    --epochs 50 \
    --use_axial_attn whd \
    --seed 0 \
    --out-dir ./run --tag pulsar_net
```

| Argument           | Default      | Description |
|--------------------|--------------|-------------|
| `--npz`            | required     | `.npz` file with `signals` and `labels` |
| `--epochs`         | 50           | Number of epochs |
| `--batch_size`     | 1            | Batch size |
| `--lr`             | 3e-4         | Learning rate (AdamW, cosine schedule) |
| `--weight_decay`   | 5e-2         | AdamW weight decay |
| `--hidden_dim`     | 32           | Base channel width |
| `--use_axial_attn` | `none`       | Axial attention axes in the bottleneck (`whd`, `wd`, ...). The flag without a value means `whd` |
| `--seed`           | none         | Random seed for reproducible runs |
| `--resume`         | none         | Checkpoint to initialize the weights from (fine-tuning) |
| `--save-last`      | off          | Also save the final-epoch weights as `<tag>_last.pt` |
| `--workers`        | 2            | DataLoader worker processes |
| `--out-dir`, `--tag` | `./run`, `best_model` | Output directory and name of the checkpoint and log |

The frames are split 80/20 into training and validation with a fixed seed. The input is divided by the maximum of the training data, and this scale is saved in the checkpoint. The loss is weighted cross entropy (background / object / jamming = 1 / 3 / 6) plus 0.5 × Dice loss on the object and jamming classes. The checkpoint with the best mean IoU over the object and jamming classes is kept, and the training log is written to `<out-dir>/<tag>_train_log.txt`.

## Evaluation

Evaluate a checkpoint on the validation split of the training file (`--split val`) or on every frame of a file (`--split all`):

```bash
python src/src_eval.py \
    --ckpt checkpoints/pulsar_net.pt \
    --npz /path/to/test.npz --split all
```

The script reports the IoU and the average precision of the object and jamming classes.

## Inference

Denoise the frames of an `.npz` file from the command line:

```bash
python pipeline/denoise_pipeline.py \
    --npz /path/to/signals.npz \
    --ckpt checkpoints/pulsar_net.pt \
    --out denoised.npz --vis vis/frame0.png
```

The output contains the denoised `signals` and the predicted `jamming_mask`. `--vis` saves a 3D view of the first frame (input, denoised signal, ground-truth and predicted jamming masks).

Or from Python:

```python
import torch
from pipeline.denoise_pipeline import DenoisePipeline

pipeline = DenoisePipeline(ckpt_path="checkpoints/pulsar_net.pt")
x = torch.from_numpy(signal).float().unsqueeze(0).to(pipeline.device)  # raw signal (1, H, W, D)
clean_x, jamming_mask = pipeline.denoise(x)
```

The pipeline normalizes the raw input with the scale stored in the checkpoint.

## Repository Structure

```
PULSAR-Net/
├── model/
│   └── denoise_model.py      # PULSAR-Net architecture
├── pipeline/
│   └── denoise_pipeline.py   # Inference pipeline and command-line denoising
├── src/
│   ├── src_train.py          # Training
│   └── src_eval.py           # Evaluation
└── utils/
    ├── utils.py              # Dataset, losses, metrics, train/val loops
    └── plot_utils.py         # 3D visualization
```

## Architecture

PULSAR-Net is a 3D U-Net style encoder-decoder:

- **Depthwise-separable 3D convolutions** for efficiency
- **Circular padding on the azimuth axis** for the wrap-around of 360° scans
- **Anisotropic downsampling** that keeps the elevation resolution (H) and compresses azimuth and range
- **Axial self-attention** in the bottleneck along the azimuth (W), elevation (H) and time (D) axes

```
Input  (B, H, W, D)
  └─ Stem (stride 1×5×8)
      └─ Encoder: enc0 → down1 → enc1 → down2 → enc2 → down3
          └─ Bottleneck + axial attention (W, H, D)
              └─ Decoder: dec3 → dec2 → dec1
                  └─ Head (upsample 1×5×8 + 1×1×1 conv)
Output (B, 3, H, W, D)
```

## Citation

Please cite PULSAR-Net as follows:
```bibtex
@inproceedings{yoshida2026pulsarnet,
    author    = {Yoshida, Ryo and Sato, Takami and Zhang, Wenlun and Hayakawa, Yuki and Nagai, Shota and Yoshioka, Kentaro},
    title     = {Neural Reconstruction of {LiDAR} Point Clouds under Jamming Attacks via Full-Waveform Representation and Simultaneous Laser Sensing},
    booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    year      = {2026}
}
```
