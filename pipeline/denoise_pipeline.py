import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import numpy as np
import torch
from model.denoise_model import PULSARNet, attn_config_from_state_dict
from utils.utils import load_data


class DenoisePipeline:
    """
    LiDAR Jamming Denoising Pipeline (PULSAR-Net):
      1) Load PULSARNet
      2) Predict Jamming Mask
      3) Mask out Input Data
    """
    def __init__(self, ckpt_path: str, device: str = None, strict: bool = True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Load Checkpoint
        ckpt = torch.load(ckpt_path, map_location=self.device)
        ckpt_args = ckpt.get("args", {}) or {}
        hidden_dim = ckpt_args.get("hidden_dim", 32)
        # The attention axes are read from the weights, since older checkpoints store use_axial_attn=True
        # for a model with W and D attention only.
        use_axial_attn = attn_config_from_state_dict(ckpt["model"])

        # Initialize Model and Load State
        self.model = PULSARNet(
            in_channels=1,
            num_classes=3,
            hidden_dim=hidden_dim,
            use_axial_attn=use_axial_attn,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model"], strict=strict)
        self.model.eval()
        self.attack_cls = 2

        # Normalization scale used during training (input / scale)
        ckpt_scale = ckpt.get("scale", None)
        self.scale = float(ckpt_scale) if ckpt_scale is not None else 9.0

    @torch.no_grad()
    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """x: raw signal (B, H, W, D). Returns logits (B, 3, H, W, D)."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input (B, H, W, D), got shape {tuple(x.shape)}")
        return self.model(x.float() / self.scale)

    @torch.no_grad()
    def predict_attack_mask(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(x)
        pred_cls = logits.argmax(dim=1)
        mask = (pred_cls == self.attack_cls)
        return mask

    @torch.no_grad()
    def denoise(self, x: torch.Tensor, inplace: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Zeros out the voxels predicted as jamming. Returns (denoised signal, jamming mask)."""
        mask = self.predict_attack_mask(x)
        out = x if inplace else x.clone()
        out[mask] = 0
        return out, mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Denoise LiDAR signals with PULSAR-Net.")
    parser.add_argument("--npz", type=str, required=True, help="Input .npz with 'signals' (N, H, W, D) and optionally 'labels'.")
    parser.add_argument("--ckpt", type=str, default="./checkpoints/pulsar_net.pt", help="Model checkpoint.")
    parser.add_argument("--out", type=str, default="denoised.npz", help="Output .npz with 'signals' and 'jamming_mask'.")
    parser.add_argument("--num-frames", type=int, default=None, help="Number of frames to process (default: all).")
    parser.add_argument("--device", type=str, default=None, help="Torch device, e.g. 'cuda:0' or 'cpu'.")
    parser.add_argument("--vis", type=str, default=None, help="Save a 3D visualization of the first frame to this path.")
    args = parser.parse_args()

    defender = DenoisePipeline(ckpt_path=args.ckpt, device=args.device)
    signals, labels = load_data(args.npz)
    if args.num_frames is not None:
        signals = signals[:args.num_frames]

    clean, masks = [], []
    for i in range(len(signals)):
        x = torch.from_numpy(signals[i]).float().unsqueeze(0).to(defender.device, non_blocking=True)
        clean_x, mask = defender.denoise(x)
        clean.append(clean_x.squeeze(0).cpu().numpy())
        masks.append(mask.squeeze(0).cpu().numpy())
    np.savez_compressed(args.out, signals=np.stack(clean), jamming_mask=np.stack(masks))
    print(f"Saved {len(clean)} denoised frames to {args.out}")

    if args.vis:
        from utils.plot_utils import save_3d_panels
        gt_mask = (labels[0] == 2) if isinstance(labels, np.ndarray) else np.zeros_like(masks[0])
        save_3d_panels(
            orig_data=signals[0],
            denoised_data=clean[0],
            gt_mask=gt_mask.astype(bool),
            pred_mask=masks[0].astype(bool),
            save_path=args.vis,
            scale=(1 / 10, 1 / 5, 3.0),
            quantile=0.999,
            max_points=None,
            s=0.2
        )
