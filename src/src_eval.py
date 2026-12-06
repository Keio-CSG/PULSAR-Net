import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
from model.denoise_model import PULSARNet, attn_config_from_state_dict
from torch.utils.data import DataLoader, Subset
from utils.utils import *


def main():
    parser = argparse.ArgumentParser(description="Evaluate a PULSAR-Net checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to the checkpoint.")
    parser.add_argument("--npz", type=str, required=True, help="Path to the .npz file containing signals and labels.")
    parser.add_argument("--split", type=str, default="val", choices=["val", "all"],
                        help="'val': the validation split used in training (fixed 8:2 split); 'all': every frame of the file.")
    parser.add_argument("--batch_size", type=int, default=1, help="Evaluation batch size.")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader worker processes.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # ====== Load checkpoint ======
    assert os.path.isfile(args.ckpt), f"Checkpoint not found: {args.ckpt}"
    ckpt = torch.load(args.ckpt, map_location=device)
    saved = ckpt.get("args", {}) or {}
    scale = float(ckpt.get("scale", 9.0))

    # ====== Dataset & DataLoader ======
    signals, labels = load_data(args.npz)
    assert isinstance(labels, np.ndarray), "labels does not exist."
    dataset = LidarJammingDataset(signals, labels, scale=scale)
    if args.split == "val":
        _, val_idx = split_indices(len(dataset))
        dataset = Subset(dataset, val_idx.tolist())
    loader = DataLoader(
        dataset,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=False,
    )
    print(f"Eval size: {len(dataset)} ({args.split})")

    # ====== Model ======
    model = PULSARNet(
        in_channels=1,
        num_classes=3,
        hidden_dim=saved.get("hidden_dim", 32),
        use_axial_attn=attn_config_from_state_dict(ckpt["model"]),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # ====== Evaluate ======
    ce_loss, dice_loss = build_losses(device)
    val_loss, metrics = validate(model, loader, device, ce_loss, dice_loss)
    mean_iou = 0.5 * (metrics["obj_IoU"] + metrics["atk_IoU"])

    print("\n=========== Evaluation ===========")
    if "epoch" in ckpt:
        print(f"Checkpoint epoch: {ckpt['epoch']}")
    if "best_score" in ckpt:
        print(f"Checkpoint best mean IoU: {ckpt['best_score']:.4f}")
    print(f"Loss          : {val_loss:.4f}")
    print(f"Object IoU    : {metrics['obj_IoU']:.4f}")
    print(f"Attack IoU    : {metrics['atk_IoU']:.4f}")
    print(f"Object mAP    : {metrics['obj_mAP']:.4f}")
    print(f"Attack mAP    : {metrics['atk_mAP']:.4f}")
    print(f"mAP (overall) : {metrics['mAP']:.4f}")
    print(f"mean IoU (O/A): {mean_iou:.4f}")
    print("==================================\n")


if __name__ == "__main__":
    main()
