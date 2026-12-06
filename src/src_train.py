import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import random
import argparse
from model.denoise_model import PULSARNet
from torch.utils.data import DataLoader, Subset
from utils.utils import *


# ====== Main ======
def main():
    parser = argparse.ArgumentParser(description="Train PULSAR-Net.")
    parser.add_argument("--npz", type=str, required=True, help="Path to the .npz file containing signals and labels.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=1, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Training learning rate.")
    parser.add_argument("--weight_decay", type=float, default=5e-2, help="AdamW weight decay.")
    parser.add_argument("--hidden_dim", type=int, default=32, help="Base channel width of the model.")
    parser.add_argument("--use_axial_attn", type=str, nargs="?", const="whd", default="none",
                        help="Axial self-attention in the bottleneck: axes among 'w', 'h', 'd' (e.g. 'whd', 'wd') or 'none'. "
                             "The flag without a value means 'whd'.")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--out-dir", type=str, default="./run", help="Directory to save the checkpoints and the log.")
    parser.add_argument("--tag", type=str, default="best_model", help="Name of the saved checkpoint and log.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed. If omitted, runs are not reproducible.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to initialize the weights from (fine-tuning).")
    parser.add_argument("--save-last", action="store_true", help="Also save the final-epoch weights as <tag>_last.pt.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Reproducibility: seed every RNG that affects initialization and data order
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f"Random seed: {args.seed}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # ======= Load Dataset =======
    signals, labels = load_data(args.npz)
    assert isinstance(labels, np.ndarray), "labels does not exist."
    N, H, W, D = signals.shape
    print(f"Loaded signals: {signals.shape}, labels: {labels.shape}, dtype={signals.dtype}/{labels.dtype}")

    # Normalize signals to [0, 1] by the maximum of the training data; the scale is stored in the checkpoint.
    scale = float(np.max(signals).astype(np.float32))
    if not np.isfinite(scale) or scale <= 0:
        scale = 9.0

    dataset = LidarJammingDataset(signals, labels, scale=scale)

    # ======= Train versus Val = 8:2 (fixed split) =======
    train_idx, val_idx = split_indices(N)
    train_set = Subset(dataset, train_idx.tolist())
    val_set = Subset(dataset, val_idx.tolist())
    print(f"Train size: {len(train_set)}, Val size: {len(val_set)}")

    # DataLoader
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=False,
    )

    # ======= Model & Optimizer & Loss =======
    model = PULSARNet(
        in_channels=1,
        num_classes=3,
        hidden_dim=args.hidden_dim,
        use_axial_attn=args.use_axial_attn,
    ).to(device)

    # Fine-tuning: initialize from an existing checkpoint
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device)
        state_dict = resume_ckpt["model"] if isinstance(resume_ckpt, dict) and "model" in resume_ckpt else resume_ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print("[Warn] Missing keys:", missing)
        if unexpected:
            print("[Warn] Unexpected keys:", unexpected)
        print(f"Initialized from checkpoint: {args.resume}")

    # Class weights: Background / Object / Jamming
    ce_loss, dice_loss = build_losses(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    best_score = -1.0
    best_path = os.path.join(args.out_dir, f"{args.tag}.pt")
    log_path = os.path.join(args.out_dir, f"{args.tag}_train_log.txt")

    # Record the run configuration
    with open(log_path, "w") as f:
        f.write(f"args: {vars(args)}\n")
        f.write(f"n_params: {sum(p.numel() for p in model.parameters())}\n")
        f.write(f"train_size: {len(train_set)}  val_size: {len(val_set)}  scale: {scale}\n")

    # ======= Training Loop =======
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, ce_loss, dice_loss)
        val_loss, metrics = validate(model, val_loader, device, ce_loss, dice_loss)
        scheduler.step()

        # Evaluation: Object/Attack Avg. IoU and mAP
        mean_iou = 0.5 * (metrics["obj_IoU"] + metrics["atk_IoU"])
        mean_ap = metrics["mAP"]
        t1 = time.time()
        peak_mem_gb = torch.cuda.max_memory_allocated(device) / 1024 ** 3 if torch.cuda.is_available() else 0.0

        line = (f"[Epoch {epoch:03d}] "
                f"Train Loss={train_loss:.4f}  Val Loss={val_loss:.4f}  "
                f"Object IoU={metrics['obj_IoU']:.4f}  Attack IoU={metrics['atk_IoU']:.4f}  "
                f"Object mAP={metrics['obj_mAP']:.4f}  Attack mAP={metrics['atk_mAP']:.4f}  mAP={mean_ap:.4f}  "
                f"time={t1 - t0:.1f}s  peak_mem={peak_mem_gb:.2f}GB")
        print(line)
        with open(log_path, "a") as f:
            f.write(line + "\n")

        # Save the Best
        if mean_iou > best_score:
            best_score = mean_iou
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_score": best_score,
                "args": vars(args),
                "scale": scale,
            }, best_path)
            print(f"Saved best to: {best_path} (mean IoU={best_score:.4f})")

    if args.save_last:
        last_path = os.path.join(args.out_dir, f"{args.tag}_last.pt")
        torch.save({
            "model": model.state_dict(),
            "epoch": args.epochs,
            "best_score": mean_iou,
            "args": vars(args),
            "scale": scale,
        }, last_path)
        print(f"Saved last to: {last_path}")

    print("Training finished.")
    print(f"Best mean IoU (Object/Attack) = {best_score:.4f}")
    print(f"Best model path: {best_path}")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()
