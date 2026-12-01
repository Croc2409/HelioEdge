"""Training loop and CLI entrypoint for EdgeAttNet solar filament segmentation."""

import argparse
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from .dataset import MAGFiLODataset, build_image_lookup, grouped_photo_split
from .losses import BCEDiceLoss
from .metrics import evaluate_edgeattnet, find_best_mask_threshold
from .models import EdgeAttNet


def train_edgeattnet(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: BCEDiceLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    device: torch.device,
    epochs: int = 50,
    patience: int = 10,
    checkpoint_path: str = "best_edgeattnet.pth",
) -> Tuple[torch.nn.Module, Dict[str, List[float]]]:
    """Train EdgeAttNet with ReduceLROnPlateau scheduling and early stopping."""
    best_val_loss = float("inf")
    no_improve = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_bce": [],
        "train_dice": [],
        "val_bce": [],
        "val_dice": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = tr_bce = tr_dice = 0.0
        tr_n = 0
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss, bce_l, dice_l = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            tr_loss += loss.item() * bs
            tr_bce += bce_l.item() * bs
            tr_dice += dice_l.item() * bs
            tr_n += bs

        model.eval()
        va_loss = va_bce = va_dice = 0.0
        va_n = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                logits = model(images)
                loss, bce_l, dice_l = criterion(logits, masks)
                bs = images.size(0)
                va_loss += loss.item() * bs
                va_bce += bce_l.item() * bs
                va_dice += dice_l.item() * bs
                va_n += bs

        train_loss, val_loss = tr_loss / tr_n, va_loss / va_n
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_bce"].append(tr_bce / tr_n)
        history["train_dice"].append(tr_dice / tr_n)
        history["val_bce"].append(va_bce / va_n)
        history["val_dice"].append(va_dice / va_n)

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{epochs} | Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f} | LR: {lr:.1e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "history": history,
                },
                checkpoint_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping triggered.")
                break

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate EdgeAttNet on MAGFiLO.")
    parser.add_argument("--json-path", default="dataverse_files/magfilo_2024_v1.0.json")
    parser.add_argument("--preprocessed-root", default="dataverse_files/processed-H-alpha")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=3.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--checkpoint-path", default="outputs/best_edgeattnet.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lookup = build_image_lookup(args.preprocessed_root)
    dataset = MAGFiLODataset(args.json_path, lookup, img_size=args.img_size)
    train_ds, val_ds, test_ds = grouped_photo_split(dataset)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = EdgeAttNet().to(device)
    pos_w = torch.tensor([args.pos_weight], device=device)
    criterion = BCEDiceLoss(pos_weight=pos_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    model, _ = train_edgeattnet(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device, epochs=args.epochs, patience=args.patience, checkpoint_path=args.checkpoint_path,
    )
    best_thr, _ = find_best_mask_threshold(model, val_loader, device)
    metrics = evaluate_edgeattnet(model, test_loader, device, mask_threshold=best_thr)
    print("Test metrics:", {k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
