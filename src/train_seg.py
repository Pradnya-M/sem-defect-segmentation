"""Train a U-Net on Carinthia-S masks (stage 1).

  .venv/bin/python src/train_seg.py --loss bce_dice --val-fold 1 --name unet_r18_bcedice
  .venv/bin/python src/train_seg.py --loss bce_focal_tversky --val-fold 1 --name unet_r18_bceft

Selects the best epoch by macro Dice over classes 1-5 on the validation fold. Fold 0 (test) is never touched here.
Outputs go to runs/<name>/ : metrics.csv, best.pt, best_per_class.csv, config.json, curves.png.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import make_loaders
from losses import LOSSES
from metrics import batch_counts, summarize

ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, dl, loss_fn, device):
    model.eval()
    rows, total, n = [], 0.0, 0
    for b in dl:
        x, m = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        logits = logits.float()
        total += loss_fn(logits, m).item() * len(x)
        n += len(x)
        rows += batch_counts(logits, m, b["label"], b["filename"])
    table, macro = summarize(rows)
    return total / n, table, macro


def plot_curves(log, out):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ax[0].plot(log.epoch, log.train_loss, label="train")
    ax[0].plot(log.epoch, log.val_loss, label="val")
    ax[0].set_title("loss")
    ax[0].legend()
    for c in range(1, 6):
        if f"dice_c{c}" in log:
            ax[1].plot(log.epoch, log[f"dice_c{c}"], label=f"class {c}")
    ax[1].plot(log.epoch, log.macro_dice, "k--", label="macro")
    ax[1].set_title("val Dice per class")
    ax[1].legend(fontsize=7)
    ax[2].plot(log.epoch, log.fp_rate_c6)
    ax[2].set_title("class 6 false-positive rate")
    for a in ax:
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=list(LOSSES), default="bce_dice")
    ap.add_argument("--encoder", default="resnet18")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    seed_everything(args.seed)
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    device = "cuda"

    train_dl, val_dl = make_loaders(val_fold=args.val_fold, batch_size=args.batch_size, num_workers=args.workers, seed=args.seed)
    model = smp.Unet(args.encoder, encoder_weights="imagenet", in_channels=3, classes=1).to(device)
    loss_fn = LOSSES[args.loss]()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    log, best, best_table = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tl, n = 0.0, 0
        for b in train_dl:
            x, m = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = loss_fn(logits.float(), m)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(x)
            n += len(x)
        sched.step()

        vl, table, macro = evaluate(model, val_dl, loss_fn, device)
        row = {"epoch": epoch, "train_loss": tl / n, "val_loss": vl, "macro_dice": macro, "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        for c in table.index:
            if c == 6:
                row["fp_rate_c6"] = table.loc[c, "fp_rate"]
            else:
                row[f"dice_c{c}"] = table.loc[c, "dice"]
        log.append(row)
        pd.DataFrame(log).to_csv(out / "metrics.csv", index=False)
        flag = ""
        if macro > best:
            best, best_table = macro, table
            torch.save(model.state_dict(), out / "best.pt")
            table.to_csv(out / "best_per_class.csv")
            flag = "  *best*"
        print(f"ep {epoch:02d} loss {tl / n:.4f}/{vl:.4f} macroDice {macro:.4f} "
              f"dice " + " ".join(f"c{c}={row.get(f'dice_c{c}', float('nan')):.3f}" for c in range(1, 6))
              + f" fp6={row.get('fp_rate_c6', float('nan')):.2f} {row['sec']:.0f}s{flag}", flush=True)

    plot_curves(pd.DataFrame(log), out / "curves.png")
    print("\nbest epoch per-class table:\n" + best_table.round(3).to_string())


if __name__ == "__main__":
    main()
