"""Classifier-only baseline on Carinthia-S (stage 2, step 1): ResNet-18 encoder + pooled linear head, no mask loss.

  .venv/bin/python src/train_cls.py --val-fold 1 --name cls_r18

Same encoder, folds, sampler and augmentation as the segmentation runs, so the later multi-task model can be
compared against this. Best epoch is picked by val macro-F1; the final-epoch tables are saved too because the
best epoch is noisy (classes 2 and 5 have 1-2 val images). Fold 0 (test) is never touched here.
Outputs go to runs/<name>/ : metrics.csv, best.pt, {best,final}_per_class.csv, {best,final}_confusion.csv, config.json, curves.png.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import make_loaders
from metrics_cls import CLASSES, summarize_cls
from utils import seed_everything

ROOT = Path(__file__).resolve().parents[1]


class EncoderClassifier(nn.Module):
    def __init__(self, encoder="resnet18", n_classes=6, dropout=0.2):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(encoder, in_channels=3, depth=5, weights="imagenet")
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(self.encoder.out_channels[-1], n_classes))

    def forward(self, x):
        return self.head(self.encoder(x)[-1])


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    ys, ps, total, n = [], [], 0.0, 0
    for b in dl:
        x, y = b["image"].to(device, non_blocking=True), (b["label"] - 1).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        logits = logits.float()
        total += F.cross_entropy(logits, y).item() * len(x)
        n += len(x)
        ys += (y + 1).tolist()
        ps += (logits.argmax(1) + 1).tolist()
    table, cm, scalars = summarize_cls(ys, ps)
    return total / n, table, cm, scalars


def plot_curves(log, out):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ax[0].plot(log.epoch, log.train_loss, label="train")
    ax[0].plot(log.epoch, log.val_loss, label="val")
    ax[0].set_title("cross-entropy")
    ax[0].legend()
    for c in CLASSES:
        ax[1].plot(log.epoch, log[f"recall_c{c}"], label=f"class {c}")
    ax[1].set_title("val recall per class")
    ax[1].legend(fontsize=7)
    ax[2].plot(log.epoch, log.macro_f1, label="macro-F1")
    ax[2].plot(log.epoch, log.bal_acc, label="balanced acc")
    ax[2].set_title("val macro-F1 / balanced accuracy")
    ax[2].legend()
    for a in ax:
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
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
    model = EncoderClassifier(args.encoder).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    log, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tl, n = 0.0, 0
        for b in train_dl:
            x, y = b["image"].to(device, non_blocking=True), (b["label"] - 1).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(x)
            n += len(x)
        sched.step()

        vl, table, cm, sc = evaluate(model, val_dl, device)
        row = {"epoch": epoch, "train_loss": tl / n, "val_loss": vl, **sc, "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        for c in CLASSES:
            row[f"recall_c{c}"] = table.loc[c, "recall"]
        log.append(row)
        pd.DataFrame(log).to_csv(out / "metrics.csv", index=False)
        flag = ""
        if sc["macro_f1"] > best:
            best = sc["macro_f1"]
            torch.save(model.state_dict(), out / "best.pt")
            table.to_csv(out / "best_per_class.csv")
            cm.to_csv(out / "best_confusion.csv")
            flag = "  *best*"
        table.to_csv(out / "final_per_class.csv")
        cm.to_csv(out / "final_confusion.csv")
        print(f"ep {epoch:02d} loss {tl / n:.4f}/{vl:.4f} macroF1 {sc['macro_f1']:.4f} balAcc {sc['bal_acc']:.4f} "
              f"recall " + " ".join(f"c{c}={row[f'recall_c{c}']:.2f}" for c in CLASSES) + f" {row['sec']:.0f}s{flag}", flush=True)

    plot_curves(pd.DataFrame(log), out / "curves.png")
    print("\nfinal-epoch per-class table:\n" + table.round(3).to_string())
    print("\nfinal-epoch confusion (rows = true):\n" + cm.to_string())


if __name__ == "__main__":
    main()
