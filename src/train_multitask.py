"""Multi-task U-Net on Carinthia-S (stage 2, step 2): mask + class from one shared ResNet-18 encoder.

  .venv/bin/python src/train_multitask.py --val-fold 1 --name mt_r18

smp.Unet(aux_params=...) adds a pooled linear head on the deepest encoder features; the loss is
BCE+Dice (mask) + lam * cross-entropy (class). Everything else matches train_seg.py / train_cls.py so the
three runs are comparable. Best epoch is picked by val macro Dice; the final-epoch tables are saved too.
Fold 0 (test) is never touched here.
Outputs go to runs/<name>/ : metrics.csv, best.pt, last.pt (final epoch),{best,final}_{seg,cls}_per_class.csv, {best,final}_confusion.csv, config.json, curves.png.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import make_loaders
from losses import LOSSES
from metrics import batch_counts, summarize
from metrics_cls import CLASSES, summarize_cls
from utils import seed_everything

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def evaluate(model, dl, seg_loss, lam, device):
    model.eval()
    rows, ys, ps, total, n = [], [], [], 0.0, 0
    for b in dl:
        x, m, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True), (b["label"] - 1).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            seg, cls = model(x)
        seg, cls = seg.float(), cls.float()
        total += (seg_loss(seg, m) + lam * F.cross_entropy(cls, y)).item() * len(x)
        n += len(x)
        rows += batch_counts(seg, m, b["label"], b["filename"])
        ys += (y + 1).tolist()
        ps += (cls.argmax(1) + 1).tolist()
    seg_table, macro = summarize(rows)
    cls_table, cm, sc = summarize_cls(ys, ps)
    return total / n, seg_table, macro, cls_table, cm, sc


def plot_curves(log, out):
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
    ax[0].plot(log.epoch, log.train_loss, label="train")
    ax[0].plot(log.epoch, log.val_loss, label="val")
    ax[0].set_title("total loss")
    ax[0].legend()
    for c in range(1, 6):
        ax[1].plot(log.epoch, log[f"dice_c{c}"], label=f"class {c}")
    ax[1].plot(log.epoch, log.macro_dice, "k--", label="macro")
    ax[1].set_title("val Dice per class")
    ax[1].legend(fontsize=7)
    for c in CLASSES:
        ax[2].plot(log.epoch, log[f"recall_c{c}"], label=f"class {c}")
    ax[2].set_title("val classification recall")
    ax[2].legend(fontsize=7)
    ax[3].plot(log.epoch, log.bal_acc, label="balanced acc")
    ax[3].plot(log.epoch, log.macro_f1, label="macro-F1")
    ax[3].plot(log.epoch, log.fp_rate_c6, label="class 6 mask FP rate")
    ax[3].set_title("classification / class 6")
    ax[3].legend(fontsize=7)
    for a in ax:
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=list(LOSSES), default="bce_dice")
    ap.add_argument("--lam", type=float, default=0.5, help="weight of the classification cross-entropy")
    ap.add_argument("--encoder", default="resnet18")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--final", action="store_true", help="train on all of folds 1-3 with no validation; saves last.pt only")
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

    train_dl, val_dl = make_loaders(val_fold=None if args.final else args.val_fold, batch_size=args.batch_size, num_workers=args.workers, seed=args.seed)
    model = smp.Unet(args.encoder, encoder_weights="imagenet", in_channels=3, classes=1,
                     aux_params=dict(classes=6, dropout=0.2)).to(device)
    seg_loss = LOSSES[args.loss]()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    log, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tl, n = 0.0, 0
        for b in train_dl:
            x, m, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True), (b["label"] - 1).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                seg, cls = model(x)
            loss = seg_loss(seg.float(), m) + args.lam * F.cross_entropy(cls.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(x)
            n += len(x)
        sched.step()

        if args.final:      # no validation fold: log the training loss only
            log.append({"epoch": epoch, "train_loss": tl / n, "lr": sched.get_last_lr()[0], "sec": time.time() - t0})
            pd.DataFrame(log).to_csv(out / "metrics.csv", index=False)
            print(f"ep {epoch:02d} loss {tl / n:.4f} {log[-1]['sec']:.0f}s", flush=True)
            continue

        vl, seg_t, macro, cls_t, cm, sc = evaluate(model, val_dl, seg_loss, args.lam, device)
        row = {"epoch": epoch, "train_loss": tl / n, "val_loss": vl, "macro_dice": macro, **sc,
               "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        for c in seg_t.index:
            if c == 6:
                row["fp_rate_c6"] = seg_t.loc[c, "fp_rate"]
            else:
                row[f"dice_c{c}"] = seg_t.loc[c, "dice"]
        for c in CLASSES:
            row[f"recall_c{c}"] = cls_t.loc[c, "recall"]
        log.append(row)
        pd.DataFrame(log).to_csv(out / "metrics.csv", index=False)
        flag = ""
        if macro > best:
            best = macro
            torch.save(model.state_dict(), out / "best.pt")
            seg_t.to_csv(out / "best_seg_per_class.csv")
            cls_t.to_csv(out / "best_cls_per_class.csv")
            cm.to_csv(out / "best_confusion.csv")
            flag = "  *best*"
        seg_t.to_csv(out / "final_seg_per_class.csv")
        cls_t.to_csv(out / "final_cls_per_class.csv")
        cm.to_csv(out / "final_confusion.csv")
        print(f"ep {epoch:02d} loss {tl / n:.4f}/{vl:.4f} macroDice {macro:.4f} "
              + " ".join(f"c{c}={row[f'dice_c{c}']:.3f}" for c in range(1, 6))
              + f" | balAcc {sc['bal_acc']:.4f} macroF1 {sc['macro_f1']:.4f} acc {sc['acc']:.4f} fp6={row['fp_rate_c6']:.2f} {row['sec']:.0f}s{flag}", flush=True)

    torch.save(model.state_dict(), out / "last.pt")
    if args.final:
        return
    plot_curves(pd.DataFrame(log), out / "curves.png")
    print("\nfinal-epoch segmentation table:\n" + seg_t.round(3).to_string())
    print("\nfinal-epoch classification table:\n" + cls_t.round(3).to_string())
    print("\nfinal-epoch confusion (rows = true):\n" + cm.to_string())


if __name__ == "__main__":
    main()
