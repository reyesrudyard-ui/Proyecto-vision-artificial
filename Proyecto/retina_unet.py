"""U-Net con encoder ResNet34 para segmentacion de vasos retinianos (dataset FIVES).

Estructura esperada del dataset:
  <data_root>/train/Original/*.png      <data_root>/train/Ground truth/*.png
  <data_root>/test/Original/*.png       <data_root>/test/Ground truth/*.png

Pipeline: canal verde -> CLAHE -> resize -> augmentations -> U-Net -> BCE + Dice.
Metricas (por imagen, umbral 0.5): accuracy, precision, sensibilidad, Dice, IoU.
Las metricas de test se calculan a la resolucion original de la mascara.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


# ----------------------------------------------------------------------------- datos
def pair_files(orig_dir: Path, gt_dir: Path):
    """Empareja cada imagen original con su mascara por nombre (sin extension)."""
    gts = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    originals = {p.stem: p for p in orig_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    # Pares solo donde existen imagen y mascara; el resto se reporta y se descarta.
    for s in sorted(set(originals) - set(gts)):
        print(f"AVISO: {originals[s].name} no tiene mascara en {gt_dir}; se omite", flush=True)
    for s in sorted(set(gts) - set(originals)):
        print(f"AVISO: {gts[s].name} no tiene imagen en {orig_dir}; se omite", flush=True)
    pairs = [(originals[s], gts[s]) for s in sorted(set(originals) & set(gts))]
    if not pairs:
        raise FileNotFoundError(f"No se encontraron imagenes en {orig_dir}")
    return pairs


def preprocess_image(bgr: np.ndarray, size: int) -> np.ndarray:
    """Canal verde (mayor contraste de vasos) + CLAHE, redimensionado. Devuelve uint8 HxW."""
    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img[:, :, 1])


def read_mask(path: Path, shape=None) -> np.ndarray:
    """Lee mascara como binaria uint8 (0/1). Si shape=(h,w) se redimensiona a ese tamano."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"No se pudo leer {path}")
    if shape is not None and m.shape != tuple(shape):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return (m > 127).astype(np.uint8)


def augment(x: np.ndarray, y: np.ndarray):
    """Flips, rotacion 90 grados, rotacion pequena y jitter de brillo/contraste (solo imagen)."""
    if random.random() < 0.5:
        x, y = np.ascontiguousarray(x[:, ::-1]), np.ascontiguousarray(y[:, ::-1])
    if random.random() < 0.5:
        x, y = np.ascontiguousarray(x[::-1]), np.ascontiguousarray(y[::-1])
    k = random.randint(0, 3)
    x, y = np.ascontiguousarray(np.rot90(x, k)), np.ascontiguousarray(np.rot90(y, k))
    h, w = x.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-20, 20), 1.0)
    x = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    y = cv2.warpAffine(y, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a, b = random.uniform(0.8, 1.2), random.uniform(-20, 20)
    x = np.clip(x.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return x, y


class VesselDataset(Dataset):
    def __init__(self, pairs, size: int, train: bool = False):
        self.train = train
        self.x, self.y = [], []
        for o, g in pairs:
            bgr = cv2.imread(str(o), cv2.IMREAD_COLOR)
            if bgr is None:
                raise IOError(f"No se pudo leer {o}")
            self.x.append(preprocess_image(bgr, size))
            self.y.append(read_mask(g, (size, size)))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.train:
            x, y = augment(x, y)
        x3 = np.repeat(x[None].astype(np.float32) / 255.0, 3, axis=0)  # 1 canal -> 3 canales
        x3 = (x3 - MEAN) / STD
        return torch.from_numpy(x3), torch.from_numpy(y[None].astype(np.float32))


# ----------------------------------------------------------------------------- modelo
class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.block = ConvBlock(cout + cskip, cout)

    def forward(self, x, skip):
        return self.block(torch.cat([self.up(x), skip], dim=1))


class UNet(nn.Module):
    """U-Net clasico con encoder ResNet34 (salidas de /2, /4, /8, /16, /32)."""

    def __init__(self, resnet: nn.Module):
        super().__init__()
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.pool = resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = (
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4)
        self.up3 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up1 = UpBlock(128, 64, 64)
        self.up0 = UpBlock(64, 64, 32)
        self.head = nn.Sequential(nn.ConvTranspose2d(32, 16, 2, stride=2), nn.ReLU(inplace=True),
                                  nn.Conv2d(16, 1, 1))

    def forward(self, x):
        e0 = self.stem(x)               # /2,  64
        e1 = self.layer1(self.pool(e0))  # /4,  64
        e2 = self.layer2(e1)            # /8,  128
        e3 = self.layer3(e2)            # /16, 256
        e4 = self.layer4(e3)            # /32, 512
        d = self.up3(e4, e3)
        d = self.up2(d, e2)
        d = self.up1(d, e1)
        d = self.up0(d, e0)
        return self.head(d)             # logits, /1


def build_model(pretrained: bool, weights_path: str | None) -> UNet:
    if weights_path:
        r = torchvision.models.resnet34(weights=None)
        r.load_state_dict(torch.load(weights_path, map_location="cpu"))
    elif pretrained:
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
    else:
        r = torchvision.models.resnet34(weights=None)
    return UNet(r)


# ----------------------------------------------------------------------------- perdida y metricas
def seg_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return bce + dice.mean()


def binary_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = float(np.sum(pred & gt))
    tn = float(np.sum(~pred & ~gt))
    fp = float(np.sum(pred & ~gt))
    fn = float(np.sum(~pred & gt))
    total = tp + tn + fp + fn
    return {
        "accuracy": (tp + tn) / total,
        "precision": tp / (tp + fp) if tp + fp > 0 else 0.0,
        "sensitivity": tp / (tp + fn) if tp + fn > 0 else 0.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0,
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0,
    }


def mean_dict(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()
    loss_sum, rows = 0.0, []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        loss_sum += seg_loss(logits, y).item() * len(x)
        probs = torch.sigmoid(logits).cpu().numpy()[:, 0]
        gts = y.cpu().numpy()[:, 0]
        rows.extend(binary_metrics(p > 0.5, g) for p, g in zip(probs, gts))
    out = {"loss": loss_sum / len(loader.dataset)}
    out.update(mean_dict(rows))
    return out


# ----------------------------------------------------------------------------- figuras
def save_plots(history, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Perdida (BCE + Dice)")
    ax[0].set_xlabel("epoca")
    ax[0].legend()
    ax[1].plot(ep, [h["val_dice"] for h in history], label="val Dice")
    ax[1].plot(ep, [h["val_iou"] for h in history], label="val IoU")
    ax[1].set_title("Metricas de validacion")
    ax[1].set_xlabel("epoca")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)


def save_overlay(bgr_small, gt, pred, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(bgr_small[:, :, ::-1])
    ax[0].set_title("Original")
    ax[1].imshow(gt, cmap="gray")
    ax[1].set_title("Ground truth")
    ax[2].imshow(pred, cmap="gray")
    ax[2].set_title("Prediccion")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_test(model, test_pairs, device, size, out):
    if not test_pairs:
        raise ValueError("Conjunto de prueba vacio")
    # ---- test a resolucion original
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    model.eval()
    rows, n_overlay = [], 0
    cm = np.zeros((2, 2), dtype=np.int64)
    with torch.no_grad():
        for o, g in test_pairs:
            bgr = cv2.imread(str(o), cv2.IMREAD_COLOR)
            gt_full = read_mask(g, bgr.shape[:2])
            x = torch.from_numpy(
                ((np.repeat(preprocess_image(bgr, size)[None].astype(np.float32) / 255.0, 3, 0) - MEAN) / STD)
            )[None].to(device)
            prob = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
            prob_full = cv2.resize(prob, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
            pred_full = prob_full > 0.5
            gt = gt_full.astype(bool)
            cm += np.array([[np.count_nonzero(~gt & ~pred_full), np.count_nonzero(~gt & pred_full)],
                            [np.count_nonzero(gt & ~pred_full), np.count_nonzero(gt & pred_full)]], dtype=np.int64)
            m = binary_metrics(pred_full, gt_full)
            m["image"] = o.name
            rows.append(m)
            if n_overlay < 4:
                save_overlay(cv2.resize(bgr, (size, size)), gt_full, pred_full,
                             out / f"test_example_{n_overlay + 1}.png")
                n_overlay += 1
    keys = ["image", "accuracy", "precision", "sensitivity", "dice", "iou"]
    with open(out / "test_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    summary = {}
    for k in ["accuracy", "precision", "sensitivity", "dice", "iou"]:
        vals = [r[k] for r in rows]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    (out / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tn, fp, fn, tp = map(int, cm.ravel())
    pooled = {"accuracy": (tp + tn) / (tn + fp + fn + tp),
              "precision": tp / (tp + fp) if tp + fp else 0.0,
              "recall": tp / (tp + fn) if tp + fn else 0.0,
              "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0}
    result = {"matrix": cm.tolist(), "n_images": len(rows), "threshold": 0.5,
              "size": size, "metrics": pooled, "model_sha256": file_sha256(out / "best.pt")}
    (out / "confusion_matrix.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Matriz global (TN FP / FN TP):", cm, flush=True)
    print("TEST (media +- desv. por imagen):", flush=True)
    for k, v in summary.items():
        print(f"  {k:12s} {v['mean']:.4f} +- {v['std']:.4f}", flush=True)
    print(f"Resultados en {out.resolve()}", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True, help="Carpeta que contiene train/ y test/")
    ap.add_argument("--out", default="runs/unet_fives")
    ap.add_argument("--size", type=int, default=512, help="Lado de entrada; multiplo de 32")
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--n_val", type=int, default=75, help="Validacion sacada de train, sin solaparse")
    ap.add_argument("--n_test", type=int, default=125)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--pretrained", action="store_true", help="Pesos ImageNet de ResNet34 (descarga)")
    ap.add_argument("--weights", default=None, help="Ruta a state_dict de ResNet34 local")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_only", action="store_true", help="Evaluar best.pt sin entrenar")
    args = ap.parse_args()

    if args.size % 32:
        raise ValueError("--size debe ser multiplo de 32")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    use_amp = device.type == "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        split = json.loads((out / "split.json").read_text(encoding="utf-8"))
        size = int(split["args"]["size"])
        root = Path(args.data_root)
        pairs = pair_files(root / "test" / "Original", root / "test" / "Ground truth")
        by_name = {o.name: (o, g) for o, g in pairs}
        test_pairs = [by_name[name] for name in split["test"]]
        model = build_model(False, None).to(device)
        run_test(model, test_pairs, device, size, out)
        return

    # ---- split reproducible
    root = Path(args.data_root)
    train_all = pair_files(root / "train" / "Original", root / "train" / "Ground truth")
    test_all = pair_files(root / "test" / "Original", root / "test" / "Ground truth")
    rng = random.Random(args.seed)
    rng.shuffle(train_all)
    if args.n_train + args.n_val > len(train_all):
        raise ValueError(f"n_train + n_val = {args.n_train + args.n_val} supera las {len(train_all)} imagenes de train")
    train_pairs = train_all[:args.n_train]
    val_pairs = train_all[args.n_train:args.n_train + args.n_val]
    test_pairs = sorted(test_all)
    rng.shuffle(test_pairs)
    test_pairs = test_pairs[:min(args.n_test, len(test_pairs))]
    split = {"train": [p[0].name for p in train_pairs], "val": [p[0].name for p in val_pairs],
             "test": [p[0].name for p in test_pairs], "device": str(device), "args": vars(args)}
    (out / "split.json").write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Device={device} | train={len(train_pairs)} val={len(val_pairs)} test={len(test_pairs)}", flush=True)

    tr_ds = VesselDataset(train_pairs, args.size, train=True)
    va_ds = VesselDataset(val_pairs, args.size, train=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.bs, shuffle=True, num_workers=args.workers)
    va_loader = DataLoader(va_ds, batch_size=args.bs, shuffle=False, num_workers=args.workers)

    model = build_model(args.pretrained, args.weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history, best, bad = [], -1.0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tl, n = 0.0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(x)
            loss = seg_loss(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(x)
            n += len(x)
        sched.step()
        val = evaluate(model, va_loader, device, use_amp)
        row = {"epoch": ep, "train_loss": tl / n, "val_loss": val["loss"], "val_accuracy": val["accuracy"],
               "val_precision": val["precision"], "val_sensitivity": val["sensitivity"],
               "val_dice": val["dice"], "val_iou": val["iou"]}
        history.append(row)
        with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(history)
        print(f"ep {ep:03d} train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
              f"val_dice={row['val_dice']:.4f} val_iou={row['val_iou']:.4f}", flush=True)
        if row["val_dice"] > best:
            best, bad = row["val_dice"], 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping en la epoca {ep} (paciencia {args.patience}).", flush=True)
                break
    save_plots(history, out)

    run_test(model, test_pairs, device, args.size, out)


if __name__ == "__main__":
    main()
