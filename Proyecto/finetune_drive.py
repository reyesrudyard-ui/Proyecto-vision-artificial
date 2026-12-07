
"""Fine-tuning del U-Net entrenado con FIVES (best.pt) sobre DRIVE.

Este script NO modifica retina_unet.py: importa de ahi el modelo, el preprocesado,
la perdida y las metricas, para que el entrenamiento con FIVES siga igual.

Datos de DRIVE que usa:
  <data_root>/training/images/NN_training.tif   imagen
  <data_root>/training/1st_manual/NN_manual1.gif  etiqueta de vasos (la que se entrena)
  <data_root>/training/mask/NN_training_mask.gif  area de la retina (FOV), solo para metricas

<data_root> es la carpeta DRIVE. Su carpeta test no trae etiquetas de vasos,
asi que no se usa para medir. Las 20 imagenes de training se dividen en
n_train (entrenamiento) y n_val (validacion), sin solaparse.

Pasos:
  1) Evalua el best.pt de FIVES tal cual sobre la validacion (linea base).
  2) Congela el encoder ResNet34 las primeras --freeze_epochs epocas.
  3) Descongela el encoder con tasa --enc_lr; el decoder usa --lr.
  4) Paro temprano por Dice de validacion dentro del FOV.
  5) Metricas finales a resolucion original, solo dentro del FOV.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import retina_unet as base


# ----------------------------------------------------------------------------- datos
def read_gif_binary(path: Path, shape) -> np.ndarray:
    """Lee GIF de DRIVE con PIL, binario uint8 0/1, redimensionado al tamano (h, w) con vecino mas cercano."""
    arr = np.array(Image.open(path).convert("L"))
    if arr.shape != tuple(shape):
        arr = cv2.resize(arr, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (arr > 127).astype(np.uint8)


def drive_pairs(root: Path):
    """Devuelve lista de (imagen, etiqueta_vasos, fov) ordenada por numero de paciente."""
    img_dir = root / "training" / "images"
    items = []
    for p in sorted(img_dir.glob("*_training.tif")):
        num = p.name.split("_")[0]
        lab = root / "training" / "1st_manual" / f"{num}_manual1.gif"
        fov = root / "training" / "mask" / f"{num}_training_mask.gif"
        if not lab.exists() or not fov.exists():
            raise FileNotFoundError(f"Falta etiqueta o FOV para {p.name}")
        items.append((p, lab, fov))
    if not items:
        raise FileNotFoundError(f"No hay imagenes en {img_dir}")
    return items


class DriveDataset(Dataset):
    def __init__(self, items, size: int, train: bool = False):
        self.train = train
        self.x, self.y, self.fov = [], [], []
        for img, lab, fov in items:
            bgr = cv2.imread(str(img), cv2.IMREAD_COLOR)
            if bgr is None:
                raise IOError(f"No se pudo leer {img}")
            self.x.append(base.preprocess_image(bgr, size))
            self.y.append(read_gif_binary(lab, (size, size)))
            self.fov.append(read_gif_binary(fov, (size, size)))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.train:
            x, y = base.augment(x, y)
        x3 = np.repeat(x[None].astype(np.float32) / 255.0, 3, axis=0)
        x3 = (x3 - base.MEAN) / base.STD
        return torch.from_numpy(x3), torch.from_numpy(y[None].astype(np.float32))


# ----------------------------------------------------------------------------- modelo
def encoder_modules(model):
    return [model.stem, model.layer1, model.layer2, model.layer3, model.layer4]


def set_encoder_trainable(model, flag: bool):
    for m in encoder_modules(model):
        for p in m.parameters():
            p.requires_grad = flag


def set_train_mode(model, freeze_encoder: bool):
    model.train()
    if freeze_encoder:
        # Con el encoder congelado, sus BatchNorm tampoco deben actualizar estadisticas.
        for m in encoder_modules(model):
            m.eval()


def fov_metrics(pred: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> dict:
    keep = fov.astype(bool)
    return base.binary_metrics(pred[keep], gt[keep])


@torch.no_grad()
def evaluate(model, ds: DriveDataset, device) -> dict:
    """Perdida y metricas medias por imagen, a la resolucion de entrenamiento y dentro del FOV."""
    model.eval()
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    loss_sum, rows, k = 0.0, [], 0
    for x, y in loader:
        logits = model(x.to(device)).float()
        loss_sum += base.seg_loss(logits, y.to(device)).item() * len(x)
        probs = torch.sigmoid(logits).cpu().numpy()[:, 0]
        gts = y.numpy()[:, 0]
        for p, g in zip(probs, gts):
            rows.append(fov_metrics(p > 0.5, g, ds.fov[k]))
            k += 1
    out = {"loss": loss_sum / len(ds)}
    out.update(base.mean_dict(rows))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True, help="Carpeta DRIVE (contiene training/)")
    ap.add_argument("--init", required=True, help="best.pt entrenado con FIVES")
    ap.add_argument("--out", default="runs_drive_ft")
    ap.add_argument("--size", type=int, default=512, help="Lado de entrada; multiplo de 32")
    ap.add_argument("--n_train", type=int, default=16)
    ap.add_argument("--n_val", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze_epochs", type=int, default=5, help="Epocas con el encoder congelado")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4, help="Tasa del decoder")
    ap.add_argument("--enc_lr", type=float, default=1e-5, help="Tasa del encoder tras descongelarlo")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.size % 32:
        raise ValueError("--size debe ser multiplo de 32")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- split reproducible dentro de training de DRIVE
    root = Path(args.data_root)
    items = drive_pairs(root)
    rng = random.Random(args.seed)
    rng.shuffle(items)
    if args.n_train + args.n_val > len(items):
        raise ValueError(f"n_train + n_val = {args.n_train + args.n_val} supera las {len(items)} imagenes")
    train_items = items[:args.n_train]
    val_items = items[args.n_train:args.n_train + args.n_val]
    split = {"train": [p[0].name for p in train_items], "val": [p[0].name for p in val_items],
             "note": "DRIVE/test no tiene etiquetas de vasos; no se evalua.",
             "device": str(device), "args": vars(args)}
    (out / "split.json").write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Device={device} | train={len(train_items)} val={len(val_items)}", flush=True)

    tr_ds = DriveDataset(train_items, args.size, train=True)
    va_ds = DriveDataset(val_items, args.size, train=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.bs, shuffle=True, num_workers=0)

    # ---- modelo: mismo U-Net de FIVES, con sus pesos
    model = base.build_model(False, None)
    model.load_state_dict(torch.load(args.init, map_location="cpu"))
    model.to(device)

    base_val = evaluate(model, va_ds, device)
    print(f"Linea base (FIVES tal cual) en validacion: dice={base_val['dice']:.4f} iou={base_val['iou']:.4f}",
          flush=True)

    enc_params = [p for m in encoder_modules(model) for p in m.parameters()]
    enc_ids = {id(p) for p in enc_params}
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": dec_params, "lr": args.lr},
                             {"params": enc_params, "lr": args.enc_lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history, best, bad = [], -1.0, 0
    for ep in range(1, args.epochs + 1):
        frozen = ep <= args.freeze_epochs
        set_encoder_trainable(model, not frozen)
        set_train_mode(model, frozen)
        if ep == args.freeze_epochs + 1 and args.freeze_epochs > 0:
            print("Encoder descongelado", flush=True)

        tl, n = 0.0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = base.seg_loss(model(x).float(), y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(x)
            n += len(x)
        sched.step()

        val = evaluate(model, va_ds, device)
        row = {"epoch": ep, "train_loss": tl / n, "val_loss": val["loss"],
               "val_accuracy": val["accuracy"], "val_precision": val["precision"],
               "val_sensitivity": val["sensitivity"], "val_dice": val["dice"], "val_iou": val["iou"],
               "encoder_frozen": frozen}
        history.append(row)
        with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(history)
        print(f"ep {ep:03d} {'[enc congelado]' if frozen else '[enc libre]   '} "
              f"train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
              f"val_dice={row['val_dice']:.4f} val_iou={row['val_iou']:.4f}", flush=True)

        if row["val_dice"] > best:
            best, bad = row["val_dice"], 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping en la epoca {ep} (paciencia {args.patience}).", flush=True)
                break
    base.save_plots(history, out)

    # ---- evaluacion final a resolucion original, solo dentro del FOV
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    model.eval()
    rows = []
    with torch.no_grad():
        for img, lab, fov in val_items:
            bgr = cv2.imread(str(img), cv2.IMREAD_COLOR)
            shape = bgr.shape[:2]
            gt = read_gif_binary(lab, shape)
            fv = read_gif_binary(fov, shape)
            x = torch.from_numpy(
                (np.repeat(base.preprocess_image(bgr, args.size)[None].astype(np.float32) / 255.0, 3, 0)
                 - base.MEAN) / base.STD)[None].to(device)
            prob = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
            pred = cv2.resize(prob, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
            m = fov_metrics(pred, gt, fv)
            m["image"] = img.name
            rows.append(m)
    keys = ["image", "accuracy", "precision", "sensitivity", "dice", "iou"]
    with open(out / "val_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    summary = {"baseline_fives_on_val": {"dice": base_val["dice"], "iou": base_val["iou"]},
               "final_val_full_res": {}}
    for k in ["accuracy", "precision", "sensitivity", "dice", "iou"]:
        vals = [r[k] for r in rows]
        summary["final_val_full_res"][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    (out / "val_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("VALIDACION FINAL (media +- desv. por imagen, dentro del FOV):", flush=True)
    for k, v in summary["final_val_full_res"].items():
        print(f"  {k:12s} {v['mean']:.4f} +- {v['std']:.4f}", flush=True)
    print(f"Linea base FIVES en validacion: dice={base_val['dice']:.4f} iou={base_val['iou']:.4f}", flush=True)
    print(f"Resultados en {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
