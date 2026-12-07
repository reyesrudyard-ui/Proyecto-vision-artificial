"""Reevalua los pesos DRIVE existentes, sin entrenar ni cambiar el split."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from finetune_drive import drive_pairs, read_gif_binary
import retina_unet as base


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_root', default='DATASET NATA/DRIVE')
    ap.add_argument('--out', default='resultados_drive_ft')
    args = ap.parse_args()
    out = Path(args.out)
    ckpt = out / 'best.pt'
    split = json.loads((out / 'split.json').read_text(encoding='utf-8'))
    names = split['val']
    if not names or len(set(names)) != len(names) or set(names) & set(split['train']):
        raise ValueError('Split de validacion invalido')
    size = int(split['args']['size'])
    items = {p[0].name: p for p in drive_pairs(Path(args.data_root))}
    device = torch.device('cpu')
    model = base.build_model(False, None)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()
    cm = np.zeros((2, 2), dtype=np.int64)
    with torch.no_grad():
        for name in names:
            img, lab, fov = items[name]
            bgr = cv2.imread(str(img), cv2.IMREAD_COLOR)
            if bgr is None:
                raise IOError(f'No se pudo leer {img}')
            h, w = bgr.shape[:2]
            gt = read_gif_binary(lab, (h, w)).astype(bool)
            keep = read_gif_binary(fov, (h, w)).astype(bool)
            if not keep.any():
                raise ValueError(f'FOV vacio: {name}')
            x = np.repeat(base.preprocess_image(bgr, size)[None].astype(np.float32) / 255.0, 3, axis=0)
            x = torch.from_numpy((x - base.MEAN) / base.STD)[None].to(device)
            prob = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
            pred = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
            g, p = gt[keep], pred[keep]
            cm += np.bincount(2*g.astype(np.int64) + p.astype(np.int64), minlength=4).reshape(2, 2)
            print(f'Evaluada: {name}', flush=True)
    tn, fp, fn, tp = map(int, cm.ravel())
    metrics = {'accuracy': (tp+tn)/(tn+fp+fn+tp), 'precision': tp/(tp+fp) if tp+fp else 0., 'sensitivity': tp/(tp+fn) if tp+fn else 0., 'iou': tp/(tp+fp+fn) if tp+fp+fn else 1.}
    data = {'matrix': cm.tolist(), 'n_images': len(names), 'images': names, 'size': size, 'threshold': 0.5, 'model_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(), 'dataset': 'DRIVE', 'evaluation': 'validation', 'region': 'FOV', 'metrics': metrics}
    (out / 'confusion_matrix.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    print('Matriz global de validacion DRIVE:', cm, sep='\n')
    print(metrics)
    print('Guardado:', out / 'confusion_matrix.json')

if __name__ == '__main__':
    main()
