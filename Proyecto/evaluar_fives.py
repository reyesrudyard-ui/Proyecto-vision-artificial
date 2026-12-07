"""Evalua FIVES con sus pesos existentes y el split original de prueba."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
import retina_unet as base


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_root', default=str(Path(__file__).resolve().parent / ('FIVES A Fundus Image Dataset for AI-based Vessel Segmentation') / ('FIVES A Fundus Image Dataset for AI-based Vessel Segmentation')))
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'resultados_unet'))
    args = ap.parse_args()
    out = Path(args.out)
    ckpt = out / 'best.pt'
    split = json.loads((out / 'split.json').read_text(encoding='utf-8'))
    names = split['test']
    if not isinstance(names, list) or not names:
        raise ValueError('La lista test de split.json esta vacia o no es valida')
    if len(set(names)) != len(names):
        raise ValueError('Hay nombres duplicados dentro de test; revisar split.json')
    size = int(split['args']['size'])
    root = Path(args.data_root)
    items = {p[0].name: p for p in base.pair_files(root / 'test' / 'Original', root / 'test' / 'Ground truth')}
    missing = [name for name in names if name not in items]
    if missing:
        raise FileNotFoundError(f'Faltan {len(missing)} pares de prueba: {missing[:10]}')
    overlap = set(names) & (set(split['train']) | set(split['val']))
    print(f'Imagenes de prueba: {len(names)} | Nombres compartidos: {len(overlap)}', flush=True)
    for name in sorted(overlap):
        train_path = root / 'train' / 'Original' / name
        test_path = items[name][0]
        a = cv2.imread(str(train_path), cv2.IMREAD_COLOR)
        b = cv2.imread(str(test_path), cv2.IMREAD_COLOR)
        if a is None or b is None:
            raise IOError(f'No se pudo verificar el nombre compartido: {name}')
        if a.shape == b.shape and np.array_equal(a, b):
            raise ValueError(f'Imagen identica en train y test: {name}. Revisar separacion de datos.')
    print('Verificacion de nombres compartidos completada.', flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = base.build_model(False, None)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()
    cm = np.zeros((2, 2), dtype=np.int64)
    with torch.no_grad():
        for i, name in enumerate(names, 1):
            img, lab = items[name]
            bgr = cv2.imread(str(img), cv2.IMREAD_COLOR)
            if bgr is None:
                raise IOError(f'No se pudo leer {img}')
            h, w = bgr.shape[:2]
            gt = base.read_mask(lab, (h, w)).astype(bool)
            x = np.repeat(base.preprocess_image(bgr, size)[None].astype(np.float32) / 255.0, 3, axis=0)
            x = torch.from_numpy((x - base.MEAN) / base.STD)[None].to(device)
            prob = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
            pred = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
            g, p = gt, pred
            cm += np.bincount((2*g.astype(np.int64) + p.astype(np.int64)).ravel(), minlength=4).reshape(2, 2)
            print(f'Evaluada {i}/{len(names)}: {name}', flush=True)
    tn, fp, fn, tp = map(int, cm.ravel())
    metrics = {'accuracy': (tp+tn)/(tn+fp+fn+tp), 'precision': tp/(tp+fp) if tp+fp else 0., 'sensitivity': tp/(tp+fn) if tp+fn else 0., 'iou': tp/(tp+fp+fn) if tp+fp+fn else 1.}
    data = {'matrix': cm.tolist(), 'n_images': len(names), 'images': names, 'size': size, 'threshold': 0.5, 'model_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(), 'dataset': 'FIVES', 'evaluation': 'test', 'region': 'full_image', 'metrics': metrics}
    (out / 'confusion_matrix.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    print('Matriz global de prueba FIVES:', cm, sep='\n')
    print(metrics)
    print('Guardado:', out / 'confusion_matrix.json')

if __name__ == '__main__':
    main()
