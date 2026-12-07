"""Interfaz (Tkinter) para probar el modelo de vasos retinianos con imagenes nuevas.

Uso:
  python interfaz.py                       # busca best.pt en la misma carpeta; si no existe, lo pide
  python interfaz.py --model "C:\\ruta\\resultados_unet\\best.pt" --size 512

Flujo: "Elegir imagen" -> se muestra la original y la mascara predicha.
       "Cargar mascara real" (opcional) -> muestra la mascara real y las metricas.
Todo corre en local; no usa internet.
"""
import argparse
import base64
import json
import math
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

import torch

from retina_unet import MEAN, STD, binary_metrics, build_model, preprocess_image, read_mask

IMG_TYPES = [("Imagenes", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.gif"), ("Todos", "*.*")]
PT_TYPES = [("Pesos", "*.pt *.pth"), ("Todos", "*.*")]
METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("iou", "IoU"),
           ("recall", "Recall"), ("vascular_density", "Densidad vascular")]

# Paleta: fondo oscuro con acentos de neon
BG = "#070b14"
CARD = "#0c1424"
CANVAS_BG = "#03060c"
CYAN = "#00f0ff"
CYAN_DIM = "#0b3a48"
MAGENTA = "#ff2bd6"
TEXT = "#e6f7ff"
MUTED = "#5b7290"
BTN = "#0f1d33"
BTN_HOVER = "#17325a"

FONT_TITLE = ("Segoe UI", 18, "bold")
FONT_BTN = ("Segoe UI Semibold", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_UI = ("Segoe UI", 10)
FONT_MONO = ("Consolas", 10)
FONT_VAL = ("Consolas", 16, "bold")

PANEL = 400      # lado del area de imagen (px)
TICK_MS = 33     # ~30 fps para las animaciones


def mix(c1: str, c2: str, t: float) -> str:
    """Mezcla dos colores hex (#rrggbb) con factor t entre 0 y 1."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def load_model(ckpt: Path, device: torch.device):
    model = build_model(False, None)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device).eval()


def model_size(ckpt: Path, default: int = 512) -> int:
    """Lee el tamano de entrada usado en el entrenamiento (split.json junto a best.pt)."""
    split = ckpt.parent / "split.json"
    if split.exists():
        try:
            return int(json.loads(split.read_text(encoding="utf-8"))["args"]["size"])
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    return default


def file_sha256(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_global_confusion(ckpt):
    try:
        data = json.loads((ckpt.parent / "confusion_matrix.json").read_text(encoding="utf-8"))
        cm = np.asarray(data["matrix"], dtype=np.int64)
        if cm.shape == (2, 2) and np.all(cm >= 0) and cm.sum() > 0 and data["model_sha256"] == file_sha256(ckpt) and data["threshold"] == 0.5:
            return cm, data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None, {}


def load_global_metrics(ckpt):
    cm, data = load_global_confusion(ckpt)
    if cm is None:
        return {}
    tn, fp, fn, tp = map(int, cm.ravel())
    return {"accuracy": (tp + tn) / (tn + fp + fn + tp),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0}


@torch.no_grad()
def predict(model, device, size: int, bgr: np.ndarray) -> np.ndarray:
    """Probabilidad de vaso a la resolucion original de la imagen (HxW, float en [0,1])."""
    x = preprocess_image(bgr, size).astype(np.float32) / 255.0
    x = (np.repeat(x[None], 3, axis=0) - MEAN) / STD
    prob = torch.sigmoid(model(torch.from_numpy(x)[None].to(device)).float())[0, 0].cpu().numpy()
    return cv2.resize(prob, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)


def to_photo(img: np.ndarray, max_side: int = PANEL - 16) -> tk.PhotoImage:
    """Convierte una imagen BGR o gris a PhotoImage de Tk (PNG en memoria, sin PIL)."""
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".png", small)
    if not ok:
        raise RuntimeError("No se pudo codificar la imagen para mostrarla")
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))


class NeonButton(tk.Label):
    """Boton plano con borde de neon. Se usa Label porque tk.Button ignora colores en Windows."""

    def __init__(self, master, text, command, accent=CYAN):
        super().__init__(master, text=text, font=FONT_BTN, bg=BTN, fg=accent, padx=14, pady=7,
                         cursor="hand2", highlightthickness=1, highlightbackground=accent)
        self.command = command
        self.accent = accent
        self.enabled = True
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self.bind("<ButtonRelease-1>", self._release)

    def _enter(self, _event):
        if self.enabled:
            self.config(bg=BTN_HOVER)

    def _leave(self, _event):
        self.config(bg=BTN)

    def _release(self, event):
        if self.enabled and 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height():
            self.command()

    def set_enabled(self, on: bool):
        self.enabled = on
        color = self.accent if on else MUTED
        self.config(fg=color, highlightbackground=color, cursor="hand2" if on else "arrow")


class Panel(tk.Frame):
    """Marco con titulo y lienzo para mostrar una imagen, con linea de escaneo opcional."""

    def __init__(self, master, title: str):
        super().__init__(master, bg=CARD, highlightthickness=2, highlightbackground=CYAN_DIM, padx=8, pady=8)
        tk.Label(self, text=title.upper(), font=FONT_SMALL, bg=CARD, fg=CYAN).pack(anchor="w")
        self.canvas = tk.Canvas(self, width=PANEL, height=PANEL, bg=CANVAS_BG, highlightthickness=0)
        self.canvas.pack(pady=(6, 0))
        self._photo = None

    def show(self, photo=None, placeholder: str = ""):
        c = self.canvas
        c.delete("img")
        c.delete("ph")
        self._photo = photo   # referencia para que Tk no borre la imagen
        if photo is not None:
            c.create_image(PANEL // 2, PANEL // 2, image=photo, tags="img")
        elif placeholder:
            c.create_text(PANEL // 2, PANEL // 2, text=placeholder, fill=MUTED, font=FONT_UI, tags="ph")

    def scan(self, y=None):
        self.canvas.delete("scan")
        if y is None:
            return
        self.canvas.create_line(0, y - 6, PANEL, y - 6, fill=CYAN_DIM, width=1, tags="scan")
        self.canvas.create_line(0, y, PANEL, y, fill=CYAN, width=2, tags="scan")


class App:
    def __init__(self, root: tk.Tk, ckpt: Path, size: int, device: torch.device):
        self.root, self.device, self.size = root, device, size
        self.model = load_model(ckpt, device)
        self.ckpt = ckpt
        self.global_metrics = load_global_metrics(ckpt)
        _, self.global_confusion_info = load_global_confusion(ckpt)
        if self.global_confusion_info.get("size") != self.size:
            self.global_metrics = {}
        self.bgr = None        # imagen cargada
        self.image_path = None
        self.prob = None       # probabilidad predicha
        self.gt = None         # mascara real (opcional)
        self.gt_path = None
        self.cm = None
        self._busy = False     # hay una prediccion en curso
        self._worker = None
        self._result = {}
        self._metric_anim = None   # (valores finales, instante de inicio)

        root.title("Segmentacion de vasos retinianos")
        root.configure(bg=BG)

        # Cabecera
        head = tk.Frame(root, bg=BG, padx=20, pady=14)
        head.pack(fill="x")
        left = tk.Frame(head, bg=BG)
        left.pack(side="left")
        tk.Label(left, text="RETINA  SEGMENTACION", font=FONT_TITLE, bg=BG, fg=CYAN).pack(anchor="w")
        sub = tk.Frame(left, bg=BG)
        sub.pack(anchor="w")
        self.dot = tk.Label(sub, text="\u25cf", font=FONT_SMALL, bg=BG, fg=CYAN)
        self.dot.pack(side="left")
        tk.Label(sub, text=" SISTEMA EN LINEA  |  VASOS RETINIANOS", font=FONT_SMALL, bg=BG, fg=MUTED).pack(side="left")
        self.model_label = tk.Label(head, text="", font=FONT_MONO, bg=BG, fg=TEXT, justify="right")
        self.model_label.pack(side="right", anchor="ne")

        # Barra de botones
        bar = tk.Frame(root, bg=BG, padx=20)
        bar.pack(fill="x")
        self.btn_img = NeonButton(bar, "Elegir imagen", self.pick_image)
        self.btn_gt = NeonButton(bar, "Cargar mascara real", self.pick_gt, accent=MAGENTA)
        self.btn_clear = NeonButton(bar, "Quitar mascara", self.clear_gt, accent=MAGENTA)
        self.btn_model = NeonButton(bar, "Cambiar modelo", self.pick_model, accent=MUTED)
        self.btn_cm = NeonButton(bar, "Matriz de confusion", self.show_confusion)
        for b in (self.btn_img, self.btn_gt, self.btn_clear, self.btn_cm):
            b.pack(side="left", padx=(0, 10))
        self.btn_model.pack(side="right")
        self._buttons = [self.btn_img, self.btn_gt, self.btn_clear, self.btn_model, self.btn_cm]

        # Paneles de imagen
        row = tk.Frame(root, bg=BG, padx=20, pady=14)
        row.pack()
        self.panels = []
        for title in ("Original", "Prediccion", "Mascara real"):
            p = Panel(row, title)
            p.pack(side="left", padx=8)
            self.panels.append(p)

        # Tarjetas de metricas
        cards = tk.Frame(root, bg=BG, padx=20)
        cards.pack(fill="x")
        self.metric_labels = {}
        for key, name in METRICS:
            card = tk.Frame(cards, bg=CARD, highlightthickness=1, highlightbackground=CYAN_DIM, padx=12, pady=6)
            card.pack(side="left", expand=True, fill="x", padx=4)
            tk.Label(card, text=name.upper(), font=FONT_SMALL, bg=CARD, fg=MUTED).pack()
            val = tk.Label(card, text="--", font=FONT_VAL, bg=CARD, fg=CYAN)
            val.pack()
            self.metric_labels[key] = val

        # Pie: estado y barra de progreso
        foot = tk.Frame(root, bg=BG, padx=20, pady=12)
        foot.pack(fill="x")
        self.status = tk.Label(foot, text="", font=FONT_MONO, bg=BG, fg=TEXT, anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        self.progress = tk.Canvas(foot, width=180, height=6, bg=CARD, highlightthickness=0)
        self.progress.pack(side="right")

        self._set_model_label()
        self._set_status("Elige una imagen de retina para empezar.")
        self.refresh()
        self._tick()

    # ------------------------------------------------------------------ textos
    def _set_status(self, text: str):
        self.status.config(text=text)

    def _set_model_label(self):
        self.model_label.config(text=f"MODELO  {self.ckpt.name}\nENTRADA  {self.size} px")

    def _set_buttons(self, enabled: bool):
        for b in self._buttons:
            b.set_enabled(enabled)

    # ------------------------------------------------------------------ acciones
    def pick_model(self):
        if self._busy:
            return
        path = filedialog.askopenfilename(title="Elige best.pt", filetypes=PT_TYPES)
        if path:
            self.set_model(Path(path))

    def set_model(self, ckpt: Path):
        self._set_status("Cargando modelo...")
        self.root.update_idletasks()
        self.model = load_model(ckpt, self.device)
        self.ckpt, self.size = ckpt, model_size(ckpt, self.size)
        self.global_metrics = load_global_metrics(ckpt)
        _, self.global_confusion_info = load_global_confusion(ckpt)
        if self.global_confusion_info.get("size") != self.size:
            self.global_metrics = {}
        self._set_model_label()
        self._set_status("Modelo cargado.")
        if self.bgr is not None:
            self.prob = None
            self._start_predict(self.image_path)
        else:
            self.refresh()

    def pick_image(self):
        if self._busy:
            return
        path = filedialog.askopenfilename(title="Elige una imagen de retina", filetypes=IMG_TYPES)
        if path:
            self.open_image(Path(path))

    def open_image(self, path: Path):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            messagebox.showerror("Error", f"No se pudo leer la imagen:\n{path}")
            return
        self.bgr, self.image_path = bgr, path
        self.gt, self.gt_path = None, None   # una imagen nueva descarta la mascara anterior
        self.prob = None
        self._start_predict(path)

    def _start_predict(self, path: Path):
        """Lanza la prediccion en un hilo para que la animacion siga fluida."""
        self._busy = True
        self._result = {}
        self._set_buttons(False)
        self._set_status(f"Segmentando {path.name}...")
        self.refresh()
        bgr, model, device, size = self.bgr, self.model, self.device, self.size
        result = self._result

        def work():
            try:
                result["prob"] = predict(model, device, size, bgr)
            except Exception as e:   # se muestra en pantalla en lugar de cerrar la ventana
                result["error"] = e

        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()
        self.root.after(TICK_MS, self._poll_predict, path)

    def _poll_predict(self, path: Path):
        if self._worker.is_alive():
            self.root.after(TICK_MS, self._poll_predict, path)
            return
        self._busy = False
        for p in self.panels:
            p.scan(None)
        self.progress.delete("all")
        self._set_buttons(True)
        if "error" in self._result:
            self._set_status("Error al segmentar la imagen.")
            messagebox.showerror("Error", f"No se pudo segmentar la imagen:\n{self._result['error']}")
            return
        self.prob = self._result["prob"]
        if self.gt is not None:
            self._set_status(f"Listo: {path.name}. Metricas calculadas con la mascara real.")
        else:
            self._set_status(f"Listo: {path.name}. Densidad vascular calculada; carga la mascara real para las demas metricas.")
        self.refresh()

    def pick_gt(self):
        if self.bgr is None:
            messagebox.showinfo("Primero", "Primero elige una imagen.")
            return
        path = filedialog.askopenfilename(title="Elige la mascara real", filetypes=IMG_TYPES)
        if path:
            self.open_gt(Path(path))

    def open_gt(self, path: Path):
        if self.bgr is None:
            messagebox.showinfo("Primero", "Primero elige una imagen.")
            return
        try:
            if path.suffix.lower() == ".gif":
                from PIL import Image
                with Image.open(path) as img:
                    mask = np.array(img.convert("L"))
                h, w = self.bgr.shape[:2]
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                self.gt = (mask > (0 if mask.max() <= 1 else 127)).astype(np.uint8)
            else:
                self.gt = read_mask(path, self.bgr.shape[:2])
        except (IOError, ImportError, ValueError, cv2.error) as e:
            messagebox.showerror("Error", str(e))
            return
        self.gt_path = path
        self._set_status(f"Mascara real: {path.name}")
        self.refresh()

    def clear_gt(self):
        self.gt, self.gt_path = None, None
        self._set_status("Mascara real quitada.")
        self.refresh()

    def calculate_confusion(self):
        """Calcula la matriz de confusion pixel a pixel."""
        if self.prob is None or self.gt is None:
            return None
        pred = self.prob > 0.5
        gt = self.gt.astype(bool)
        tn = int(np.sum(~gt & ~pred))
        fp = int(np.sum(~gt & pred))
        fn = int(np.sum(gt & ~pred))
        tp = int(np.sum(gt & pred))
        return np.array([[tn, fp], [fn, tp]], dtype=np.int64)

    def show_confusion(self):
        if self._busy or self.prob is None:
            messagebox.showinfo("Matriz de confusion", "Primero realiza una prediccion.")
            return
        if self.gt is None:
            cm, data = load_global_confusion(self.ckpt)
            if cm is None or data.get("size") != self.size:
                messagebox.showinfo("Matriz de confusion", "Ejecuta evaluar_drive.py con este modelo y tamano.")
                return
            title = f"Matriz global de validacion DRIVE ({data['n_images']} imagenes)"
        else:
            cm = self.calculate_confusion()
            title = "Matriz individual de la imagen"
        print("Matriz de confusion (filas reales, columnas predichas):", flush=True)
        print(cm, flush=True)

        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        except ImportError:
            messagebox.showerror("Dependencia", "Instala matplotlib: python -m pip install matplotlib")
            return

        win = tk.Toplevel(self.root)
        win.title("Matriz de confusion")
        win.configure(bg=BG)
        win.transient(self.root)
        fig = Figure(figsize=(6, 5), dpi=100)
        ax = fig.add_subplot(111)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Fondo", "Vaso"])
        ax.set_yticks([0, 1], labels=["Fondo", "Vaso"])
        ax.set_xlabel("Prediccion")
        ax.set_ylabel("Clase real")
        ax.set_title(title)
        for i in range(2):
            for j in range(2):
                tag = [["TN", "FP"], ["FN", "TP"]][i][j]
                ax.text(j, i, f"{tag}\n{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        def save():
            path = filedialog.asksaveasfilename(parent=win, title="Guardar matriz",
                defaultextension=".png", filetypes=[("Imagen PNG", "*.png")],
                initialfile="matriz_confusion.png")
            if path:
                try:
                    fig.savefig(path, dpi=300, bbox_inches="tight")
                    messagebox.showinfo("Guardado", f"Matriz guardada en:\n{path}", parent=win)
                except (OSError, ValueError) as e:
                    messagebox.showerror("Error", str(e), parent=win)

        bar = tk.Frame(win, bg=BG, pady=10)
        bar.pack(fill="x")
        NeonButton(bar, "Guardar PNG", save).pack(side="left", padx=12)
        NeonButton(bar, "Cerrar", win.destroy).pack(side="right", padx=12)
        win.lift()

    # ------------------------------------------------------------------ dibujo
    def refresh(self):
        self.cm = self.calculate_confusion()
        if self.bgr is None:
            for p in self.panels:
                p.show(None, "Sin imagen")
            self._set_metrics(None)
            return

        self.panels[0].show(to_photo(self.bgr))

        if self.prob is not None:
            pred = self.prob > 0.5
            self.panels[1].show(to_photo((pred * 255).astype(np.uint8)))
        else:
            self.panels[1].show(None, "Procesando..." if self._busy else "")

        if self.gt is not None:
            self.panels[2].show(to_photo((self.gt * 255).astype(np.uint8)))
        else:
            self.panels[2].show(None, "Sin mascara real")

        if self.prob is not None:
            pred = self.prob > 0.5
            m = dict(self.global_metrics)

            m["vascular_density"] = float(np.mean(pred))
            if self.gt is not None:
                scores = binary_metrics(pred, self.gt)
                m.update({
                    "accuracy": float(scores["accuracy"]),
                    "precision": float(scores["precision"]),
                    "iou": float(scores["iou"]),
                    "recall": float(scores["sensitivity"]),
                })
            self._set_metrics(m)
            if self.gt is not None:
                self._set_status("Metricas de la imagen | Densidad de la prediccion")
            elif self.global_metrics:
                self._set_status("Metricas globales de validacion DRIVE | Densidad de la imagen actual")
            else:
                self._set_status("Sin evaluacion global: ejecuta evaluar_drive.py.")
        else:
            self._set_metrics(None)

    def _set_metrics(self, m):
        if m is None:
            self._metric_anim = None
            for lbl in self.metric_labels.values():
                lbl.config(text="--")
            return
        targets = {key: float(m[key]) for key, _ in METRICS if key in m}
        for key, _ in METRICS:
            if key not in targets:
                self.metric_labels[key].config(text="--")
        self._metric_anim = (targets, time.monotonic())

    # ------------------------------------------------------------------ animacion
    def _tick(self):
        t = time.monotonic()
        pulse = (math.sin(t * 2.5) + 1) / 2   # 0..1, respiracion del neon

        glow = mix(CYAN_DIM, CYAN, pulse)
        for p in self.panels:
            p.config(highlightbackground=glow)
        self.dot.config(fg=mix(MUTED, CYAN, pulse))

        if self._busy:
            y = (t * 260) % PANEL
            for p in self.panels[:2]:
                p.scan(y)
            self._draw_progress(t)

        if self._metric_anim is not None:
            targets, t0 = self._metric_anim
            k = min(1.0, (t - t0) / 0.6)
            ease = 1 - (1 - k) ** 3    # subida con desaceleracion
            for key, val in targets.items():
                if key == "vascular_density":
                    self.metric_labels[key].config(text=f"{val * ease * 100:.2f}%")
                else:
                    self.metric_labels[key].config(text=f"{val * ease:.3f}")
            if k >= 1.0:
                self._metric_anim = None

        self.root.after(TICK_MS, self._tick)

    def _draw_progress(self, t: float):
        self.progress.delete("all")
        width, block = 180, 60
        x = (t * 200) % (width + block) - block
        self.progress.create_rectangle(x, 0, x + block, 6, fill=CYAN, outline="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="Ruta a best.pt")
    ap.add_argument("--size", type=int, default=None, help="Tamano de entrada; por defecto se lee de split.json")
    args = ap.parse_args()

    root = tk.Tk()
    root.withdraw()
    ckpt = Path(args.model) if args.model else Path(__file__).resolve().parent / "best.pt"
    if not ckpt.exists():
        picked = filedialog.askopenfilename(title="Elige best.pt", filetypes=PT_TYPES)
        if not picked:
            messagebox.showerror("Falta el modelo", "No se eligio best.pt. La interfaz se cierra.")
            root.destroy()
            return
        ckpt = Path(picked)
    size = args.size or model_size(ckpt)
    device = torch.device("cpu")
    root.deiconify()
    App(root, ckpt, size, device)
    root.mainloop()


if __name__ == "__main__":
    sys.exit(main())
