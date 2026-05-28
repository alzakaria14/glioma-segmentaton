from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk
from tkinter import ttk

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageTk

from unet_model import UNet


def resource_path(relative_path: str) -> Path:
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / relative_path
    return Path(__file__).resolve().parent / relative_path


def find_default_model() -> Path | None:
    env_path = os.environ.get("GLIOMA_MODEL_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))

    base = Path(__file__).resolve().parent
    candidates.extend(
        [
            resource_path("best_model.pt"),
            Path(sys.executable).resolve().parent / "best_model.pt",
            base / "runs" / "unet_glioma" / "best_model.pt",
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


class GliomaSegmenter:
    def __init__(self, model_path: Path, use_gpu: bool = False) -> None:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        config = checkpoint.get("config", {})
        self.image_size = int(config.get("image_size", 256))
        self.threshold = float(config.get("threshold", 0.5))
        self.min_area_ratio = float(config.get("min_area_ratio", 0.003))
        self.min_component_area_ratio = float(config.get("min_component_area_ratio", 0.003))
        self.min_component_pixels = int(config.get("min_component_pixels", 80))
        self.min_component_mean_probability = float(config.get("min_component_mean_probability", 0.58))
        self.min_component_peak_probability = float(config.get("min_component_peak_probability", 0.75))
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

        self.model = UNet(
            in_channels=int(config.get("in_channels", 1)),
            out_channels=int(config.get("out_channels", 1)),
            base_channels=int(config.get("base_channels", 32)),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, image_path: Path) -> tuple[Image.Image, Image.Image, dict[str, float | bool]]:
        original = Image.open(image_path).convert("RGB")
        grayscale = original.convert("L").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        array = np.asarray(grayscale, dtype=np.float32) / 255.0
        array = (array - 0.5) / 0.5
        tensor = torch.from_numpy(array[None, None, :, :]).to(self.device)

        logits = self.model(tensor)
        prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
        prob_image = Image.fromarray((prob * 255).astype(np.uint8))
        prob_image = prob_image.resize(original.size, Image.Resampling.BILINEAR)
        prob_resized = np.asarray(prob_image, dtype=np.float32) / 255.0
        raw_mask = prob_resized >= self.threshold
        mask, component_stats = self.filter_components(raw_mask, prob_resized)

        overlay = self.make_overlay(original, mask, prob_resized)
        raw_area_ratio = float(raw_mask.mean())
        area_ratio = float(mask.mean())
        max_probability = float(prob_resized.max()) if prob_resized.size else 0.0
        largest_component_ratio = max((stat["area_ratio"] for stat in component_stats), default=0.0)
        detected = largest_component_ratio >= self.min_area_ratio
        metrics = {
            "detected": detected,
            "area_ratio": area_ratio,
            "raw_area_ratio": raw_area_ratio,
            "largest_component_ratio": largest_component_ratio,
            "max_probability": max_probability,
            "threshold": self.threshold,
        }
        return original, overlay, metrics

    def filter_components(self, mask: np.ndarray, probability: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]]]:
        if not mask.any():
            return np.zeros_like(mask, dtype=bool), []

        height, width = mask.shape
        min_pixels = max(
            self.min_component_pixels,
            int(round(height * width * self.min_component_area_ratio)),
        )
        visited = np.zeros_like(mask, dtype=bool)
        filtered = np.zeros_like(mask, dtype=bool)
        kept_stats: list[dict[str, float]] = []

        for start_y, start_x in np.argwhere(mask):
            if visited[start_y, start_x]:
                continue

            stack = [(int(start_y), int(start_x))]
            visited[start_y, start_x] = True
            component_pixels: list[tuple[int, int]] = []
            probability_sum = 0.0
            probability_peak = 0.0

            while stack:
                y, x = stack.pop()
                component_pixels.append((y, x))
                value = float(probability[y, x])
                probability_sum += value
                probability_peak = max(probability_peak, value)

                for ny in range(max(0, y - 1), min(height, y + 2)):
                    for nx in range(max(0, x - 1), min(width, x + 2)):
                        if visited[ny, nx] or not mask[ny, nx]:
                            continue
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            area = len(component_pixels)
            mean_probability = probability_sum / max(1, area)
            keep = (
                area >= min_pixels
                and mean_probability >= self.min_component_mean_probability
                and probability_peak >= self.min_component_peak_probability
            )
            if not keep:
                continue

            ys, xs = zip(*component_pixels)
            filtered[np.asarray(ys), np.asarray(xs)] = True
            kept_stats.append(
                {
                    "area_ratio": area / float(height * width),
                    "mean_probability": mean_probability,
                    "peak_probability": probability_peak,
                }
            )

        return filtered, kept_stats

    @staticmethod
    def make_overlay(original: Image.Image, mask: np.ndarray, probability: np.ndarray) -> Image.Image:
        overlay = original.convert("RGBA")
        alpha = np.where(mask, np.clip(probability * 180, 70, 180), 0).astype(np.uint8)
        red = Image.new("RGBA", original.size, (255, 0, 0, 0))
        red.putalpha(Image.fromarray(alpha))
        overlay = Image.alpha_composite(overlay, red)

        ys, xs = np.where(mask)
        if len(xs) > 0 and len(ys) > 0:
            draw = ImageDraw.Draw(overlay)
            box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            draw.rectangle(box, outline=(255, 255, 0, 255), width=max(2, original.width // 250))

        return overlay.convert("RGB")


class GliomaApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Deteksi Segmentasi Glioma")
        self.geometry("1120x720")
        self.minsize(900, 600)

        self.segmenter: GliomaSegmenter | None = None
        self.model_path: Path | None = None
        self.original_image: Image.Image | None = None
        self.overlay_image: Image.Image | None = None
        self.original_photo: ImageTk.PhotoImage | None = None
        self.overlay_photo: ImageTk.PhotoImage | None = None

        self.status_var = tk.StringVar(value="Memuat model...")
        self.result_var = tk.StringVar(value="Pilih foto MRI untuk inferensi.")
        self.gpu_var = tk.BooleanVar(value=os.environ.get("GLIOMA_USE_GPU") == "1")

        self.configure(bg="#f5f5f5")
        self.build_ui()
        self.load_default_model()

    def build_ui(self) -> None:
        style = ttk.Style(self)
        style.configure("TFrame", background="#f5f5f5")
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("TLabel", background="#f5f5f5", font=("Segoe UI", 10))
        style.configure("Title.TLabel", background="#f5f5f5", font=("Segoe UI", 18, "bold"))
        style.configure("Result.TLabel", background="#f5f5f5", font=("Segoe UI", 12, "bold"))
        style.configure("TButton", font=("Segoe UI", 10))

        header = ttk.Frame(self, padding=(18, 14, 18, 8))
        header.pack(fill="x")

        ttk.Label(header, text="Deteksi Segmentasi Glioma", style="Title.TLabel").pack(side="left")

        controls = ttk.Frame(header)
        controls.pack(side="right")
        ttk.Checkbutton(controls, text="GPU inferensi", variable=self.gpu_var, command=self.reload_model).pack(
            side="left", padx=(0, 10)
        )
        ttk.Button(controls, text="Pilih Model", command=self.choose_model).pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="Pilih Foto", command=self.choose_image).pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="Simpan Hasil", command=self.save_result).pack(side="left")

        info = ttk.Frame(self, padding=(18, 0, 18, 10))
        info.pack(fill="x")
        ttk.Label(info, textvariable=self.status_var).pack(side="left")
        ttk.Label(info, text="Untuk riset, bukan diagnosis klinis.").pack(side="right")

        body = ttk.Frame(self, padding=(18, 8, 18, 8))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(1, weight=1)

        ttk.Label(body, text="Foto input").grid(row=0, column=0, sticky="w", pady=(0, 6))
        ttk.Label(body, text="Hasil segmentasi").grid(row=0, column=1, sticky="w", padx=(12, 0), pady=(0, 6))

        self.original_label = ttk.Label(body, anchor="center", background="#ffffff")
        self.original_label.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.overlay_label = ttk.Label(body, anchor="center", background="#ffffff")
        self.overlay_label.grid(row=1, column=1, sticky="nsew", padx=(6, 0))

        footer = ttk.Frame(self, padding=(18, 8, 18, 14))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.result_var, style="Result.TLabel").pack(side="left")

    def load_default_model(self) -> None:
        model_path = find_default_model()
        if model_path is None:
            self.status_var.set("Model belum ditemukan. Jalankan training atau pilih best_model.pt.")
            return
        self.load_model(model_path)

    def reload_model(self) -> None:
        if self.model_path is not None:
            self.load_model(self.model_path)

    def load_model(self, model_path: Path) -> None:
        try:
            self.segmenter = GliomaSegmenter(model_path, use_gpu=self.gpu_var.get())
            self.model_path = model_path
            self.status_var.set(f"Model: {model_path} | device: {self.segmenter.device}")
        except Exception as exc:
            self.segmenter = None
            messagebox.showerror("Gagal memuat model", str(exc))
            self.status_var.set("Gagal memuat model.")

    def choose_model(self) -> None:
        selected = filedialog.askopenfilename(
            title="Pilih checkpoint model",
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if selected:
            self.load_model(Path(selected))

    def choose_image(self) -> None:
        if self.segmenter is None:
            messagebox.showwarning("Model belum siap", "Pilih atau latih model terlebih dahulu.")
            return

        selected = filedialog.askopenfilename(
            title="Pilih foto MRI",
            filetypes=[
                ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not selected:
            return

        self.result_var.set("Memproses inferensi...")
        threading.Thread(target=self.run_inference, args=(Path(selected),), daemon=True).start()

    def run_inference(self, image_path: Path) -> None:
        try:
            assert self.segmenter is not None
            original, overlay, metrics = self.segmenter.predict(image_path)
            self.after(0, lambda: self.show_result(original, overlay, metrics))
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("Inferensi gagal", str(exc)))
            self.after(0, lambda: self.result_var.set("Inferensi gagal."))

    def show_result(self, original: Image.Image, overlay: Image.Image, metrics: dict[str, float | bool]) -> None:
        self.original_image = original
        self.overlay_image = overlay
        self.original_photo = ImageTk.PhotoImage(self.fit_image(original))
        self.overlay_photo = ImageTk.PhotoImage(self.fit_image(overlay))
        self.original_label.configure(image=self.original_photo)
        self.overlay_label.configure(image=self.overlay_photo)

        detected = bool(metrics["detected"])
        area_percent = float(metrics["area_ratio"]) * 100.0
        raw_area_percent = float(metrics["raw_area_ratio"]) * 100.0
        max_probability = float(metrics["max_probability"]) * 100.0
        label = "Glioma terdeteksi" if detected else "Glioma tidak terdeteksi"
        self.result_var.set(
            f"{label} | area valid: {area_percent:.2f}% | area mentah: {raw_area_percent:.2f}% "
            f"| confidence maks: {max_probability:.1f}%"
        )

    def fit_image(self, image: Image.Image) -> Image.Image:
        fitted = image.copy()
        fitted.thumbnail((520, 520), Image.Resampling.LANCZOS)
        return fitted

    def save_result(self) -> None:
        if self.overlay_image is None:
            messagebox.showinfo("Belum ada hasil", "Jalankan inferensi terlebih dahulu.")
            return
        selected = filedialog.asksaveasfilename(
            title="Simpan hasil segmentasi",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg;*.jpeg")],
        )
        if selected:
            self.overlay_image.save(selected)
            self.status_var.set(f"Hasil disimpan: {selected}")


if __name__ == "__main__":
    app = GliomaApp()
    app.mainloop()
