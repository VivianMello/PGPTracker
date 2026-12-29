"""
Pure NumPy linear-RGB Machado (2009) CVD simulation and Rec. 709 grayscale 2x2 QA sheet.
"""

from __future__ import annotations

import pathlib
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pgptracker.stage3_visualization.tokens import BG_WHITE, INK_PRIMARY

# Machado, Oliveira & Fernandes (2009) severity=1.0 simulation matrices in linear RGB
MACHADO_CVD_MATRICES: Dict[str, np.ndarray] = {
    "Deuteranopia": np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ], dtype=np.float64),
    "Protanopia": np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ], dtype=np.float64),
    "Tritanopia": np.array([
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ], dtype=np.float64),
}


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] to linear RGB."""
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0, 1] to sRGB."""
    clipped = np.clip(lin, 0.0, 1.0)
    return np.where(clipped <= 0.0031308, 12.92 * clipped, 1.055 * (clipped ** (1.0 / 2.4)) - 0.055)


def simulate_cvd_rgb(rgb_uint8: np.ndarray, mode: str) -> np.ndarray:
    """
    Simulate Rec. 709 grayscale or Machado (2009) CVD on an HxWx3 uint8 RGB image.
    """
    rgb = rgb_uint8.astype(np.float64) / 255.0
    if mode == "Grayscale":
        lin = srgb_to_linear(rgb)
        lum_lin = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        lum_srgb = linear_to_srgb(np.stack([lum_lin, lum_lin, lum_lin], axis=-1))
        return np.clip(np.round(lum_srgb * 255.0), 0, 255).astype(np.uint8)
    if mode not in MACHADO_CVD_MATRICES:
        raise ValueError(f"Unknown CVD mode '{mode}'. Expected Grayscale or {sorted(MACHADO_CVD_MATRICES)}")
    sim_lin = np.einsum("ij,...j->...i", MACHADO_CVD_MATRICES[mode], srgb_to_linear(rgb))
    return np.clip(np.round(linear_to_srgb(sim_lin) * 255.0), 0, 255).astype(np.uint8)


def generate_cvd_qa_sheet(png_path: pathlib.Path, out_dir: pathlib.Path, *, max_side: int = 1200) -> pathlib.Path:
    """Render a compact 2x2 CVD & Rec. 709 grayscale QA sheet for a figure PNG."""
    png_path = pathlib.Path(png_path)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(png_path) as img:
        rgb_img = img.convert("RGB")
        if max(rgb_img.size) > max_side:
            scale = max_side / max(rgb_img.size)
            rgb_img = rgb_img.resize(
                (max(1, int(rgb_img.width * scale)), max(1, int(rgb_img.height * scale))),
                Image.Resampling.LANCZOS,
            )
        rgb = np.asarray(rgb_img)

    modes = ("Grayscale", "Deuteranopia", "Protanopia", "Tritanopia")
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.4), facecolor=BG_WHITE, layout="constrained")
    for ax, mode in zip(axes.ravel(), modes):
        ax.imshow(simulate_cvd_rgb(rgb, mode))
        title = "Rec. 709 Grayscale" if mode == "Grayscale" else f"{mode} (Machado 2009)"
        ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", color=INK_PRIMARY)
        ax.axis("off")

    fig.suptitle(
        f"CVD & Grayscale QA: {png_path.stem} (NumPy linear-RGB Machado 2009)",
        fontsize=9.2,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    out_path = out_dir / f"{png_path.stem}_cvd_qa.png"
    fig.savefig(out_path, format="png", dpi=180, facecolor=BG_WHITE)
    plt.close(fig)
    return out_path
