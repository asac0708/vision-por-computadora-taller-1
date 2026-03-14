"""
Módulo color.py - Espacios de Color y Cuantización
===================================================

Funciones para trabajar con espacios de color, histogramas y cuantización de imágenes.

Autor: Computer Vision Taller
"""

import numpy as np
from typing import Tuple, Optional, Union
import matplotlib.pyplot as plt


def rgb_to_hsv(image: np.ndarray) -> np.ndarray:
    """Convierte RGB a HSV"""
    img = image.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0
    
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    V = np.maximum(np.maximum(R, G), B)
    C = V - np.minimum(np.minimum(R, G), B)
    S = np.where(V == 0, 0, C / V)
    
    H = np.zeros_like(V)
    mask = C != 0
    
    mask_r = mask & (V == R)
    H[mask_r] = (60 * ((G[mask_r] - B[mask_r]) / C[mask_r]) + 360) % 360
    
    mask_g = mask & (V == G)
    H[mask_g] = 60 * ((B[mask_g] - R[mask_g]) / C[mask_g]) + 120
    
    mask_b = mask & (V == B)
    H[mask_b] = 60 * ((R[mask_b] - G[mask_b]) / C[mask_b]) + 240
    
    H = H / 360.0
    return np.stack([H, S, V], axis=2)


def rgb_to_lab(image: np.ndarray) -> np.ndarray:
    """Convierte RGB a LAB"""
    img = image.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0
    
    mask = img > 0.04045
    rgb_linear = np.where(mask, np.power((img + 0.055) / 1.055, 2.4), img / 12.92)
    
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])
    
    h, w, c = rgb_linear.shape
    xyz = (rgb_linear.reshape(-1, 3) @ M.T).reshape(h, w, 3) * 100
    
    Xn, Yn, Zn = 95.047, 100.000, 108.883
    X, Y, Z = xyz[:, :, 0] / Xn, xyz[:, :, 1] / Yn, xyz[:, :, 2] / Zn
    
    delta = 6/29
    def f(t):
        return np.where(t > delta**3, np.power(t, 1/3), t / (3 * delta**2) + 4/29)
    
    fX, fY, fZ = f(X), f(Y), f(Z)
    L = 116 * fY - 16
    a = 500 * (fX - fY)
    b = 200 * (fY - fZ)
    
    return np.stack([L, a, b], axis=2)


def calculate_color_histogram(image: np.ndarray, bins: int = 256, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula histograma RGB"""
    img = image.copy()
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    
    hist_r, _ = np.histogram(img[:, :, 0].ravel(), bins=bins, range=(0, 256))
    hist_g, _ = np.histogram(img[:, :, 1].ravel(), bins=bins, range=(0, 256))
    hist_b, _ = np.histogram(img[:, :, 2].ravel(), bins=bins, range=(0, 256))
    
    if normalize:
        total = img.shape[0] * img.shape[1]
        hist_r, hist_g, hist_b = hist_r / total, hist_g / total, hist_b / total
    
    return hist_r, hist_g, hist_b


def plot_color_histogram(image: np.ndarray, bins: int = 256, title: str = "Histograma de Colores") -> plt.Figure:
    """Grafica histograma"""
    hist_r, hist_g, hist_b = calculate_color_histogram(image, bins=bins, normalize=True)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(bins)
    
    ax.fill_between(x, hist_r, alpha=0.5, color='red', label='Red')
    ax.fill_between(x, hist_g, alpha=0.5, color='green', label='Green')
    ax.fill_between(x, hist_b, alpha=0.5, color='blue', label='Blue')
    
    ax.set_xlabel('Valor de Intensidad')
    ax.set_ylabel('Frecuencia Normalizada')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig


def quantize_colors(image: np.ndarray, n_colors: int = 16) -> np.ndarray:
    """Cuantiza colores con k-means"""
    img = image.copy()
    if img.max() <= 1.0:
        img, was_norm = (img * 255).astype(np.uint8), True
    else:
        img, was_norm = img.astype(np.uint8), False
    
    h, w, c = img.shape
    pixels = img.reshape(-1, 3).astype(np.float32)
    
    np.random.seed(42)
    indices = np.random.choice(pixels.shape[0], n_colors, replace=False)
    centroids = pixels[indices].copy()
    
    for _ in range(20):
        distances = np.sqrt(((pixels[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2).sum(axis=2))
        labels = np.argmin(distances, axis=1)
        new_centroids = np.array([pixels[labels == i].mean(axis=0) if np.sum(labels == i) > 0 else centroids[i] for i in range(n_colors)])
        
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    
    quantized = centroids[labels].reshape(h, w, c).astype(np.uint8)
    return quantized / 255.0 if was_norm else quantized


def reduce_image_size_by_quantization(image: np.ndarray, n_colors: int = 16, return_comparison: bool = True) -> Union[Tuple[np.ndarray, float, float], np.ndarray]:
    """Reduce peso por cuantización"""
    quantized_image = quantize_colors(image, n_colors=n_colors)
    
    if not return_comparison:
        return quantized_image
    
    h, w, c = image.shape
    original_kb = (h * w * c) / 1024
    
    bits_per_pixel = int(np.ceil(np.log2(n_colors)))
    quantized_kb = (n_colors * 3 + (h * w * bits_per_pixel) / 8) / 1024
    
    return quantized_image, original_kb, quantized_kb
