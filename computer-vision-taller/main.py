"""
main.py - Demostración del Taller de Computer Vision
=====================================================

Este script demuestra las funcionalidades principales implementadas usando
imágenes de la carpeta data/:
- camera.py: Parámetros de cámara y distorsión radial
- color.py: Espacios de color y cuantización
- filters.py: Filtros y detección de bordes

Uso:
    python main.py data/ejemplo1.jpg data/ejemplo2.png

Autor: Computer Vision Taller
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Backend sin GUI
from PIL import Image

# Importar módulos del taller
from cvtools.camera import (
    apply_radial_distortion,
    apply_radial_distortion_to_image,
    create_camera_matrix,
    vary_focal_length
)
from cvtools.color import (
    rgb_to_hsv,
    rgb_to_lab,
    calculate_color_histogram,
    plot_color_histogram,
    quantize_colors,
    reduce_image_size_by_quantization
)
from cvtools.filters import (
    convolve2d,
    sobel_x,
    sobel_y,
    canny_edge_detection,
    laplacian
)


def load_image(filepath):
    """Carga una imagen desde un archivo."""
    img = Image.open(filepath)
    img_array = np.array(img)
    
    # Convertir a RGB si es necesario
    if img_array.ndim == 2:  # Escala de grises
        img_array = np.stack([img_array] * 3, axis=2)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = img_array[:, :, :3]
    
    return img_array


def demo_camera_module(image_path):
    """
    Demuestra las funcionalidades del módulo camera.py:
    1. Distorsión radial con k1, k2 - Imagen completa distorsionada
    2. Variación de distancia focal
    """
    print("\n" + "="*70)
    print("MÓDULO CAMERA.PY - Parámetros de Cámara")
    print("="*70)
    
    img = load_image(image_path)
    height, width = img.shape[:2]
    
    print(f"\nImagen cargada: {os.path.basename(image_path)}")
    print(f"Dimensiones: {width}×{height}")
    
    # 1. Distorsión radial con k1 y k2 - Imagen distorsionada + Grilla
    print("\n1. Distorsión Radial con parámetros k1 y k2")
    print("-" * 70)
    
    cx, cy = width / 2, height / 2
    
    # Valores de distorsión visibles (más fuertes para ver el efecto)
    k1_barrel = -0.3
    k2_barrel = 0.0
    k1_pincushion = 0.3
    k2_pincushion = 0.0
    
    print(f"   • Distorsión barril: k1={k1_barrel}, k2={k2_barrel}")
    print(f"   • Distorsión cojín: k1={k1_pincushion}, k2={k2_pincushion}")
    print(f"   • Centro de distorsión: ({cx}, {cy})")
    print(f"   • Aplicando distorsión a imagen completa...")
    
    # Aplicar distorsión a la imagen completa usando la nueva función
    img_barrel = apply_radial_distortion_to_image(img, k1=k1_barrel, k2=k2_barrel)
    img_pincushion = apply_radial_distortion_to_image(img, k1=k1_pincushion, k2=k2_pincushion)
    
    # Visualizar imagen distorsionada + grilla distorsionada
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original con grilla recta
    axes[0].imshow(img)
    for y in np.linspace(0, height, 12):
        axes[0].plot([0, width], [y, y], 'cyan', linewidth=2.5, alpha=0.8)
    for x in np.linspace(0, width, 16):
        axes[0].plot([x, x], [0, height], 'cyan', linewidth=2.5, alpha=0.8)
    axes[0].set_title('Imagen Original\n(Grilla sin distorsión)', fontsize=13, fontweight='bold')
    axes[0].set_xlim(0, width)
    axes[0].set_ylim(height, 0)
    axes[0].axis('off')
    
    # Barril: imagen distorsionada + grilla distorsionada
    axes[1].imshow(img_barrel)
    for y_val in np.linspace(0, height, 12):
        x_line = np.linspace(0, width, 200)
        y_line = np.full_like(x_line, y_val)
        points = np.column_stack([x_line, y_line])
        distorted = apply_radial_distortion(points, k1=k1_barrel, k2=k2_barrel, cx=cx, cy=cy)
        axes[1].plot(distorted[:, 0], distorted[:, 1], 'yellow', linewidth=2.5, alpha=0.9)
    for x_val in np.linspace(0, width, 16):
        y_line = np.linspace(0, height, 200)
        x_line = np.full_like(y_line, x_val)
        points = np.column_stack([x_line, y_line])
        distorted = apply_radial_distortion(points, k1=k1_barrel, k2=k2_barrel, cx=cx, cy=cy)
        axes[1].plot(distorted[:, 0], distorted[:, 1], 'yellow', linewidth=2.5, alpha=0.9)
    axes[1].set_title(f'Distorsión Barril\n(k1={k1_barrel}, efecto ojo de pez)', 
                      fontsize=13, fontweight='bold')
    axes[1].set_xlim(0, width)
    axes[1].set_ylim(height, 0)
    axes[1].axis('off')
    
    # Cojín: imagen distorsionada + grilla distorsionada
    axes[2].imshow(img_pincushion)
    for y_val in np.linspace(0, height, 12):
        x_line = np.linspace(0, width, 200)
        y_line = np.full_like(x_line, y_val)
        points = np.column_stack([x_line, y_line])
        distorted = apply_radial_distortion(points, k1=k1_pincushion, k2=k2_pincushion, cx=cx, cy=cy)
        axes[2].plot(distorted[:, 0], distorted[:, 1], 'lime', linewidth=2.5, alpha=0.9)
    for x_val in np.linspace(0, width, 16):
        y_line = np.linspace(0, height, 200)
        x_line = np.full_like(y_line, x_val)
        points = np.column_stack([x_line, y_line])
        distorted = apply_radial_distortion(points, k1=k1_pincushion, k2=k2_pincushion, cx=cx, cy=cy)
        axes[2].plot(distorted[:, 0], distorted[:, 1], 'lime', linewidth=2.5, alpha=0.9)
    axes[2].set_title(f'Distorsión Cojín\n(k1={k1_pincushion}, efecto compresión)', 
                      fontsize=13, fontweight='bold')
    axes[2].set_xlim(0, width)
    axes[2].set_ylim(height, 0)
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('output_camera_distortion.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_camera_distortion.png")
    
    # 2. Variación de distancia focal
    print("\n2. Variación de Distancia Focal")
    print("-" * 70)
    
    K_original = create_camera_matrix(focal_length=800, cx=width/2, cy=height/2)
    print(f"   • Matriz K original (f=800):")
    print(f"     fx={K_original[0,0]:.1f}, fy={K_original[1,1]:.1f}, cx={K_original[0,2]:.1f}, cy={K_original[1,2]:.1f}")
    
    K_wide = vary_focal_length(K_original, focal_length_new=400)
    K_tele = vary_focal_length(K_original, focal_length_new=1600)
    
    print(f"   • Gran angular (f=400): fx={K_wide[0,0]:.1f}")
    print(f"   • Telefoto (f=1600): fx={K_tele[0,0]:.1f}")
    print("   ✓ Variación de distancia focal completada")


def demo_color_module(image_path):
    """
    Demuestra las funcionalidades del módulo color.py:
    1. Conversión RGB → HSV
    2. Conversión RGB → LAB
    3. Histograma de colores
    4. Cuantización (256, 64, 16)
    5. Reducción de peso
    """
    print("\n" + "="*70)
    print("MÓDULO COLOR.PY - Espacios de Color y Cuantización")
    print("="*70)
    
    img = load_image(image_path)
    print(f"\nImagen cargada: {os.path.basename(image_path)}")
    print(f"Dimensiones: {img.shape[1]}×{img.shape[0]}")
    
    # 1. Conversión RGB → HSV
    print("\n1. Conversión RGB → HSV")
    print("-" * 70)
    
    img_normalized = img / 255.0
    hsv = rgb_to_hsv(img_normalized)
    
    print(f"   • Rangos HSV:")
    print(f"     - H (Hue):        [{hsv[:,:,0].min():.3f}, {hsv[:,:,0].max():.3f}]")
    print(f"     - S (Saturation): [{hsv[:,:,1].min():.3f}, {hsv[:,:,1].max():.3f}]")
    print(f"     - V (Value):      [{hsv[:,:,2].min():.3f}, {hsv[:,:,2].max():.3f}]")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    axes[0, 0].imshow(img)
    axes[0, 0].set_title('Original (RGB)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(hsv[:,:,0], cmap='hsv')
    axes[0, 1].set_title('Canal H (Hue/Matiz)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(hsv[:,:,1], cmap='gray')
    axes[1, 0].set_title('Canal S (Saturación)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(hsv[:,:,2], cmap='gray')
    axes[1, 1].set_title('Canal V (Valor/Brillo)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('output_color_hsv.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_color_hsv.png")
    
    # 2. Conversión RGB → LAB
    print("\n2. Conversión RGB → LAB")
    print("-" * 70)
    
    lab = rgb_to_lab(img_normalized)
    
    print(f"   • Rangos LAB:")
    print(f"     - L (Luminosidad): [{lab[:,:,0].min():.1f}, {lab[:,:,0].max():.1f}]")
    print(f"     - a (Verde-Rojo):  [{lab[:,:,1].min():.1f}, {lab[:,:,1].max():.1f}]")
    print(f"     - b (Azul-Amarillo): [{lab[:,:,2].min():.1f}, {lab[:,:,2].max():.1f}]")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    axes[0, 0].imshow(img)
    axes[0, 0].set_title('Original (RGB)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(lab[:,:,0], cmap='gray')
    axes[0, 1].set_title('Canal L (Luminosidad)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(lab[:,:,1], cmap='RdYlGn_r')
    axes[1, 0].set_title('Canal a (Verde ← → Rojo)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(lab[:,:,2], cmap='RdYlBu')
    axes[1, 1].set_title('Canal b (Azul ← → Amarillo)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('output_color_lab.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_color_lab.png")
    
    # 3. Histograma
    print("\n3. Histograma de Colores")
    print("-" * 70)
    
    fig = plot_color_histogram(img, bins=256, title=f'Histograma - {os.path.basename(image_path)}')
    fig.savefig('output_color_histogram.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_color_histogram.png")
    
    # 4. Cuantización
    print("\n4. Cuantización Simple (256, 64, 16 colores)")
    print("-" * 70)
    
    img_256 = quantize_colors(img, n_colors=256)
    img_64 = quantize_colors(img, n_colors=64)
    img_16 = quantize_colors(img, n_colors=16)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    
    axes[0, 0].imshow(img)
    axes[0, 0].set_title('Original (16M colores)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img_256)
    axes[0, 1].set_title('256 colores', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(img_64)
    axes[1, 0].set_title('64 colores', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img_16)
    axes[1, 1].set_title('16 colores', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('output_color_quantization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_color_quantization.png")
    
    # 5. Reducción de peso
    print("\n5. Reducción de Peso de Imagen")
    print("-" * 70)
    
    for n_colors in [256, 64, 16]:
        _, original_kb, quantized_kb = reduce_image_size_by_quantization(img, n_colors=n_colors)
        reduction_pct = (1 - quantized_kb / original_kb) * 100
        
        print(f"   • {n_colors} colores:")
        print(f"     - Original:   {original_kb:.2f} KB")
        print(f"     - Cuantizado: {quantized_kb:.2f} KB")
        print(f"     - Reducción:  {reduction_pct:.1f}%")


def demo_filters_module(image_path):
    """
    Demuestra las funcionalidades del módulo filters.py:
    1. Convolución genérica
    2. Sobel X y Y
    3. Canny
    4. Laplaciano
    """
    print("\n" + "="*70)
    print("MÓDULO FILTERS.PY - Filtros y Detección de Bordes")
    print("="*70)
    
    img = load_image(image_path)
    img_gray = np.mean(img, axis=2).astype(np.uint8)
    
    print(f"\nImagen cargada: {os.path.basename(image_path)}")
    print(f"Dimensiones: {img.shape[1]}×{img.shape[0]}")
    
    # 1. Convolución genérica
    print("\n1. Convolución Genérica")
    print("-" * 70)
    
    kernel_blur = np.ones((5, 5)) / 25
    img_blurred = convolve2d(img_gray, kernel_blur, padding='same')
    
    print(f"   • Kernel de desenfoque: {kernel_blur.shape}")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].imshow(img_gray, cmap='gray')
    axes[0].set_title('Original', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(img_blurred, cmap='gray')
    axes[1].set_title('Convolución (blur 5×5)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('output_filters_convolution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_filters_convolution.png")
    
    # 2. Sobel X y Y
    print("\n2. Filtro Sobel en X y en Y")
    print("-" * 70)
    
    edges_x = sobel_x(img_gray)
    edges_y = sobel_y(img_gray)
    
    print(f"   • Sobel X: rango [{edges_x.min():.1f}, {edges_x.max():.1f}]")
    print(f"   • Sobel Y: rango [{edges_y.min():.1f}, {edges_y.max():.1f}]")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(img_gray, cmap='gray')
    axes[0].set_title('Original', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(np.abs(edges_x), cmap='gray')
    axes[1].set_title('Sobel X (bordes verticales)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(np.abs(edges_y), cmap='gray')
    axes[2].set_title('Sobel Y (bordes horizontales)', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('output_filters_sobel.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_filters_sobel.png")
    
    # 3. Canny
    print("\n3. Detector de Bordes de Canny")
    print("-" * 70)
    
    edges_canny_strict = canny_edge_detection(img_gray, low_threshold=80, high_threshold=150)
    edges_canny_normal = canny_edge_detection(img_gray, low_threshold=50, high_threshold=100)
    edges_canny_permissive = canny_edge_detection(img_gray, low_threshold=30, high_threshold=60)
    
    print(f"   • Canny estricto (80/150): {np.sum(edges_canny_strict == 255)} píxeles")
    print(f"   • Canny normal (50/100):   {np.sum(edges_canny_normal == 255)} píxeles")
    print(f"   • Canny permisivo (30/60): {np.sum(edges_canny_permissive == 255)} píxeles")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    
    axes[0, 0].imshow(img_gray, cmap='gray')
    axes[0, 0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(edges_canny_strict, cmap='gray')
    axes[0, 1].set_title('Canny Estricto (80/150)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(edges_canny_normal, cmap='gray')
    axes[1, 0].set_title('Canny Normal (50/100)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(edges_canny_permissive, cmap='gray')
    axes[1, 1].set_title('Canny Permisivo (30/60)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('output_filters_canny.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_filters_canny.png")
    
    # 4. Laplaciano
    print("\n4. Filtro Laplaciano")
    print("-" * 70)
    
    edges_laplacian = laplacian(img_gray)
    
    print(f"   • Laplaciano: rango [{edges_laplacian.min():.1f}, {edges_laplacian.max():.1f}]")
    print(f"\n   • ¿Qué resalta el Laplaciano?")
    print(f"     - Bordes en TODAS las direcciones (isotrópico)")
    print(f"     - Líneas delgadas y texturas finas")
    print(f"     - Esquinas y puntos")
    print(f"     - Regiones de cambio rápido en intensidad")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(img_gray, cmap='gray')
    axes[0].set_title('Original', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(edges_laplacian, cmap='gray')
    axes[1].set_title('Laplaciano (valores crudos)', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    laplacian_thresh = (np.abs(edges_laplacian) > 50).astype(np.uint8) * 255
    axes[2].imshow(laplacian_thresh, cmap='gray')
    axes[2].set_title('Laplaciano Umbralizado', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('output_filters_laplacian.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Guardado: output_filters_laplacian.png")


def main():
    """Función principal."""
    print("\n" + "="*70)
    print("TALLER DE COMPUTER VISION")
    print("Demostración con Imágenes Reales")
    print("="*70)
    
    # Verificar argumentos
    if len(sys.argv) != 3:
        print("\nUso: python main.py <imagen1> <imagen2>")
        print("\nEjemplo:")
        print("  python main.py data/ejemplo1.jpg data/ejemplo2.png")
        print("\nUsando imágenes por defecto...")
        
        # Usar imágenes por defecto si existen
        default_images = ['data/ejemplo1.jpg', 'data/ejemplo2.png']
        if all(os.path.exists(img) for img in default_images):
            image1, image2 = default_images
        else:
            print("\n❌ ERROR: No se encontraron imágenes por defecto.")
            print("Por favor, proporciona dos imágenes:")
            print("  python main.py <ruta_imagen1> <ruta_imagen2>")
            sys.exit(1)
    else:
        image1, image2 = sys.argv[1], sys.argv[2]
    
    # Verificar que existen las imágenes
    for img_path in [image1, image2]:
        if not os.path.exists(img_path):
            print(f"\n❌ ERROR: No se encuentra la imagen: {img_path}")
            sys.exit(1)
    
    print(f"\n📁 Imagen 1: {image1}")
    print(f"📁 Imagen 2: {image2}")
    
    # Ejecutar demos
    demo_camera_module(image1)
    demo_color_module(image1)
    demo_filters_module(image2)
    
    # Resumen
    print("\n" + "="*70)
    print("ARCHIVOS GENERADOS")
    print("="*70)
    
    outputs = [
        "output_camera_distortion.png",
        "output_color_hsv.png",
        "output_color_lab.png",
        "output_color_histogram.png",
        "output_color_quantization.png",
        "output_filters_convolution.png",
        "output_filters_sobel.png",
        "output_filters_canny.png",
        "output_filters_laplacian.png"
    ]
    
    print("\n✓ Salidas generadas:")
    for i, filename in enumerate(outputs, 1):
        print(f"   {i}. {filename}")
    
    print("\n" + "="*70)
    print("✓ DEMOSTRACIÓN COMPLETADA")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
