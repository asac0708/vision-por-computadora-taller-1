# Computer Vision Taller

Librería de visión por computador implementada en Python que incluye módulos para procesamiento de imágenes, espacios de color y detección de bordes.

## Estructura del Proyecto

```
computer-vision-taller/
│
├── cvtools/                 # Librería principal
│   ├── __init__.py
│   ├── camera.py           # Modelo de cámara y proyecciones
│   ├── color.py            # Espacios de color y cuantización
│   └── filters.py          # Convoluciones y filtros clásicos
│
├── tests/                   # Tests unitarios por módulo
│   ├── test_camera.py
│   ├── test_color.py
│   └── test_filters.py
│
├── data/                    # Carpeta con imágenes de prueba
│   ├── ejemplo1.jpg
│   └── ejemplo2.png
│
├── main.py                  # Script demostrativo
├── README.md               # Este archivo
└── requirements.txt        # Librerías necesarias
```

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

### Ejecutar demostración con imágenes propias

```bash
python main.py data/tu_imagen1.jpg data/tu_imagen2.png
```

### Usar la librería en tu código

```python
from cvtools.camera import apply_radial_distortion, create_camera_matrix
from cvtools.color import rgb_to_hsv, quantize_colors
from cvtools.filters import sobel_x, canny_edge_detection

# Distorsión radial
points_distorted = apply_radial_distortion(points, k1=-0.0002, k2=0.00001)

# Conversión de espacios de color
hsv_image = rgb_to_hsv(rgb_image)

# Detección de bordes
edges = canny_edge_detection(image, low_threshold=50, high_threshold=100)
```

## Módulos

### camera.py - Parámetros de Cámara
- `apply_radial_distortion()`: Aplica distorsión radial con k1, k2
- `create_camera_matrix()`: Crea matriz intrínseca K
- `vary_focal_length()`: Modifica la distancia focal

### color.py - Espacios de Color
- `rgb_to_hsv()`: Conversión RGB → HSV
- `rgb_to_lab()`: Conversión RGB → LAB
- `calculate_color_histogram()`: Calcula histograma por canal
- `quantize_colors()`: Cuantización a N colores
- `reduce_image_size_by_quantization()`: Reduce peso de imagen

### filters.py - Filtros y Bordes
- `convolve2d()`: Convolución 2D genérica
- `sobel_x()`, `sobel_y()`: Filtros Sobel
- `canny_edge_detection()`: Detector de Canny
- `laplacian()`: Filtro Laplaciano

## Tests

Ejecutar todos los tests:

```bash
cd tests
python test_camera.py
python test_color.py
python test_filters.py
```

## Resultados

Al ejecutar `main.py`, se generan 9 imágenes de salida:
1. `output_camera_distortion.png` - Distorsión radial
2. `output_color_hsv.png` - Canales HSV
3. `output_color_lab.png` - Canales LAB
4. `output_color_histogram.png` - Histograma RGB
5. `output_color_quantization.png` - Cuantización 256/64/16
6. `output_filters_convolution.png` - Convolución
7. `output_filters_sobel.png` - Sobel X/Y
8. `output_filters_canny.png` - Canny
9. `output_filters_laplacian.png` - Laplaciano

## Autor

Computer Vision Taller
