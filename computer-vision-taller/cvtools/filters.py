"""
Módulo filters.py - Filtros y Detección de Bordes
===================================================

Funciones para aplicar filtros de convolución, detección de bordes (Sobel, Canny, Laplaciano).

Autor: Computer Vision Taller
"""

import numpy as np
from typing import Tuple, Optional, Union


def convolve2d(
    image: np.ndarray,
    kernel: np.ndarray,
    padding: str = 'same',
    stride: int = 1
) -> np.ndarray:
    """
    Aplica convolución 2D genérica a una imagen con un kernel.
    
    La convolución es una operación fundamental en procesamiento de imágenes
    que aplica un filtro (kernel) deslizándolo sobre la imagen.
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada con shape (H, W) para escala de grises
        o (H, W, C) para imágenes con múltiples canales
    kernel : np.ndarray
        Kernel de convolución con shape (kH, kW)
    padding : str, optional
        Tipo de padding: 'same' (mantiene tamaño), 'valid' (sin padding) (default: 'same')
    stride : int, optional
        Paso del kernel (default: 1)
    
    Returns
    -------
    np.ndarray
        Imagen convolucionada
    
    Examples
    --------
    >>> # Filtro de desenfoque 3x3
    >>> kernel = np.ones((3, 3)) / 9
    >>> blurred = convolve2d(image, kernel)
    
    >>> # Filtro Sobel horizontal
    >>> sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    >>> edges_x = convolve2d(image, sobel_x)
    """
    # Manejar imágenes con múltiples canales
    if image.ndim == 3:
        # Aplicar convolución a cada canal por separado
        channels = []
        for c in range(image.shape[2]):
            channels.append(convolve2d(image[:, :, c], kernel, padding, stride))
        return np.stack(channels, axis=2)
    
    # De aquí en adelante, trabajar con imagen 2D
    img = image.astype(np.float64)
    k = kernel.astype(np.float64)
    
    kh, kw = k.shape
    
    # Calcular padding
    if padding == 'same':
        pad_h = kh // 2
        pad_w = kw // 2
        img_padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    elif padding == 'valid':
        img_padded = img
    else:
        raise ValueError(f"padding debe ser 'same' o 'valid', recibido: {padding}")
    
    h_padded, w_padded = img_padded.shape
    
    # Calcular dimensiones de salida
    out_h = (h_padded - kh) // stride + 1
    out_w = (w_padded - kw) // stride + 1
    
    # Inicializar salida
    output = np.zeros((out_h, out_w), dtype=np.float64)
    
    # Aplicar convolución
    for i in range(0, out_h):
        for j in range(0, out_w):
            # Extraer región
            i_start = i * stride
            j_start = j * stride
            region = img_padded[i_start:i_start+kh, j_start:j_start+kw]
            
            # Aplicar kernel (multiplicación elemento a elemento y suma)
            output[i, j] = np.sum(region * k)
    
    return output


def sobel_x(image: np.ndarray) -> np.ndarray:
    """
    Aplica el filtro Sobel para detectar bordes verticales (gradiente en X).
    
    El filtro Sobel en X detecta cambios de intensidad en la dirección horizontal,
    resaltando bordes verticales (líneas que van de arriba hacia abajo).
    
    Kernel Sobel X:
    [[-1  0  1]
     [-2  0  2]
     [-1  0  1]]
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada (puede ser escala de grises o color)
    
    Returns
    -------
    np.ndarray
        Gradiente en X (bordes verticales resaltados)
    
    Examples
    --------
    >>> edges_x = sobel_x(image)
    >>> # Valores positivos: transición oscuro→claro (izquierda→derecha)
    >>> # Valores negativos: transición claro→oscuro (izquierda→derecha)
    """
    # Convertir a escala de grises si es necesario
    if image.ndim == 3:
        # Conversión simple a escala de grises (promedio de canales)
        img_gray = np.mean(image, axis=2)
    else:
        img_gray = image
    
    # Kernel Sobel X
    kernel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)
    
    # Aplicar convolución
    gradient_x = convolve2d(img_gray, kernel_x, padding='same')
    
    return gradient_x


def sobel_y(image: np.ndarray) -> np.ndarray:
    """
    Aplica el filtro Sobel para detectar bordes horizontales (gradiente en Y).
    
    El filtro Sobel en Y detecta cambios de intensidad en la dirección vertical,
    resaltando bordes horizontales (líneas que van de izquierda a derecha).
    
    Kernel Sobel Y:
    [[-1 -2 -1]
     [ 0  0  0]
     [ 1  2  1]]
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada (puede ser escala de grises o color)
    
    Returns
    -------
    np.ndarray
        Gradiente en Y (bordes horizontales resaltados)
    
    Examples
    --------
    >>> edges_y = sobel_y(image)
    >>> # Valores positivos: transición oscuro→claro (arriba→abajo)
    >>> # Valores negativos: transición claro→oscuro (arriba→abajo)
    """
    # Convertir a escala de grises si es necesario
    if image.ndim == 3:
        img_gray = np.mean(image, axis=2)
    else:
        img_gray = image
    
    # Kernel Sobel Y
    kernel_y = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float64)
    
    # Aplicar convolución
    gradient_y = convolve2d(img_gray, kernel_y, padding='same')
    
    return gradient_y


def sobel_magnitude(image: np.ndarray) -> np.ndarray:
    """
    Calcula la magnitud del gradiente combinando Sobel X y Sobel Y.
    
    Magnitud = sqrt(Gx² + Gy²)
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada
    
    Returns
    -------
    np.ndarray
        Magnitud del gradiente (todos los bordes resaltados)
    """
    gx = sobel_x(image)
    gy = sobel_y(image)
    
    magnitude = np.sqrt(gx**2 + gy**2)
    
    return magnitude


def canny_edge_detection(
    image: np.ndarray,
    low_threshold: float = 50,
    high_threshold: float = 150,
    kernel_size: int = 5,
    sigma: float = 1.4
) -> np.ndarray:
    """
    Detector de bordes de Canny (algoritmo multi-etapa).
    
    El detector de Canny es considerado uno de los mejores detectores de bordes.
    Proceso:
    1. Suavizado Gaussiano (reducir ruido)
    2. Cálculo de gradientes (Sobel)
    3. Supresión de no-máximos (adelgazar bordes)
    4. Umbral con histéresis (seleccionar bordes fuertes y débiles)
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada
    low_threshold : float, optional
        Umbral bajo para histéresis (default: 50)
    high_threshold : float, optional
        Umbral alto para histéresis (default: 150)
    kernel_size : int, optional
        Tamaño del kernel Gaussiano (default: 5)
    sigma : float, optional
        Desviación estándar del Gaussiano (default: 1.4)
    
    Returns
    -------
    np.ndarray
        Imagen binaria de bordes (0 o 255)
    
    Notes
    -----
    - low_threshold: píxeles con gradiente > low pueden ser bordes si están conectados a bordes fuertes
    - high_threshold: píxeles con gradiente > high son definitivamente bordes
    - Relación típica: high_threshold ≈ 2-3 × low_threshold
    
    Examples
    --------
    >>> edges = canny_edge_detection(image, low_threshold=50, high_threshold=150)
    >>> # Resultado: imagen binaria con bordes en blanco (255) sobre fondo negro (0)
    """
    # Convertir a escala de grises
    if image.ndim == 3:
        img_gray = np.mean(image, axis=2)
    else:
        img_gray = image.copy()
    
    # Paso 1: Suavizado Gaussiano
    gaussian_kernel = _create_gaussian_kernel(kernel_size, sigma)
    img_smoothed = convolve2d(img_gray, gaussian_kernel, padding='same')
    
    # Paso 2: Calcular gradientes
    gx = sobel_x(img_smoothed)
    gy = sobel_y(img_smoothed)
    
    magnitude = np.sqrt(gx**2 + gy**2)
    direction = np.arctan2(gy, gx)
    
    # Paso 3: Supresión de no-máximos
    suppressed = _non_maximum_suppression(magnitude, direction)
    
    # Paso 4: Umbral con histéresis
    edges = _hysteresis_threshold(suppressed, low_threshold, high_threshold)
    
    return edges


def _create_gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """
    Crea un kernel Gaussiano 2D.
    
    G(x, y) = (1 / 2πσ²) × exp(-(x² + y²) / 2σ²)
    """
    ax = np.arange(-size // 2 + 1., size // 2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    
    return kernel / np.sum(kernel)


def _non_maximum_suppression(magnitude: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """
    Supresión de no-máximos: adelgaza los bordes manteniendo solo los píxeles
    con máximo gradiente en la dirección perpendicular al borde.
    """
    h, w = magnitude.shape
    suppressed = np.zeros((h, w), dtype=np.float64)
    
    # Convertir ángulos a grados y normalizar a [0, 180]
    angle = direction * 180. / np.pi
    angle[angle < 0] += 180
    
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            # Determinar dirección del gradiente
            q = 255
            r = 255
            
            # Ángulo 0° (horizontal)
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = magnitude[i, j + 1]
                r = magnitude[i, j - 1]
            # Ángulo 45° (diagonal)
            elif 22.5 <= angle[i, j] < 67.5:
                q = magnitude[i + 1, j - 1]
                r = magnitude[i - 1, j + 1]
            # Ángulo 90° (vertical)
            elif 67.5 <= angle[i, j] < 112.5:
                q = magnitude[i + 1, j]
                r = magnitude[i - 1, j]
            # Ángulo 135° (diagonal)
            elif 112.5 <= angle[i, j] < 157.5:
                q = magnitude[i - 1, j - 1]
                r = magnitude[i + 1, j + 1]
            
            # Mantener solo si es máximo local
            if (magnitude[i, j] >= q) and (magnitude[i, j] >= r):
                suppressed[i, j] = magnitude[i, j]
            else:
                suppressed[i, j] = 0
    
    return suppressed


def _hysteresis_threshold(
    image: np.ndarray,
    low_threshold: float,
    high_threshold: float
) -> np.ndarray:
    """
    Umbral con histéresis: clasifica píxeles en bordes fuertes, débiles, y no-bordes.
    Luego conecta bordes débiles que están adyacentes a bordes fuertes.
    """
    h, w = image.shape
    
    # Clasificar píxeles
    strong = 255
    weak = 75
    
    result = np.zeros((h, w), dtype=np.uint8)
    
    # Píxeles con gradiente > high_threshold son bordes fuertes
    strong_i, strong_j = np.where(image >= high_threshold)
    
    # Píxeles con gradiente entre low y high son bordes débiles
    weak_i, weak_j = np.where((image >= low_threshold) & (image < high_threshold))
    
    result[strong_i, strong_j] = strong
    result[weak_i, weak_j] = weak
    
    # Conectar bordes débiles a bordes fuertes (seguimiento de bordes)
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if result[i, j] == weak:
                # Verificar si tiene un vecino fuerte
                if ((result[i + 1, j - 1] == strong) or (result[i + 1, j] == strong) or
                    (result[i + 1, j + 1] == strong) or (result[i, j - 1] == strong) or
                    (result[i, j + 1] == strong) or (result[i - 1, j - 1] == strong) or
                    (result[i - 1, j] == strong) or (result[i - 1, j + 1] == strong)):
                    result[i, j] = strong
                else:
                    result[i, j] = 0
    
    return result


def laplacian(image: np.ndarray) -> np.ndarray:
    """
    Aplica el filtro Laplaciano para detectar bordes.
    
    El Laplaciano es la segunda derivada de la imagen, calculada como:
    ∇²I = ∂²I/∂x² + ∂²I/∂y²
    
    Kernel Laplaciano (aproximación):
    [[ 0 -1  0]
     [-1  4 -1]
     [ 0 -1  0]]
    
    O versión que incluye diagonales:
    [[-1 -1 -1]
     [-1  8 -1]
     [-1 -1 -1]]
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada
    
    Returns
    -------
    np.ndarray
        Imagen con bordes resaltados
    
    Notes
    -----
    **¿Qué resalta el Laplaciano?**
    
    El Laplaciano resalta REGIONES DE CAMBIO RÁPIDO en la intensidad,
    específicamente:
    
    1. **Bordes**: Transiciones abruptas de intensidad (claro↔oscuro)
    2. **Líneas delgadas**: Estructuras de 1-2 píxeles de ancho
    3. **Esquinas y puntos**: Cambios en múltiples direcciones
    4. **Texturas finas**: Patrones de alta frecuencia
    
    **Características importantes:**
    - Es ISOTRÓPICO: detecta bordes en todas las direcciones por igual
      (no necesita aplicar filtros separados en X y Y)
    - Es SENSIBLE AL RUIDO: amplifica variaciones pequeñas
    - Produce RESPUESTA CERO en regiones uniformes
    - Los bordes aparecen como CRUCES POR CERO (cambio de signo)
    
    **Ventajas vs Sobel:**
    - Más simple (un solo filtro vs dos)
    - Detecta bordes en todas las direcciones simultáneamente
    
    **Desventajas vs Sobel:**
    - Más sensible al ruido
    - No proporciona dirección del borde
    - Puede producir dobles bordes (respuesta en ambos lados del borde)
    
    **Uso típico:**
    Se suele aplicar suavizado Gaussiano antes del Laplaciano
    (esto se conoce como LoG: Laplacian of Gaussian)
    
    Examples
    --------
    >>> # Aplicar Laplaciano directamente
    >>> edges = laplacian(image)
    
    >>> # Mejor: suavizar primero para reducir ruido
    >>> from filters import convolve2d
    >>> gaussian = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
    >>> smoothed = convolve2d(image, gaussian)
    >>> edges = laplacian(smoothed)
    """
    # Convertir a escala de grises si es necesario
    if image.ndim == 3:
        img_gray = np.mean(image, axis=2)
    else:
        img_gray = image
    
    # Kernel Laplaciano (incluye diagonales)
    kernel = np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=np.float64)
    
    # Aplicar convolución
    edges = convolve2d(img_gray, kernel, padding='same')
    
    return edges


def laplacian_of_gaussian(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0
) -> np.ndarray:
    """
    Aplica el filtro Laplaciano de Gaussiano (LoG).
    
    Combina suavizado Gaussiano con el Laplaciano para detectar bordes
    de forma más robusta al ruido.
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada
    kernel_size : int, optional
        Tamaño del kernel (default: 5)
    sigma : float, optional
        Desviación estándar del Gaussiano (default: 1.0)
    
    Returns
    -------
    np.ndarray
        Bordes detectados con LoG
    
    Notes
    -----
    El LoG es equivalente a:
    1. Aplicar Gaussiano para suavizar
    2. Aplicar Laplaciano para detectar bordes
    
    O de forma más eficiente:
    - Calcular la segunda derivada del Gaussiano directamente
    """
    # Convertir a escala de grises
    if image.ndim == 3:
        img_gray = np.mean(image, axis=2)
    else:
        img_gray = image
    
    # Paso 1: Suavizar con Gaussiano
    gaussian_kernel = _create_gaussian_kernel(kernel_size, sigma)
    smoothed = convolve2d(img_gray, gaussian_kernel, padding='same')
    
    # Paso 2: Aplicar Laplaciano
    edges = laplacian(smoothed)
    
    return edges


def gaussian_blur(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0
) -> np.ndarray:
    """
    Aplica desenfoque Gaussiano a una imagen.
    
    El filtro Gaussiano suaviza la imagen reduciendo el ruido y detalles finos.
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada
    kernel_size : int, optional
        Tamaño del kernel (debe ser impar) (default: 5)
    sigma : float, optional
        Desviación estándar (controla qué tan suave) (default: 1.0)
    
    Returns
    -------
    np.ndarray
        Imagen suavizada
    """
    kernel = _create_gaussian_kernel(kernel_size, sigma)
    blurred = convolve2d(image, kernel, padding='same')
    
    return blurred


def box_blur(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Aplica desenfoque de caja (promedio simple).
    
    Cada píxel se reemplaza por el promedio de sus vecinos.
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada
    kernel_size : int, optional
        Tamaño del kernel (default: 3)
    
    Returns
    -------
    np.ndarray
        Imagen suavizada
    """
    kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)
    blurred = convolve2d(image, kernel, padding='same')
    
    return blurred


def sharpen(image: np.ndarray) -> np.ndarray:
    """
    Aplica filtro de sharpening (nitidez) a una imagen.
    
    El filtro resalta bordes y detalles finos.
    
    Kernel:
    [[ 0 -1  0]
     [-1  5 -1]
     [ 0 -1  0]]
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada
    
    Returns
    -------
    np.ndarray
        Imagen con bordes realzados
    """
    kernel = np.array([
        [ 0, -1,  0],
        [-1,  5, -1],
        [ 0, -1,  0]
    ], dtype=np.float64)
    
    sharpened = convolve2d(image, kernel, padding='same')
    
    return sharpened
