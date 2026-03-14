"""
Módulo camera.py - Parámetros y Distorsiones de Cámara
========================================================

Este módulo implementa funciones para:
1. Aplicar distorsión radial a puntos proyectados
2. Variar la distancia focal y otros parámetros intrínsecos
3. Trabajar con matrices de calibración de cámara

Autor: Computer Vision Taller
"""

import numpy as np
from typing import Tuple, Optional, Union


def apply_radial_distortion(
    points: np.ndarray,
    k1: float = 0.0,
    k2: float = 0.0,
    cx: float = 0.0,
    cy: float = 0.0
) -> np.ndarray:
    """
    Aplica distorsión radial a un conjunto de puntos 2D.
    
    La distorsión radial sigue el modelo:
    x_distorted = x_undistorted * (1 + k1*r² + k2*r⁴)
    y_distorted = y_undistorted * (1 + k1*r² + k2*r⁴)
    
    donde r² = (x - cx)² + (y - cy)²
    
    Parameters
    ----------
    points : np.ndarray
        Array de puntos 2D con shape (N, 2) o (2,)
        Cada fila es [x, y]
    k1 : float, optional
        Coeficiente de distorsión radial de segundo orden (default: 0.0)
        Valores típicos: -0.5 a 0.5
    k2 : float, optional
        Coeficiente de distorsión radial de cuarto orden (default: 0.0)
        Valores típicos: -0.1 a 0.1
    cx : float, optional
        Coordenada x del centro de distorsión (default: 0.0)
    cy : float, optional
        Coordenada y del centro de distorsión (default: 0.0)
    
    Returns
    -------
    np.ndarray
        Puntos distorsionados con la misma shape que la entrada
    
    Examples
    --------
    >>> points = np.array([[100, 100], [200, 150], [300, 200]])
    >>> distorted = apply_radial_distortion(points, k1=0.1, k2=0.01, cx=320, cy=240)
    >>> print(distorted.shape)
    (3, 2)
    
    >>> # Un solo punto
    >>> point = np.array([150, 150])
    >>> distorted_point = apply_radial_distortion(point, k1=-0.2)
    """
    # Convertir a numpy array y asegurar tipo float
    points = np.asarray(points, dtype=np.float64)
    
    # Manejar el caso de un solo punto (shape (2,))
    single_point = False
    if points.ndim == 1:
        if len(points) != 2:
            raise ValueError("Un punto debe tener exactamente 2 coordenadas [x, y]")
        points = points.reshape(1, 2)
        single_point = True
    
    # Validar shape
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points debe tener shape (N, 2) o (2,), recibido: {points.shape}")
    
    # Extraer coordenadas
    x = points[:, 0]
    y = points[:, 1]
    
    # Calcular coordenadas relativas al centro de distorsión
    x_centered = x - cx
    y_centered = y - cy
    
    # Calcular radio al cuadrado
    r_squared = x_centered**2 + y_centered**2
    
    # Calcular factor de distorsión radial
    # factor = 1 + k1*r² + k2*r⁴
    r_4th = r_squared * r_squared
    distortion_factor = 1.0 + k1 * r_squared + k2 * r_4th
    
    # Aplicar distorsión
    x_distorted = cx + x_centered * distortion_factor
    y_distorted = cy + y_centered * distortion_factor
    
    # Combinar resultados
    distorted_points = np.column_stack([x_distorted, y_distorted])
    
    # Si era un solo punto, devolver en formato original
    if single_point:
        distorted_points = distorted_points.reshape(2)
    
    return distorted_points


def apply_radial_distortion_to_image(
    image: np.ndarray,
    k1: float = 0.0,
    k2: float = 0.0,
    cx: Optional[float] = None,
    cy: Optional[float] = None
) -> np.ndarray:
    """
    Aplica distorsión radial a una imagen completa.
    
    Esta función distorsiona cada píxel de la imagen usando interpolación bilineal
    para obtener un resultado suave y de alta calidad.
    
    Parameters
    ----------
    image : np.ndarray
        Imagen de entrada con shape (H, W) o (H, W, C)
    k1 : float, optional
        Coeficiente de distorsión radial de segundo orden
        k1 < 0: distorsión de barril (ojo de pez)
        k1 > 0: distorsión de cojín (compresión)
    k2 : float, optional
        Coeficiente de distorsión radial de cuarto orden
    cx : float, optional
        Coordenada x del centro. Si None, usa el centro de la imagen
    cy : float, optional
        Coordenada y del centro. Si None, usa el centro de la imagen
    
    Returns
    -------
    np.ndarray
        Imagen distorsionada con la misma shape que la entrada
    
    Examples
    --------
    >>> img = np.random.rand(480, 640, 3) * 255
    >>> img_barrel = apply_radial_distortion_to_image(img, k1=-0.3)
    >>> img_pincushion = apply_radial_distortion_to_image(img, k1=0.3)
    """
    altura, ancho = image.shape[:2]
    
    # Usar centro de la imagen si no se especifica
    if cx is None:
        cx = ancho / 2.0
    if cy is None:
        cy = altura / 2.0
    
    # Crear arrays de coordenadas
    x, y = np.meshgrid(np.arange(ancho), np.arange(altura))
    
    # Normalizar coordenadas
    x_norm = (x - cx) / cx
    y_norm = (y - cy) / cy
    
    # Calcular radio desde el centro
    r = np.sqrt(x_norm**2 + y_norm**2)
    
    # Aplicar distorsión radial
    r_squared = r**2
    r_4th = r_squared * r_squared
    r_distorted = r * (1.0 + k1 * r_squared + k2 * r_4th)
    
    # Calcular ángulo
    theta = np.arctan2(y_norm, x_norm)
    
    # Calcular nuevas coordenadas
    x_dist = r_distorted * np.cos(theta)
    y_dist = r_distorted * np.sin(theta)
    
    # Desnormalizar coordenadas
    x_new = x_dist * cx + cx
    y_new = y_dist * cy + cy
    
    # Asegurar que las coordenadas estén dentro de los límites
    x_new = np.clip(x_new, 0, ancho - 1).astype(np.float32)
    y_new = np.clip(y_new, 0, altura - 1).astype(np.float32)
    
    # Interpolación bilineal
    x0 = np.floor(x_new).astype(int)
    x1 = np.clip(x0 + 1, 0, ancho - 1)
    y0 = np.floor(y_new).astype(int)
    y1 = np.clip(y0 + 1, 0, altura - 1)
    
    # Pesos para interpolación
    wx = x_new - x0
    wy = y_new - y0
    
    # Interpolación bilineal para cada canal
    if len(image.shape) == 3:  # Imagen a color
        imagen_dist = np.zeros_like(image)
        for c in range(image.shape[2]):
            imagen_dist[:, :, c] = (
                image[y0, x0, c] * (1 - wx) * (1 - wy) +
                image[y0, x1, c] * wx * (1 - wy) +
                image[y1, x0, c] * (1 - wx) * wy +
                image[y1, x1, c] * wx * wy
            )
    else:  # Imagen en escala de grises
        imagen_dist = (
            image[y0, x0] * (1 - wx) * (1 - wy) +
            image[y0, x1] * wx * (1 - wy) +
            image[y1, x0] * (1 - wx) * wy +
            image[y1, x1] * wx * wy
        )
    
    return imagen_dist.astype(image.dtype)


def create_camera_matrix(
    focal_length: float,
    cx: float,
    cy: float,
    aspect_ratio: float = 1.0
) -> np.ndarray:
    """
    Crea una matriz intrínseca de cámara (matriz K).
    
    La matriz K tiene la forma:
    [fx  0   cx]
    [0   fy  cy]
    [0   0   1 ]
    
    donde fx = focal_length, fy = focal_length / aspect_ratio
    
    Parameters
    ----------
    focal_length : float
        Distancia focal en píxeles (fx)
    cx : float
        Coordenada x del punto principal
    cy : float
        Coordenada y del punto principal
    aspect_ratio : float, optional
        Relación de aspecto de los píxeles (default: 1.0)
        aspect_ratio = fx / fy
    
    Returns
    -------
    np.ndarray
        Matriz intrínseca 3x3
    
    Examples
    --------
    >>> K = create_camera_matrix(focal_length=800, cx=320, cy=240)
    >>> print(K)
    [[800.   0. 320.]
     [  0. 800. 240.]
     [  0.   0.   1.]]
    """
    fx = focal_length
    fy = focal_length / aspect_ratio
    
    K = np.array([
        [fx,  0,  cx],
        [0,  fy,  cy],
        [0,   0,   1]
    ], dtype=np.float64)
    
    return K


def vary_focal_length(
    K: np.ndarray,
    focal_length_new: float
) -> np.ndarray:
    """
    Varía la distancia focal de una matriz de cámara existente.
    
    Mantiene el punto principal (cx, cy) y la relación de aspecto,
    pero cambia la distancia focal.
    
    Parameters
    ----------
    K : np.ndarray
        Matriz intrínseca actual (3x3)
    focal_length_new : float
        Nueva distancia focal en píxeles
    
    Returns
    -------
    np.ndarray
        Nueva matriz intrínseca con distancia focal modificada
    
    Examples
    --------
    >>> K_old = create_camera_matrix(800, 320, 240)
    >>> K_new = vary_focal_length(K_old, 1000)
    >>> print(K_new[0, 0])  # Nueva fx
    1000.0
    """
    # Extraer parámetros actuales
    fx_old = K[0, 0]
    fy_old = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    # Calcular relación de aspecto actual
    aspect_ratio = fx_old / fy_old if fy_old != 0 else 1.0
    
    # Crear nueva matriz con la nueva distancia focal
    K_new = create_camera_matrix(focal_length_new, cx, cy, aspect_ratio)
    
    return K_new


def project_points_3d_to_2d(
    points_3d: np.ndarray,
    K: np.ndarray,
    apply_distortion: bool = False,
    k1: float = 0.0,
    k2: float = 0.0
) -> np.ndarray:
    """
    Proyecta puntos 3D al plano de imagen 2D usando la matriz de cámara.
    
    Opcionalmente aplica distorsión radial a los puntos proyectados.
    
    Parameters
    ----------
    points_3d : np.ndarray
        Puntos 3D con shape (N, 3), cada fila es [X, Y, Z]
    K : np.ndarray
        Matriz intrínseca de cámara (3x3)
    apply_distortion : bool, optional
        Si True, aplica distorsión radial (default: False)
    k1, k2 : float, optional
        Coeficientes de distorsión radial
    
    Returns
    -------
    np.ndarray
        Puntos 2D proyectados con shape (N, 2)
    
    Examples
    --------
    >>> points_3d = np.array([[1, 2, 5], [0, 0, 10], [-1, 1, 3]])
    >>> K = create_camera_matrix(800, 320, 240)
    >>> points_2d = project_points_3d_to_2d(points_3d, K)
    """
    points_3d = np.asarray(points_3d, dtype=np.float64)
    
    if points_3d.ndim == 1:
        points_3d = points_3d.reshape(1, 3)
    
    if points_3d.shape[1] != 3:
        raise ValueError(f"points_3d debe tener 3 coordenadas [X, Y, Z], shape: {points_3d.shape}")
    
    # Separar coordenadas
    X = points_3d[:, 0]
    Y = points_3d[:, 1]
    Z = points_3d[:, 2]
    
    # Evitar división por cero
    Z = np.where(Z == 0, 1e-10, Z)
    
    # Proyección perspectiva (normalizada)
    x_normalized = X / Z
    y_normalized = Y / Z
    
    points_normalized = np.column_stack([x_normalized, y_normalized])
    
    # Aplicar distorsión si se solicita
    if apply_distortion:
        cx = K[0, 2]
        cy = K[1, 2]
        # La distorsión se aplica en coordenadas normalizadas
        points_normalized = apply_radial_distortion(
            points_normalized, k1, k2, cx=0, cy=0
        )
    
    # Convertir a coordenadas de píxel usando la matriz K
    # [u, v, 1]^T = K * [x_norm, y_norm, 1]^T
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    u = fx * points_normalized[:, 0] + cx
    v = fy * points_normalized[:, 1] + cy
    
    points_2d = np.column_stack([u, v])
    
    return points_2d


def get_field_of_view(
    focal_length: float,
    sensor_size: float
) -> float:
    """
    Calcula el campo de visión (FOV) en grados.
    
    Parameters
    ----------
    focal_length : float
        Distancia focal en píxeles
    sensor_size : float
        Tamaño del sensor en píxeles (ancho o alto)
    
    Returns
    -------
    float
        Campo de visión en grados
    
    Examples
    --------
    >>> fov = get_field_of_view(focal_length=800, sensor_size=640)
    >>> print(f"FOV: {fov:.2f} grados")
    """
    fov_radians = 2 * np.arctan(sensor_size / (2 * focal_length))
    fov_degrees = np.degrees(fov_radians)
    return fov_degrees


# ============================================================================
# FUNCIONES DE UTILIDAD Y TESTING
# ============================================================================

def visualize_distortion_effect(
    grid_size: Tuple[int, int] = (20, 20),
    image_size: Tuple[int, int] = (640, 480),
    k1: float = 0.2,
    k2: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Genera una grilla regular de puntos y su versión distorsionada para visualización.
    
    Parameters
    ----------
    grid_size : tuple
        Número de puntos en la grilla (nx, ny)
    image_size : tuple
        Tamaño de la imagen (ancho, alto)
    k1, k2 : float
        Coeficientes de distorsión
    
    Returns
    -------
    tuple of np.ndarray
        (puntos_originales, puntos_distorsionados), cada uno con shape (N, 2)
    """
    width, height = image_size
    nx, ny = grid_size
    
    # Crear grilla regular
    x = np.linspace(0, width, nx)
    y = np.linspace(0, height, ny)
    xx, yy = np.meshgrid(x, y)
    
    # Convertir a array de puntos
    points_original = np.column_stack([xx.ravel(), yy.ravel()])
    
    # Aplicar distorsión con centro en el centro de la imagen
    cx, cy = width / 2, height / 2
    points_distorted = apply_radial_distortion(
        points_original, k1=k1, k2=k2, cx=cx, cy=cy
    )
    
    return points_original, points_distorted


if __name__ == "__main__":
    """
    Ejemplos de uso y pruebas básicas del módulo.
    """
    print("=" * 70)
    print("MÓDULO CAMERA.PY - PRUEBAS Y EJEMPLOS")
    print("=" * 70)
    
    # 1. Prueba de distorsión radial
    print("\n1. Distorsión Radial en puntos")
    print("-" * 70)
    # Usar puntos moderadamente cercanos al centro
    points = np.array([
        [280, 200],
        [320, 240],
        [360, 280],
        [250, 150],
        [390, 330]
    ])
    
    print(f"Puntos originales:\n{points}")
    
    # Coeficientes muy pequeños para estabilidad
    k1_test, k2_test = -0.00005, 0.000005
    distorted = apply_radial_distortion(points, k1=k1_test, k2=k2_test, cx=320, cy=240)
    print(f"\nPuntos con distorsión (k1={k1_test}, k2={k2_test}):\n{distorted}")
    
    # Verificar que se puede recuperar
    recovered = remove_radial_distortion(distorted, k1=k1_test, k2=k2_test, cx=320, cy=240)
    print(f"\nPuntos recuperados:\n{recovered}")
    error = np.max(np.abs(points - recovered))
    if not np.isnan(error):
        print(f"Error máximo: {error:.8f} píxeles")
    
    # Ejemplo simple: solo cerca del centro
    print(f"\nEjemplo simple - punto cerca del centro:")
    pt_simple = np.array([350, 270])
    pt_dist = apply_radial_distortion(pt_simple, k1=-0.0001, k2=0, cx=320, cy=240)
    print(f"Original: {pt_simple} → Distorsionado: {pt_dist}")
    
    # 2. Matriz de cámara
    print("\n2. Matriz Intrínseca de Cámara")
    print("-" * 70)
    K = create_camera_matrix(focal_length=800, cx=320, cy=240)
    print(f"Matriz K (f=800px):\n{K}")
    
    # 3. Variar distancia focal
    print("\n3. Variación de Distancia Focal")
    print("-" * 70)
    K_new = vary_focal_length(K, focal_length_new=1200)
    print(f"Nueva matriz K (f=1200px):\n{K_new}")
    
    # 4. Proyección 3D a 2D
    print("\n4. Proyección 3D → 2D")
    print("-" * 70)
    points_3d = np.array([
        [0, 0, 5],
        [1, 1, 5],
        [-1, 2, 10]
    ])
    print(f"Puntos 3D:\n{points_3d}")
    
    points_2d = project_points_3d_to_2d(points_3d, K)
    print(f"\nPuntos 2D proyectados:\n{points_2d}")
    
    points_2d_dist = project_points_3d_to_2d(
        points_3d, K, apply_distortion=True, k1=0.1, k2=0.01
    )
    print(f"\nPuntos 2D con distorsión:\n{points_2d_dist}")
    
    # 5. Campo de visión
    print("\n5. Campo de Visión")
    print("-" * 70)
    fov_h = get_field_of_view(focal_length=800, sensor_size=640)
    fov_v = get_field_of_view(focal_length=800, sensor_size=480)
    print(f"FOV horizontal: {fov_h:.2f}°")
    print(f"FOV vertical: {fov_v:.2f}°")
    
    print("\n" + "=" * 70)
    print("PRUEBAS COMPLETADAS")
    print("=" * 70)
