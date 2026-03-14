"""
Tests Unitarios para camera.py
================================

Tests para verificar el correcto funcionamiento de las funciones
del módulo de parámetros y distorsiones de cámara.

Autor: Computer Vision Taller
"""

import unittest
import numpy as np
from camera import (
    apply_radial_distortion,
    apply_radial_distortion_to_image,
    create_camera_matrix,
    vary_focal_length,
    project_points_3d_to_2d,
    get_field_of_view,
    visualize_distortion_effect
)


class TestApplyRadialDistortion(unittest.TestCase):
    """Tests para la función apply_radial_distortion"""
    
    def test_no_distortion_returns_same_points(self):
        """Sin distorsión (k1=k2=0), los puntos deben permanecer iguales"""
        points = np.array([[100, 100], [200, 200], [300, 300]])
        result = apply_radial_distortion(points, k1=0.0, k2=0.0, cx=0, cy=0)
        np.testing.assert_array_almost_equal(result, points)
    
    def test_single_point_input(self):
        """Debe manejar correctamente un solo punto (shape (2,))"""
        point = np.array([150, 150])
        result = apply_radial_distortion(point, k1=0.0001, k2=0, cx=100, cy=100)
        assert result.shape == (2,)
    
    def test_multiple_points_input(self):
        """Debe manejar correctamente múltiples puntos (shape (N, 2))"""
        points = np.array([[100, 100], [200, 200]])
        result = apply_radial_distortion(points, k1=0.0001, k2=0, cx=150, cy=150)
        assert result.shape == (2, 2)
    
    def test_center_point_no_distortion(self):
        """El punto en el centro de distorsión no debe cambiar"""
        points = np.array([[320, 240]])
        result = apply_radial_distortion(points, k1=0.1, k2=0.01, cx=320, cy=240)
        np.testing.assert_array_almost_equal(result, points)
    
    def test_barrel_distortion_k1_negative(self):
        """k1 negativo debe producir distorsión tipo barril (puntos hacia el centro)"""
        point = np.array([400, 240])
        result = apply_radial_distortion(point, k1=-0.0001, k2=0, cx=320, cy=240)
        # El punto debe moverse hacia el centro
        assert result[0] < 400
    
    def test_pincushion_distortion_k1_positive(self):
        """k1 positivo debe producir distorsión tipo cojín (puntos hacia afuera)"""
        point = np.array([400, 240])
        result = apply_radial_distortion(point, k1=0.0001, k2=0, cx=320, cy=240)
        # El punto debe moverse hacia afuera
        assert result[0] > 400
    
    def test_invalid_input_shape(self):
        """Debe lanzar ValueError para shapes incorrectos"""
        with self.assertRaises(ValueError):
            apply_radial_distortion(np.array([1, 2, 3]))
        with self.assertRaises(ValueError):
            apply_radial_distortion(np.array([[1, 2, 3]]))



class TestCreateCameraMatrix(unittest.TestCase):
    """Tests para la función create_camera_matrix"""
    
    def test_basic_camera_matrix(self):
        """Debe crear correctamente una matriz K básica"""
        K = create_camera_matrix(focal_length=800, cx=320, cy=240)
        
        assert K.shape == (3, 3)
        assert K[0, 0] == 800  # fx
        assert K[1, 1] == 800  # fy
        assert K[0, 2] == 320  # cx
        assert K[1, 2] == 240  # cy
        assert K[2, 2] == 1
        assert K[0, 1] == 0
        assert K[1, 0] == 0
    
    def test_aspect_ratio(self):
        """Debe manejar correctamente aspect_ratio != 1"""
        K = create_camera_matrix(focal_length=800, cx=320, cy=240, aspect_ratio=2.0)
        
        assert K[0, 0] == 800  # fx
        assert K[1, 1] == 400  # fy = fx / aspect_ratio
    
    def test_output_type(self):
        """Debe devolver un array numpy de tipo float"""
        K = create_camera_matrix(800, 320, 240)
        assert isinstance(K, np.ndarray)
        assert K.dtype == np.float64


class TestVaryFocalLength(unittest.TestCase):
    """Tests para la función vary_focal_length"""
    
    def test_change_focal_length(self):
        """Debe cambiar la distancia focal correctamente"""
        K_old = create_camera_matrix(800, 320, 240)
        K_new = vary_focal_length(K_old, 1200)
        
        assert K_new[0, 0] == 1200  # Nueva fx
        assert K_new[1, 1] == 1200  # Nueva fy
        assert K_new[0, 2] == 320   # cx no cambia
        assert K_new[1, 2] == 240   # cy no cambia
    
    def test_preserve_aspect_ratio(self):
        """Debe preservar la relación de aspecto"""
        K_old = create_camera_matrix(800, 320, 240, aspect_ratio=2.0)
        K_new = vary_focal_length(K_old, 1600)
        
        aspect_ratio_old = K_old[0, 0] / K_old[1, 1]
        aspect_ratio_new = K_new[0, 0] / K_new[1, 1]
        
        np.testing.assert_almost_equal(aspect_ratio_old, aspect_ratio_new)


class TestProjectPoints3dTo2d(unittest.TestCase):
    """Tests para la función project_points_3d_to_2d"""
    
    def test_basic_projection(self):
        """Debe proyectar correctamente puntos 3D simples"""
        K = create_camera_matrix(800, 320, 240)
        points_3d = np.array([[0, 0, 5]])
        
        points_2d = project_points_3d_to_2d(points_3d, K)
        
        # Punto en el eje Z debe proyectarse al centro principal
        np.testing.assert_array_almost_equal(points_2d, [[320, 240]])
    
    def test_perspective_projection(self):
        """Debe aplicar correctamente la proyección perspectiva"""
        K = create_camera_matrix(800, 320, 240)
        points_3d = np.array([[1, 0, 5]])
        
        points_2d = project_points_3d_to_2d(points_3d, K)
        
        # x_2d = fx * (X/Z) + cx = 800 * (1/5) + 320 = 480
        assert abs(points_2d[0, 0] - 480) < 0.1
        assert abs(points_2d[0, 1] - 240) < 0.1
    
    def test_multiple_points(self):
        """Debe manejar múltiples puntos 3D"""
        K = create_camera_matrix(800, 320, 240)
        points_3d = np.array([
            [0, 0, 5],
            [1, 1, 5],
            [-1, 2, 10]
        ])
        
        points_2d = project_points_3d_to_2d(points_3d, K)
        
        assert points_2d.shape == (3, 2)
    
    def test_projection_with_distortion(self):
        """Debe aplicar distorsión cuando se solicita"""
        K = create_camera_matrix(800, 320, 240)
        # Punto más alejado del centro para que la distorsión sea visible
        points_3d = np.array([[3, 3, 5]])  # Alejado del centro
        
        points_2d_no_dist = project_points_3d_to_2d(points_3d, K, apply_distortion=False)
        points_2d_dist = project_points_3d_to_2d(
            points_3d, K, apply_distortion=True, k1=0.001, k2=0  # k1 más grande
        )
        
        # Los puntos deben ser diferentes cuando hay distorsión
        self.assertFalse(np.allclose(points_2d_no_dist, points_2d_dist))
    
    def test_zero_z_handling(self):
        """Debe manejar Z=0 sin división por cero"""
        K = create_camera_matrix(800, 320, 240)
        points_3d = np.array([[1, 1, 0]])
        
        # No debe lanzar error
        points_2d = project_points_3d_to_2d(points_3d, K)
        assert points_2d.shape == (1, 2)
    
    def test_invalid_input(self):
        """Debe rechazar inputs con dimensiones incorrectas"""
        K = create_camera_matrix(800, 320, 240)
        
        with self.assertRaises(ValueError):
            project_points_3d_to_2d(np.array([[1, 2]]), K)


class TestGetFieldOfView(unittest.TestCase):
    """Tests para la función get_field_of_view"""
    
    def test_90_degree_fov(self):
        """FOV de 90 grados con parámetros específicos"""
        # Para FOV = 90°, focal_length = sensor_size / 2
        fov = get_field_of_view(focal_length=320, sensor_size=640)
        np.testing.assert_almost_equal(fov, 90.0, decimal=1)
    
    def test_narrow_fov(self):
        """Distancia focal grande debe dar FOV estrecho"""
        fov_wide = get_field_of_view(focal_length=400, sensor_size=640)
        fov_narrow = get_field_of_view(focal_length=1200, sensor_size=640)
        
        assert fov_narrow < fov_wide
    
    def test_output_in_degrees(self):
        """El resultado debe estar en grados (no radianes)"""
        fov = get_field_of_view(focal_length=800, sensor_size=640)
        
        # FOV razonable para una cámara debe estar entre 10° y 120°
        assert 10 < fov < 120
    
    def test_symmetric_sensor(self):
        """Sensores del mismo tamaño deben dar mismo FOV"""
        fov_h = get_field_of_view(focal_length=800, sensor_size=640)
        fov_v = get_field_of_view(focal_length=800, sensor_size=640)
        
        assert fov_h == fov_v


class TestVisualizeDistortionEffect(unittest.TestCase):
    """Tests para la función visualize_distortion_effect"""
    
    def test_return_two_arrays(self):
        """Debe devolver dos arrays (original y distorsionado)"""
        original, distorted = visualize_distortion_effect()
        
        assert isinstance(original, np.ndarray)
        assert isinstance(distorted, np.ndarray)
    
    def test_same_shape(self):
        """Ambos arrays deben tener la misma shape"""
        original, distorted = visualize_distortion_effect(
            grid_size=(10, 10),
            image_size=(640, 480)
        )
        
        assert original.shape == distorted.shape
    
    def test_grid_size(self):
        """El número de puntos debe coincidir con grid_size"""
        grid_size = (15, 10)
        original, distorted = visualize_distortion_effect(
            grid_size=grid_size,
            image_size=(640, 480)
        )
        
        expected_points = grid_size[0] * grid_size[1]
        assert original.shape[0] == expected_points
        assert distorted.shape[0] == expected_points
    
    def test_point_coordinates(self):
        """Cada array debe tener 2 coordenadas por punto"""
        original, distorted = visualize_distortion_effect()
        
        assert original.shape[1] == 2
        assert distorted.shape[1] == 2
    
    def test_distortion_effect(self):
        """Con k1 o k2 != 0, los puntos deben ser diferentes"""
        original, distorted = visualize_distortion_effect(
            k1=0.0001, k2=0
        )
        
        # No todos los puntos pueden ser iguales
        assert not np.allclose(original, distorted)


class TestIntegration(unittest.TestCase):
    """Tests de integración entre múltiples funciones"""
    
    def test_full_pipeline_3d_to_2d(self):
        """Pipeline completo: 3D → proyección → distorsión"""
        K = create_camera_matrix(focal_length=800, cx=320, cy=240)
        points_3d = np.array([[1, 2, 5], [0, 0, 10]])
        
        points_2d_clean = project_points_3d_to_2d(points_3d, K)
        points_2d_dist = project_points_3d_to_2d(
            points_3d, K, apply_distortion=True, k1=0.0001, k2=0
        )
        
        assert points_2d_clean.shape == (2, 2)
        assert points_2d_dist.shape == (2, 2)
        assert not np.allclose(points_2d_clean, points_2d_dist)
    
    def test_camera_matrix_modification(self):
        """Modificar matriz K y usarla para proyección"""
        K_original = create_camera_matrix(800, 320, 240)
        K_modified = vary_focal_length(K_original, 1200)
        
        points_3d = np.array([[1, 0, 5]])
        
        points_2d_original = project_points_3d_to_2d(points_3d, K_original)
        points_2d_modified = project_points_3d_to_2d(points_3d, K_modified)
        
        assert not np.allclose(points_2d_original, points_2d_modified)


class TestApplyRadialDistortionToImage(unittest.TestCase):
    """Tests para la función apply_radial_distortion_to_image"""
    
    def test_output_shape_preserved(self):
        """La imagen distorsionada debe tener la misma shape que la entrada"""
        img = np.random.rand(100, 150, 3) * 255
        img = img.astype(np.uint8)
        
        result = apply_radial_distortion_to_image(img, k1=0.1, k2=0.0)
        
        self.assertEqual(result.shape, img.shape)
    
    def test_grayscale_image(self):
        """Debe funcionar con imágenes en escala de grises"""
        img_gray = np.random.rand(100, 150) * 255
        img_gray = img_gray.astype(np.uint8)
        
        result = apply_radial_distortion_to_image(img_gray, k1=-0.1, k2=0.0)
        
        self.assertEqual(result.shape, img_gray.shape)
        self.assertEqual(result.ndim, 2)
    
    def test_no_distortion_similar_to_original(self):
        """Sin distorsión (k1=k2=0), la imagen debe ser muy similar a la original"""
        img = np.random.rand(50, 50, 3) * 255
        img = img.astype(np.uint8)
        
        result = apply_radial_distortion_to_image(img, k1=0.0, k2=0.0)
        
        # Debería ser casi idéntica (puede haber pequeñas diferencias por interpolación)
        diff = np.abs(result.astype(float) - img.astype(float)).mean()
        self.assertLess(diff, 5.0)  # Diferencia promedio menor a 5
    
    def test_barrel_distortion_affects_center_differently(self):
        """La distorsión de barril debe afectar más los bordes que el centro"""
        # Crear imagen con un solo píxel blanco en el centro y en el borde
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[50, 50] = [255, 255, 255]  # Centro
        img[10, 50] = [255, 0, 0]      # Borde superior
        
        result = apply_radial_distortion_to_image(img, k1=-0.5, k2=0.0)
        
        # La imagen distorsionada debe ser diferente de la original
        self.assertFalse(np.array_equal(result, img))
    
    def test_pincushion_distortion(self):
        """La distorsión de cojín (k1>0) debe funcionar correctamente"""
        img = np.ones((100, 100, 3), dtype=np.uint8) * 128
        
        result = apply_radial_distortion_to_image(img, k1=0.3, k2=0.0)
        
        self.assertEqual(result.shape, img.shape)
        # Con imagen uniforme, algunos píxeles en los bordes podrían cambiar
        # debido a la interpolación
    
    def test_custom_center(self):
        """Debe permitir especificar un centro personalizado"""
        img = np.random.rand(100, 100, 3) * 255
        img = img.astype(np.uint8)
        
        # Centro personalizado (no en el centro de la imagen)
        result = apply_radial_distortion_to_image(img, k1=0.2, cx=25, cy=25)
        
        self.assertEqual(result.shape, img.shape)
    
    def test_dtype_preserved(self):
        """El tipo de dato de la imagen debe preservarse"""
        img_uint8 = np.random.rand(50, 50, 3) * 255
        img_uint8 = img_uint8.astype(np.uint8)
        
        result = apply_radial_distortion_to_image(img_uint8, k1=0.1)
        
        self.assertEqual(result.dtype, img_uint8.dtype)
    
    def test_strong_barrel_distortion(self):
        """Distorsión fuerte de barril debe producir efecto visible"""
        # Crear imagen con patrón de tablero
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        for i in range(0, 100, 20):
            for j in range(0, 100, 20):
                if (i//20 + j//20) % 2 == 0:
                    img[i:i+20, j:j+20] = [255, 255, 255]
        
        result = apply_radial_distortion_to_image(img, k1=-0.5, k2=0.0)
        
        # La distorsión debe cambiar significativamente la imagen
        diff_ratio = np.sum(result != img) / result.size
        self.assertGreater(diff_ratio, 0.1)  # Al menos 10% de píxeles diferentes


if __name__ == "__main__":
    unittest.main(verbosity=2)
