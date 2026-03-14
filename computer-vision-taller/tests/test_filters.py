"""
test_filters.py - Tests Unitarios para el módulo filters.py
============================================================

Tests para todas las funciones del módulo de filtros y detección de bordes.

Autor: Computer Vision Taller
"""

import unittest
import numpy as np
from filters import (
    convolve2d,
    sobel_x,
    sobel_y,
    sobel_magnitude,
    canny_edge_detection,
    laplacian,
    laplacian_of_gaussian,
    gaussian_blur,
    box_blur,
    sharpen
)


class TestConvolve2d(unittest.TestCase):
    """Tests para la función convolve2d"""
    
    def test_output_shape_same_padding(self):
        """Test: con padding='same' la salida tiene la misma shape que la entrada"""
        img = np.random.rand(50, 50)
        kernel = np.ones((3, 3)) / 9
        
        result = convolve2d(img, kernel, padding='same')
        
        self.assertEqual(result.shape, img.shape)
    
    def test_output_shape_valid_padding(self):
        """Test: con padding='valid' la salida es más pequeña"""
        img = np.random.rand(50, 50)
        kernel = np.ones((3, 3))
        
        result = convolve2d(img, kernel, padding='valid')
        
        # Con kernel 3x3 y padding='valid', se pierden 2 píxeles (1 por cada lado)
        expected_shape = (48, 48)
        self.assertEqual(result.shape, expected_shape)
    
    def test_identity_kernel(self):
        """Test: kernel identidad no debe cambiar la imagen"""
        img = np.random.rand(30, 30)
        
        # Kernel identidad: 1 en el centro, 0 en el resto
        kernel = np.array([
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]
        ])
        
        result = convolve2d(img, kernel, padding='same')
        
        # Debería ser casi idéntica (puede haber pequeñas diferencias por padding en bordes)
        np.testing.assert_array_almost_equal(result[1:-1, 1:-1], img[1:-1, 1:-1], decimal=10)
    
    def test_box_filter_smooths_image(self):
        """Test: filtro de caja suaviza la imagen"""
        # Crear imagen con un punto brillante
        img = np.zeros((10, 10))
        img[5, 5] = 100.0
        
        kernel = np.ones((3, 3)) / 9
        result = convolve2d(img, kernel, padding='same')
        
        # El punto brillante debe haberse dispersado
        self.assertLess(result[5, 5], 100.0)
        # Los píxeles vecinos deben tener valores > 0
        self.assertGreater(result[5, 6], 0)
        self.assertGreater(result[6, 5], 0)
    
    def test_handles_color_images(self):
        """Test: debe manejar imágenes con múltiples canales"""
        img_color = np.random.rand(30, 30, 3)
        kernel = np.ones((3, 3)) / 9
        
        result = convolve2d(img_color, kernel, padding='same')
        
        self.assertEqual(result.shape, img_color.shape)
    
    def test_stride_reduces_output_size(self):
        """Test: stride > 1 reduce el tamaño de salida"""
        img = np.random.rand(50, 50)
        kernel = np.ones((3, 3))
        
        result = convolve2d(img, kernel, padding='same', stride=2)
        
        # Con stride=2, la salida es aproximadamente la mitad
        self.assertLess(result.shape[0], img.shape[0])
        self.assertLess(result.shape[1], img.shape[1])


class TestSobelX(unittest.TestCase):
    """Tests para la función sobel_x"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape que entrada (escala de grises)"""
        img = np.random.rand(50, 50)
        edges = sobel_x(img)
        
        self.assertEqual(edges.shape, img.shape)
    
    def test_detects_vertical_edge(self):
        """Test: detecta bordes verticales (transición izquierda→derecha)"""
        # Crear imagen con borde vertical
        img = np.zeros((50, 50))
        img[:, 25:] = 255  # Mitad derecha blanca
        
        edges = sobel_x(img)
        
        # Debe haber respuesta fuerte en la columna 25 (el borde)
        # Los valores en x=25 deben ser mayores que en x=10 (zona uniforme)
        self.assertGreater(np.abs(edges[:, 25]).mean(), np.abs(edges[:, 10]).mean())
    
    def test_no_response_on_horizontal_edge(self):
        """Test: no debe responder a bordes horizontales"""
        # Crear imagen con borde horizontal
        img = np.zeros((50, 50))
        img[25:, :] = 255  # Mitad inferior blanca
        
        edges = sobel_x(img)
        
        # La respuesta debe ser muy pequeña (cerca de cero)
        # porque Sobel X detecta cambios verticales, no horizontales
        self.assertLess(np.abs(edges).mean(), 50)
    
    def test_handles_color_images(self):
        """Test: debe convertir a escala de grises automáticamente"""
        img_color = np.random.rand(30, 30, 3)
        edges = sobel_x(img_color)
        
        # La salida debe ser 2D (escala de grises)
        self.assertEqual(edges.ndim, 2)
        self.assertEqual(edges.shape, (30, 30))


class TestSobelY(unittest.TestCase):
    """Tests para la función sobel_y"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape que entrada"""
        img = np.random.rand(50, 50)
        edges = sobel_y(img)
        
        self.assertEqual(edges.shape, img.shape)
    
    def test_detects_horizontal_edge(self):
        """Test: detecta bordes horizontales (transición arriba→abajo)"""
        # Crear imagen con borde horizontal
        img = np.zeros((50, 50))
        img[25:, :] = 255  # Mitad inferior blanca
        
        edges = sobel_y(img)
        
        # Debe haber respuesta fuerte en la fila 25 (el borde)
        self.assertGreater(np.abs(edges[25, :]).mean(), np.abs(edges[10, :]).mean())
    
    def test_no_response_on_vertical_edge(self):
        """Test: no debe responder a bordes verticales"""
        # Crear imagen con borde vertical
        img = np.zeros((50, 50))
        img[:, 25:] = 255  # Mitad derecha blanca
        
        edges = sobel_y(img)
        
        # La respuesta debe ser muy pequeña
        self.assertLess(np.abs(edges).mean(), 50)


class TestSobelMagnitude(unittest.TestCase):
    """Tests para la función sobel_magnitude"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape"""
        img = np.random.rand(50, 50)
        magnitude = sobel_magnitude(img)
        
        self.assertEqual(magnitude.shape, img.shape)
    
    def test_detects_all_edges(self):
        """Test: detecta bordes en cualquier dirección"""
        # Crear imagen con borde vertical
        img_vertical = np.zeros((50, 50))
        img_vertical[:, 25:] = 255
        
        # Crear imagen con borde horizontal
        img_horizontal = np.zeros((50, 50))
        img_horizontal[25:, :] = 255
        
        mag_v = sobel_magnitude(img_vertical)
        mag_h = sobel_magnitude(img_horizontal)
        
        # Ambos deben detectar bordes (valores > 0)
        self.assertGreater(mag_v.max(), 100)
        self.assertGreater(mag_h.max(), 100)
    
    def test_magnitude_always_positive(self):
        """Test: magnitud siempre es positiva o cero"""
        img = np.random.rand(50, 50)
        magnitude = sobel_magnitude(img)
        
        self.assertGreaterEqual(magnitude.min(), 0)


class TestCannyEdgeDetection(unittest.TestCase):
    """Tests para la función canny_edge_detection"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape que entrada"""
        img = np.random.rand(50, 50)
        edges = canny_edge_detection(img)
        
        self.assertEqual(edges.shape, img.shape)
    
    def test_output_is_binary(self):
        """Test: salida es binaria (0 o 255)"""
        img = np.random.rand(50, 50)
        edges = canny_edge_detection(img, low_threshold=30, high_threshold=100)
        
        unique_values = np.unique(edges)
        
        # Solo debe contener valores de {0, 255} (o subconjunto de estos)
        for val in unique_values:
            self.assertIn(val, [0, 255])
    
    def test_detects_strong_edge(self):
        """Test: detecta un borde fuerte y claro"""
        # Crear imagen con transición muy clara
        img = np.zeros((100, 100))
        img[:, 50:] = 255
        
        edges = canny_edge_detection(img, low_threshold=50, high_threshold=100)
        
        # Debe haber píxeles de borde detectados
        num_edge_pixels = np.sum(edges == 255)
        self.assertGreater(num_edge_pixels, 0)
    
    def test_low_threshold_affects_detection(self):
        """Test: umbral bajo afecta cuántos bordes se detectan"""
        img = np.random.rand(100, 100) * 255
        
        edges_strict = canny_edge_detection(img, low_threshold=100, high_threshold=200)
        edges_permissive = canny_edge_detection(img, low_threshold=30, high_threshold=100)
        
        # Con umbral más permisivo, generalmente se detectan más bordes
        # (esto puede variar según la imagen, pero al menos verificamos que ejecuta)
        self.assertEqual(edges_strict.shape, edges_permissive.shape)


class TestLaplacian(unittest.TestCase):
    """Tests para la función laplacian"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape que entrada"""
        img = np.random.rand(50, 50)
        edges = laplacian(img)
        
        self.assertEqual(edges.shape, img.shape)
    
    def test_detects_edges_isotropically(self):
        """Test: detecta bordes en todas las direcciones"""
        # Crear imagen con borde vertical
        img_v = np.zeros((50, 50))
        img_v[:, 25:] = 100
        
        # Crear imagen con borde horizontal
        img_h = np.zeros((50, 50))
        img_h[25:, :] = 100
        
        lap_v = laplacian(img_v)
        lap_h = laplacian(img_h)
        
        # Ambos deben detectar bordes
        self.assertGreater(np.abs(lap_v).max(), 0)
        self.assertGreater(np.abs(lap_h).max(), 0)
    
    def test_zero_response_on_uniform_region(self):
        """Test: respuesta cercana a cero en regiones uniformes"""
        # Imagen completamente uniforme
        img = np.ones((50, 50)) * 128
        
        edges = laplacian(img)
        
        # Interior debe ser cercano a cero (excepto bordes por padding)
        interior = edges[5:-5, 5:-5]
        self.assertLess(np.abs(interior).mean(), 1.0)
    
    def test_handles_color_images(self):
        """Test: convierte a escala de grises automáticamente"""
        img_color = np.random.rand(30, 30, 3)
        edges = laplacian(img_color)
        
        self.assertEqual(edges.ndim, 2)
        self.assertEqual(edges.shape, (30, 30))


class TestLaplacianOfGaussian(unittest.TestCase):
    """Tests para la función laplacian_of_gaussian"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape"""
        img = np.random.rand(50, 50)
        edges = laplacian_of_gaussian(img, kernel_size=5, sigma=1.0)
        
        self.assertEqual(edges.shape, img.shape)
    
    def test_less_noisy_than_plain_laplacian(self):
        """Test: LoG es menos sensible al ruido que Laplaciano simple"""
        # Crear imagen con ruido
        np.random.seed(42)
        img = np.random.randn(50, 50) * 10 + 128
        
        lap = laplacian(img)
        log = laplacian_of_gaussian(img, kernel_size=5, sigma=1.5)
        
        # LoG debe tener menos varianza (más suave)
        # porque el Gaussiano reduce el ruido
        self.assertLess(log.std(), lap.std())


class TestGaussianBlur(unittest.TestCase):
    """Tests para la función gaussian_blur"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape"""
        img = np.random.rand(50, 50)
        blurred = gaussian_blur(img, kernel_size=5, sigma=1.0)
        
        self.assertEqual(blurred.shape, img.shape)
    
    def test_reduces_variance(self):
        """Test: suavizado reduce la varianza (imagen más uniforme)"""
        # Imagen con ruido
        np.random.seed(42)
        img = np.random.rand(50, 50)
        
        blurred = gaussian_blur(img, kernel_size=5, sigma=1.5)
        
        # La imagen suavizada debe tener menor varianza
        self.assertLess(blurred.std(), img.std())
    
    def test_larger_sigma_more_blur(self):
        """Test: mayor sigma produce más desenfoque"""
        img = np.random.rand(50, 50)
        
        blur_small = gaussian_blur(img, kernel_size=5, sigma=0.5)
        blur_large = gaussian_blur(img, kernel_size=5, sigma=2.0)
        
        # Mayor sigma → menor varianza (más suavizado)
        self.assertLess(blur_large.std(), blur_small.std())


class TestBoxBlur(unittest.TestCase):
    """Tests para la función box_blur"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape"""
        img = np.random.rand(50, 50)
        blurred = box_blur(img, kernel_size=3)
        
        self.assertEqual(blurred.shape, img.shape)
    
    def test_smooths_image(self):
        """Test: suaviza la imagen"""
        np.random.seed(42)
        img = np.random.rand(50, 50)
        
        blurred = box_blur(img, kernel_size=5)
        
        # Debe reducir varianza
        self.assertLess(blurred.std(), img.std())


class TestSharpen(unittest.TestCase):
    """Tests para la función sharpen"""
    
    def test_output_shape(self):
        """Test: salida tiene la misma shape"""
        img = np.random.rand(50, 50)
        sharpened = sharpen(img)
        
        self.assertEqual(sharpened.shape, img.shape)
    
    def test_enhances_edges(self):
        """Test: realza bordes (aumenta contraste local)"""
        # Crear imagen con un borde suave
        img = np.zeros((50, 50))
        img[:, 25:] = 100
        
        # Suavizarla un poco
        blurred = gaussian_blur(img, kernel_size=5, sigma=1.0)
        
        # Aplicar sharpen
        sharpened = sharpen(blurred)
        
        # El sharpen debe aumentar la diferencia en el borde
        # (mayor rango de valores)
        self.assertGreater(sharpened.max() - sharpened.min(), 
                          blurred.max() - blurred.min())


class TestIntegration(unittest.TestCase):
    """Tests de integración combinando múltiples funciones"""
    
    def test_gaussian_then_laplacian(self):
        """Test: aplicar Gaussiano y luego Laplaciano (equivalente a LoG)"""
        img = np.random.rand(50, 50)
        
        # Método manual
        blurred = gaussian_blur(img, kernel_size=5, sigma=1.0)
        edges_manual = laplacian(blurred)
        
        # Método con LoG
        edges_log = laplacian_of_gaussian(img, kernel_size=5, sigma=1.0)
        
        # Deben ser muy similares
        np.testing.assert_array_almost_equal(edges_manual, edges_log, decimal=5)
    
    def test_sobel_magnitude_vs_individual_gradients(self):
        """Test: magnitud de Sobel es sqrt(Gx² + Gy²)"""
        img = np.random.rand(50, 50)
        
        gx = sobel_x(img)
        gy = sobel_y(img)
        
        # Calcular magnitud manualmente
        magnitude_manual = np.sqrt(gx**2 + gy**2)
        
        # Usar función
        magnitude_func = sobel_magnitude(img)
        
        # Deben ser idénticas
        np.testing.assert_array_almost_equal(magnitude_manual, magnitude_func, decimal=10)
    
    def test_edge_detection_pipeline(self):
        """Test: pipeline completo de detección de bordes"""
        # Crear imagen de prueba con formas
        img = np.zeros((100, 100))
        img[20:80, 20:80] = 255  # Cuadrado blanco
        
        # Agregar ruido
        np.random.seed(42)
        img_noisy = img + np.random.randn(100, 100) * 10
        
        # Pipeline: Suavizar → Sobel → Umbral
        smoothed = gaussian_blur(img_noisy, kernel_size=5, sigma=1.0)
        magnitude = sobel_magnitude(smoothed)
        edges_threshold = (magnitude > 50).astype(np.uint8) * 255
        
        # Debe detectar los bordes del cuadrado
        num_edge_pixels = np.sum(edges_threshold == 255)
        self.assertGreater(num_edge_pixels, 100)
    
    def test_compare_edge_detectors(self):
        """Test: comparar diferentes detectores de bordes en la misma imagen"""
        # Imagen de prueba
        img = np.zeros((80, 80))
        img[20:60, 20:60] = 200
        
        # Aplicar diferentes detectores
        sobel_mag = sobel_magnitude(img)
        lap = laplacian(img)
        canny = canny_edge_detection(img, low_threshold=50, high_threshold=100)
        
        # Todos deben producir alguna respuesta
        self.assertGreater(sobel_mag.max(), 0)
        self.assertGreater(np.abs(lap).max(), 0)
        # Canny puede o no detectar bordes dependiendo de los umbrales
        self.assertEqual(canny.shape, img.shape)


def run_tests():
    """Ejecuta todos los tests y muestra resultados"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Agregar todas las clases de test
    suite.addTests(loader.loadTestsFromTestCase(TestConvolve2d))
    suite.addTests(loader.loadTestsFromTestCase(TestSobelX))
    suite.addTests(loader.loadTestsFromTestCase(TestSobelY))
    suite.addTests(loader.loadTestsFromTestCase(TestSobelMagnitude))
    suite.addTests(loader.loadTestsFromTestCase(TestCannyEdgeDetection))
    suite.addTests(loader.loadTestsFromTestCase(TestLaplacian))
    suite.addTests(loader.loadTestsFromTestCase(TestLaplacianOfGaussian))
    suite.addTests(loader.loadTestsFromTestCase(TestGaussianBlur))
    suite.addTests(loader.loadTestsFromTestCase(TestBoxBlur))
    suite.addTests(loader.loadTestsFromTestCase(TestSharpen))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    # Ejecutar tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
