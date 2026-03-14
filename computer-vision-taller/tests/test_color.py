"""
test_color.py - Tests Unitarios para el módulo color.py
========================================================

Tests para todas las funciones del módulo de espacios de color y cuantización.

Autor: Computer Vision Taller
"""

import unittest
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend sin GUI para tests
import matplotlib.pyplot as plt
from color import (
    rgb_to_hsv,
    rgb_to_lab,
    calculate_color_histogram,
    plot_color_histogram,
    quantize_colors,
    reduce_image_size_by_quantization
)


class TestRgbToHsv(unittest.TestCase):
    """Tests para la función rgb_to_hsv"""
    
    def test_output_shape(self):
        """Test: la salida debe tener la misma shape que la entrada"""
        img = np.random.rand(100, 100, 3)
        hsv = rgb_to_hsv(img)
        self.assertEqual(img.shape, hsv.shape)
    
    def test_output_range(self):
        """Test: valores HSV deben estar en rango [0, 1]"""
        img = np.random.rand(50, 50, 3)
        hsv = rgb_to_hsv(img)
        
        self.assertGreaterEqual(hsv.min(), 0.0)
        self.assertLessEqual(hsv.max(), 1.0)
    
    def test_pure_red(self):
        """Test: rojo puro → H=0, S=1, V=1"""
        red = np.ones((10, 10, 3))
        red[:, :, 1] = 0
        red[:, :, 2] = 0
        
        hsv = rgb_to_hsv(red)
        
        np.testing.assert_array_almost_equal(hsv[:, :, 0], 0.0, decimal=5)
        np.testing.assert_array_almost_equal(hsv[:, :, 1], 1.0, decimal=5)
        np.testing.assert_array_almost_equal(hsv[:, :, 2], 1.0, decimal=5)
    
    def test_pure_green(self):
        """Test: verde puro → H=120°/360=0.333, S=1, V=1"""
        green = np.zeros((10, 10, 3))
        green[:, :, 1] = 1.0
        
        hsv = rgb_to_hsv(green)
        
        np.testing.assert_array_almost_equal(hsv[:, :, 0], 120/360, decimal=5)
        np.testing.assert_array_almost_equal(hsv[:, :, 1], 1.0, decimal=5)
        np.testing.assert_array_almost_equal(hsv[:, :, 2], 1.0, decimal=5)
    
    def test_grayscale(self):
        """Test: escala de grises → S=0"""
        gray = np.ones((10, 10, 3)) * 0.5
        
        hsv = rgb_to_hsv(gray)
        
        np.testing.assert_array_almost_equal(hsv[:, :, 1], 0.0, decimal=5)
        np.testing.assert_array_almost_equal(hsv[:, :, 2], 0.5, decimal=5)
    
    def test_white(self):
        """Test: blanco → S=0, V=1"""
        white = np.ones((10, 10, 3))
        
        hsv = rgb_to_hsv(white)
        
        np.testing.assert_array_almost_equal(hsv[:, :, 1], 0.0, decimal=5)
        np.testing.assert_array_almost_equal(hsv[:, :, 2], 1.0, decimal=5)


class TestRgbToLab(unittest.TestCase):
    """Tests para la función rgb_to_lab"""
    
    def test_output_shape(self):
        """Test: la salida debe tener la misma shape que la entrada"""
        img = np.random.rand(100, 100, 3)
        lab = rgb_to_lab(img)
        self.assertEqual(img.shape, lab.shape)
    
    def test_l_channel_range(self):
        """Test: canal L debe estar en rango [0, 100]"""
        img = np.random.rand(50, 50, 3)
        lab = rgb_to_lab(img)
        
        L = lab[:, :, 0]
        self.assertGreaterEqual(L.min(), 0.0)
        self.assertLessEqual(L.max(), 100.0)
    
    def test_white(self):
        """Test: blanco → L=100, a≈0, b≈0"""
        white = np.ones((10, 10, 3))
        lab = rgb_to_lab(white)
        
        np.testing.assert_array_almost_equal(lab[:, :, 0], 100.0, decimal=1)
        self.assertLess(np.abs(lab[:, :, 1].mean()), 1.0)
        self.assertLess(np.abs(lab[:, :, 2].mean()), 1.0)
    
    def test_black(self):
        """Test: negro → L=0"""
        black = np.zeros((10, 10, 3))
        lab = rgb_to_lab(black)
        
        np.testing.assert_array_almost_equal(lab[:, :, 0], 0.0, decimal=1)


class TestCalculateColorHistogram(unittest.TestCase):
    """Tests para la función calculate_color_histogram"""
    
    def test_returns_three_arrays(self):
        """Test: debe retornar 3 arrays (R, G, B)"""
        img = np.random.rand(50, 50, 3)
        hist_r, hist_g, hist_b = calculate_color_histogram(img)
        
        self.assertIsInstance(hist_r, np.ndarray)
        self.assertIsInstance(hist_g, np.ndarray)
        self.assertIsInstance(hist_b, np.ndarray)
    
    def test_normalized_histogram_sums_to_one(self):
        """Test: histograma normalizado debe sumar 1"""
        img = np.random.rand(50, 50, 3)
        hist_r, hist_g, hist_b = calculate_color_histogram(img, normalize=True)
        
        self.assertAlmostEqual(hist_r.sum(), 1.0, places=5)
        self.assertAlmostEqual(hist_g.sum(), 1.0, places=5)
        self.assertAlmostEqual(hist_b.sum(), 1.0, places=5)


class TestPlotColorHistogram(unittest.TestCase):
    """Tests para la función plot_color_histogram"""
    
    def test_returns_figure(self):
        """Test: debe retornar un objeto Figure de matplotlib"""
        img = np.random.rand(50, 50, 3)
        fig = plot_color_histogram(img)
        
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)


class TestQuantizeColors(unittest.TestCase):
    """Tests para la función quantize_colors"""
    
    def test_output_shape_preserved(self):
        """Test: la shape de salida debe ser igual a la entrada"""
        img = np.random.rand(50, 50, 3)
        quantized = quantize_colors(img, n_colors=16)
        
        self.assertEqual(img.shape, quantized.shape)
    
    def test_n_colors_256(self):
        """Test: debe funcionar con 256 colores"""
        img = np.random.rand(50, 50, 3)
        quantized = quantize_colors(img, n_colors=256)
        
        self.assertEqual(img.shape, quantized.shape)
    
    def test_n_colors_64(self):
        """Test: debe funcionar con 64 colores"""
        img = np.random.rand(50, 50, 3)
        quantized = quantize_colors(img, n_colors=64)
        
        self.assertEqual(img.shape, quantized.shape)
    
    def test_n_colors_16(self):
        """Test: debe funcionar con 16 colores"""
        img = np.random.rand(50, 50, 3)
        quantized = quantize_colors(img, n_colors=16)
        
        self.assertEqual(img.shape, quantized.shape)


class TestReduceImageSizeByQuantization(unittest.TestCase):
    """Tests para la función reduce_image_size_by_quantization"""
    
    def test_returns_three_values(self):
        """Test: debe retornar tupla de 3 elementos por defecto"""
        img = np.random.rand(50, 50, 3)
        result = reduce_image_size_by_quantization(img, n_colors=16)
        
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
    
    def test_quantized_image_shape(self):
        """Test: imagen cuantizada debe tener misma shape"""
        img = np.random.rand(50, 50, 3)
        quantized, _, _ = reduce_image_size_by_quantization(img, n_colors=16)
        
        self.assertEqual(img.shape, quantized.shape)
    
    def test_size_reduction(self):
        """Test: tamaño cuantizado debe ser menor que original"""
        img = np.random.rand(100, 100, 3)
        _, original_kb, quantized_kb = reduce_image_size_by_quantization(img, n_colors=16)
        
        self.assertLess(quantized_kb, original_kb)
    
    def test_size_reduction_increases_with_fewer_colors(self):
        """Test: menos colores → mayor reducción de tamaño"""
        img = np.random.rand(100, 100, 3)
        
        _, _, size_256 = reduce_image_size_by_quantization(img, n_colors=256)
        _, _, size_64 = reduce_image_size_by_quantization(img, n_colors=64)
        _, _, size_16 = reduce_image_size_by_quantization(img, n_colors=16)
        
        self.assertGreater(size_256, size_64)
        self.assertGreater(size_64, size_16)


class TestIntegration(unittest.TestCase):
    """Tests de integración"""
    
    def test_quantization_then_histogram(self):
        """Test: cuantizar imagen y luego calcular histograma"""
        img = np.random.rand(50, 50, 3)
        
        quantized = quantize_colors(img, n_colors=16)
        hist_r, hist_g, hist_b = calculate_color_histogram(quantized)
        
        self.assertAlmostEqual(hist_r.sum(), 1.0, places=5)
        self.assertAlmostEqual(hist_g.sum(), 1.0, places=5)
        self.assertAlmostEqual(hist_b.sum(), 1.0, places=5)
    
    def test_multiple_color_space_conversions(self):
        """Test: convertir misma imagen a HSV y LAB"""
        img = np.random.rand(30, 30, 3)
        
        hsv = rgb_to_hsv(img)
        lab = rgb_to_lab(img)
        
        self.assertEqual(img.shape, hsv.shape)
        self.assertEqual(img.shape, lab.shape)


def run_tests():
    """Ejecuta todos los tests y muestra resultados"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestRgbToHsv))
    suite.addTests(loader.loadTestsFromTestCase(TestRgbToLab))
    suite.addTests(loader.loadTestsFromTestCase(TestCalculateColorHistogram))
    suite.addTests(loader.loadTestsFromTestCase(TestPlotColorHistogram))
    suite.addTests(loader.loadTestsFromTestCase(TestQuantizeColors))
    suite.addTests(loader.loadTestsFromTestCase(TestReduceImageSizeByQuantization))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
