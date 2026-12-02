import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import main


class PreprocessingTests(unittest.TestCase):
    def test_letterbox_preserves_aspect_ratio_and_reports_original_coordinates(self):
        image = Image.new("RGB", (1000, 500), (255, 0, 0))
        try:
            with patch.object(main, "input_width", 640), patch.object(
                main, "input_height", 640
            ), patch.object(main, "MAX_IMAGE_SIDE", 2048):
                tensor, width, height, scale_x, scale_y, pad_x, pad_y = main.preprocess(image)

            self.assertEqual(tensor.shape, (1, 3, 640, 640))
            self.assertEqual((width, height), (1000, 500))
            self.assertAlmostEqual(scale_x, 0.64, places=5)
            self.assertAlmostEqual(scale_y, 0.64, places=5)
            self.assertEqual(pad_x, 0)
            self.assertEqual(pad_y, 160)
            self.assertTrue(np.allclose(tensor[0, :, 0, 0], 114 / 255, atol=1e-3))
            self.assertGreater(float(tensor[0, 0, 320, 320]), 0.99)
        finally:
            image.close()

    def test_large_image_is_downscaled_without_changing_reported_source_size(self):
        image = Image.new("RGB", (4000, 2000), (0, 255, 0))
        try:
            with patch.object(main, "MAX_IMAGE_SIDE", 1000):
                tensor, width, height, scale_x, scale_y, _, _ = main.preprocess(image)

            self.assertEqual((width, height), (4000, 2000))
            self.assertEqual(tensor.shape, (1, 3, 640, 640))
            self.assertAlmostEqual(scale_x, 0.16, places=5)
            self.assertAlmostEqual(scale_y, 0.16, places=5)
        finally:
            image.close()


class NmsTests(unittest.TestCase):
    def test_nms_suppresses_overlapping_boxes_of_same_class(self):
        boxes = np.array(
            [
                [0, 0, 100, 100],
                [5, 5, 105, 105],
                [200, 200, 250, 250],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.95, 0.80, 0.70], dtype=np.float32)
        class_ids = np.array([0, 0, 0], dtype=np.int32)

        with patch.object(main, "IOU_THRESHOLD", 0.5):
            kept = main.nms(boxes, scores, class_ids)

        self.assertEqual(kept, [0, 2])

    def test_nms_does_not_suppress_overlapping_boxes_from_different_classes(self):
        boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105]], dtype=np.float32)
        scores = np.array([0.95, 0.80], dtype=np.float32)
        class_ids = np.array([0, 1], dtype=np.int32)

        with patch.object(main, "IOU_THRESHOLD", 0.5):
            kept = main.nms(boxes, scores, class_ids)

        self.assertEqual(kept, [0, 1])


if __name__ == "__main__":
    unittest.main()
