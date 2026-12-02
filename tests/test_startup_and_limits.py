import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import main


class ModelStartupTests(unittest.TestCase):
    def setUp(self):
        self.original_state = (
            main.session,
            main.input_name,
            main.input_width,
            main.input_height,
            main.class_names,
            main.input_dtype,
        )

    def tearDown(self):
        (
            main.session,
            main.input_name,
            main.input_width,
            main.input_height,
            main.class_names,
            main.input_dtype,
        ) = self.original_state

    def test_startup_fails_if_model_download_fails(self):
        with patch.object(main.os.path, "isfile", return_value=False), patch.object(
            main, "hf_hub_download", side_effect=OSError("network unavailable")
        ):
            with self.assertRaises(RuntimeError):
                main.load_model()
        self.assertIsNone(main.session)

    def test_startup_loads_existing_onnx_model(self):
        sentinel = object()
        expected = (sentinel, "images", 640, 640, {0: "weed"}, np.float32)
        with patch.object(main.os.path, "isfile", return_value=True), patch.object(
            main, "load_onnx_model", return_value=expected
        ):
            main.load_model()
        self.assertIs(main.session, sentinel)
        self.assertEqual(main.input_name, "images")
        self.assertEqual(main.class_names, {0: "weed"})


class StartupLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.original_state = (
            main.session,
            main.input_name,
            main.input_width,
            main.input_height,
            main.class_names,
            main.input_dtype,
        )

    def tearDown(self):
        (
            main.session,
            main.input_name,
            main.input_width,
            main.input_height,
            main.class_names,
            main.input_dtype,
        ) = self.original_state

    def test_fastapi_startup_loads_model_before_health_request(self):
        sentinel = object()
        expected = (sentinel, "images", 640, 640, {0: "weed"}, np.float32)
        with patch.object(main.os.path, "isfile", return_value=True), patch.object(
            main, "load_onnx_model", return_value=expected
        ):
            with TestClient(main.app) as client:
                response = client.get("/health")
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["model_loaded"])
                self.assertEqual(response.json()["runtime"], "onnxruntime")
        self.assertIs(main.session, sentinel)


class UsageLimitTests(unittest.TestCase):
    def setUp(self):
        main.usage_tracker.clear()
        self.original_limit = main.FREE_LIMIT
        main.FREE_LIMIT = 1

    def tearDown(self):
        main.FREE_LIMIT = self.original_limit
        main.usage_tracker.clear()

    def test_limit_blocks_after_allowed_request(self):
        main.check_limit("198.51.100.10")
        with self.assertRaises(main.HTTPException) as error:
            main.check_limit("198.51.100.10")
        self.assertEqual(error.exception.status_code, 429)

    def test_limit_is_separate_per_client(self):
        main.check_limit("198.51.100.10")
        main.check_limit("198.51.100.11")


if __name__ == "__main__":
    unittest.main()
