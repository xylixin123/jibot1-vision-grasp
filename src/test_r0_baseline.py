"""R0 基线检查：确认现有视觉和坐标处理能力仍然可用。"""

from pathlib import Path
import time
import unittest

import cv2
import numpy as np

from workspace_calibration import (
    MAX_ALLOWED_ERROR_MM,
    PIXEL_TO_WORKSPACE_MATRIX,
    VALIDATION_RED_PIXEL,
)
from workspace_mapping import (
    calculate_mapping,
    pixel_to_workspace_mm,
)
from yolo_adapter import YoloSegmenter
from yolo_detection import SelectedTarget
from yolo_postprocess import (
    convert_selected_box_to_pixels,
    filter_candidates_above_threshold,
    parse_yolo_segmentation_output,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "assets"
    / "models"
    / "yolov8n-seg_openvino_model"
    / "yolov8n-seg.xml"
)
TEST_IMAGE_PATH = PROJECT_ROOT / "assets" / "samples" / "test.png"


class R0BaselineTests(unittest.TestCase):
    """覆盖 R0 需要确认的现有能力。"""

    def test_workspace_mapping(self) -> None:
        """四点标定和中心点换算应得到已知结果。"""
        pixel_points = np.array(
            [
                [0.0, 0.0],
                [1720.0, 0.0],
                [1720.0, 1360.0],
                [0.0, 1360.0],
            ],
            dtype=np.float32,
        )
        workspace_points = np.array(
            [
                [0.0, 0.0],
                [430.0, 0.0],
                [430.0, 340.0],
                [0.0, 340.0],
            ],
            dtype=np.float32,
        )

        matrix = calculate_mapping(pixel_points, workspace_points)
        center = pixel_to_workspace_mm(
            matrix,
            np.array([[860.0, 680.0]], dtype=np.float32),
        )[0]

        np.testing.assert_allclose(center, [215.0, 170.0], atol=1e-4)

    def test_saved_calibration(self) -> None:
        """保存的工作平面标定应满足当前误差要求。"""
        predicted = pixel_to_workspace_mm(
            PIXEL_TO_WORKSPACE_MATRIX,
            VALIDATION_RED_PIXEL.reshape(1, 2),
        )[0]
        expected = np.array([215.0, 170.0], dtype=np.float64)
        error_mm = float(np.linalg.norm(predicted - expected))

        print(f"\nCALIBRATION_ERROR_MM={error_mm:.2f}")
        self.assertLessEqual(error_mm, MAX_ALLOWED_ERROR_MM)

    def test_empty_postprocess(self) -> None:
        """没有任何达标候选时，后处理应返回空列表。"""
        detection_output = np.zeros((1, 116, 8400), dtype=np.float32)
        mask_prototypes = np.zeros((1, 32, 160, 160), dtype=np.float32)

        parsed = parse_yolo_segmentation_output(
            detection_output,
            mask_prototypes,
        )
        targets = filter_candidates_above_threshold(parsed, 0.05)

        self.assertEqual(targets, [])

    def test_synthetic_candidate(self) -> None:
        """一个合法候选应能完成解析、筛选和像素框转换。"""
        detection_output = np.zeros((1, 116, 8400), dtype=np.float32)
        mask_prototypes = np.zeros((1, 32, 160, 160), dtype=np.float32)

        detection_output[0, 0, 0] = 320.0
        detection_output[0, 1, 0] = 320.0
        detection_output[0, 2, 0] = 100.0
        detection_output[0, 3, 0] = 100.0
        detection_output[0, 4, 0] = 0.90

        parsed = parse_yolo_segmentation_output(
            detection_output,
            mask_prototypes,
        )
        targets = filter_candidates_above_threshold(parsed, 0.05)

        self.assertEqual(len(targets), 1)
        class_id, target = targets[0]
        self.assertEqual(class_id, 0)
        self.assertAlmostEqual(target.confidence, 0.90, places=5)

        pixel_box = convert_selected_box_to_pixels(
            target,
            model_input_size=640,
            original_width=1280,
            original_height=960,
        )
        np.testing.assert_allclose(
            pixel_box,
            [540.0, 405.0, 740.0, 555.0],
            atol=1e-4,
        )

    def test_gpu_model_and_sample_image(self) -> None:
        """GPU 模型应能加载测试图片并完成一次推理。"""
        image = cv2.imread(str(TEST_IMAGE_PATH))
        self.assertIsNotNone(image, f"无法读取测试图片：{TEST_IMAGE_PATH}")

        load_start = time.perf_counter()
        segmenter = YoloSegmenter(MODEL_PATH)
        segmenter.load()
        load_ms = (time.perf_counter() - load_start) * 1000.0

        infer_start = time.perf_counter()
        raw_outputs = segmenter.infer(image)
        first_infer_ms = (time.perf_counter() - infer_start) * 1000.0

        infer_start = time.perf_counter()
        raw_outputs = segmenter.infer(image)
        second_infer_ms = (time.perf_counter() - infer_start) * 1000.0

        self.assertEqual(raw_outputs[0].shape, (1, 116, 8400))
        self.assertEqual(raw_outputs[1].shape, (1, 32, 160, 160))

        postprocess_start = time.perf_counter()
        parsed = parse_yolo_segmentation_output(
            raw_outputs[0],
            raw_outputs[1],
        )
        targets = filter_candidates_above_threshold(parsed, 0.05)
        postprocess_ms = (time.perf_counter() - postprocess_start) * 1000.0

        print(
            "\n"
            f"MODEL_LOAD_MS={load_ms:.2f} "
            f"FIRST_INFER_MS={first_infer_ms:.2f} "
            f"SECOND_INFER_MS={second_infer_ms:.2f} "
            f"POSTPROCESS_MS={postprocess_ms:.2f} "
            f"CANDIDATES={len(targets)}"
        )

    def test_camera_read_once(self) -> None:
        """当前默认摄像头应能打开并读取一帧。"""
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        try:
            if not camera.isOpened():
                print("\nCAMERA_UNAVAILABLE=0 号摄像头无法在当前环境打开")
                self.skipTest("当前环境无法打开摄像头")
            ok, frame = camera.read()
            self.assertTrue(ok and frame is not None, "摄像头读取失败")
            height, width = frame.shape[:2]
            print(f"\nCAMERA_RESOLUTION={width}x{height}")
        finally:
            camera.release()


if __name__ == "__main__":
    unittest.main(verbosity=2)
