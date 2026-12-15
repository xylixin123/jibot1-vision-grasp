"""R0–R2 冒烟测试：确认原有视觉代码在当前环境仍能通过。

不涉及 R3。运行方式：
    .venv\\Scripts\\python.exe src\\test_r0_r2_smoke.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from board_detection import detect_board
from color_detection import COLOR_PRIORITY, detect_color_targets
from shared_memory_output import (
    COLOR_CODES,
    SharedMemoryPublisher,
    read_shared_record,
)
from vision_pipeline import VisionFrameResult, VisionPipeline
from workspace_calibration import (
    BLOCK_HEIGHT_MM,
    BOARD_HEIGHT_MM,
    BOARD_WIDTH_MM,
    EXPECTED_CORNERS_MM,
    PIXEL_TO_WORKSPACE_MATRIX,
    VALIDATION_CORNER_PIXELS,
)
from workspace_mapping import calculate_mapping, pixel_to_workspace_mm
from yolo_adapter import YoloSegmenter
from yolo_postprocess import (
    convert_selected_box_to_pixels,
    filter_candidates_above_threshold,
    parse_yolo_segmentation_output,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = (
    PROJECT_ROOT / "assets" / "samples" / "workspace_camera_raw.png"
)
NEW_IMAGE = (
    PROJECT_ROOT / "assets" / "samples" / "workspace_camera_new.png"
)
MODEL_PATH = (
    PROJECT_ROOT
    / "assets"
    / "models"
    / "yolov8n-seg_openvino_model"
    / "yolov8n-seg.xml"
)
SMOKE_MEMORY_NAME = "Local\\RobotVisionSmokeTestV1"

# 供多条测试复用的加载结果，避免重复编译 GPU 模型。
_cache: dict[str, object] = {}


def _sample_image() -> np.ndarray:
    """读取旧布局样例图，仅用于颜色检测回归。"""

    if "image" not in _cache:
        image = cv2.imread(str(SAMPLE_IMAGE))
        if image is None:
            raise AssertionError(f"无法读取样例图：{SAMPLE_IMAGE}")
        _cache["image"] = image
    return _cache["image"]  # type: ignore[return-value]


def _new_image() -> np.ndarray:
    """读取新布局画面（340×260 黑板、斜视 30cm）。"""

    if "new_image" not in _cache:
        image = cv2.imread(str(NEW_IMAGE))
        if image is None:
            raise AssertionError(f"无法读取新布局画面：{NEW_IMAGE}")
        _cache["new_image"] = image
    return _cache["new_image"]  # type: ignore[return-value]


def _board():
    """检测并缓存新布局的黑板结果。"""

    if "board" not in _cache:
        board = detect_board(_new_image())
        if board is None:
            raise AssertionError("新布局画面中没有检测到黑色工作板")
        _cache["board"] = board
    return _cache["board"]


def _segmenter() -> YoloSegmenter:
    """加载并缓存 GPU 模型。"""

    if "segmenter" not in _cache:
        segmenter = YoloSegmenter(MODEL_PATH)
        segmenter.load()
        _cache["segmenter"] = segmenter
    return _cache["segmenter"]  # type: ignore[return-value]


def _pipeline_result() -> VisionFrameResult:
    """用真实模型跑一帧完整流水线并缓存结果。"""

    if "frame_result" not in _cache:
        pipeline = VisionPipeline(
            segmenter=_segmenter(),
            confidence_threshold=0.05,
            transform_matrix=PIXEL_TO_WORKSPACE_MATRIX,
            board_corners_mm=_board().corners_mm,
            block_height_mm=BLOCK_HEIGHT_MM,
        )
        try:
            result = pipeline.process_frame(
                _new_image(),
                1,
                time.time_ns(),
            )
        finally:
            pipeline.close()
        _cache["frame_result"] = result
    return _cache["frame_result"]  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 各项检查
# ---------------------------------------------------------------------------


def check_workspace_mapping() -> str:
    """四组点换算矩阵，并把图像中心换算为黑板中心。"""

    pixels = np.array(
        [[0.0, 0.0], [1720.0, 0.0], [1720.0, 1360.0], [0.0, 1360.0]],
        dtype=np.float32,
    )
    millimeters = np.array(
        [[0.0, 0.0], [430.0, 0.0], [430.0, 340.0], [0.0, 340.0]],
        dtype=np.float32,
    )
    matrix = calculate_mapping(pixels, millimeters)
    center = pixel_to_workspace_mm(
        matrix,
        np.array([[860.0, 680.0]], dtype=np.float32),
    )[0]
    np.testing.assert_allclose(center, [215.0, 170.0], atol=1e-3)
    return f"中心=({center[0]:.2f},{center[1]:.2f}) mm"


def check_calibration_matrix() -> str:
    """标定矩阵应把标定时的黑板四角还原为期望毫米角点。"""

    predicted = pixel_to_workspace_mm(
        PIXEL_TO_WORKSPACE_MATRIX,
        VALIDATION_CORNER_PIXELS,
    )
    errors = np.linalg.norm(predicted - EXPECTED_CORNERS_MM, axis=1)
    max_error = float(np.max(errors))
    assert max_error <= 10.0, f"标定误差过大：{max_error:.2f} mm"
    return f"最大角点误差={max_error:.2f} mm"


def check_yolo_postprocess() -> str:
    """合成一组模型输出，验证解析、筛选和像素框还原。"""

    detection = np.zeros((1, 116, 8400), dtype=np.float32)
    prototypes = np.zeros((1, 32, 160, 160), dtype=np.float32)

    # 第 0 个候选：中心 (320,320)、64×64、类别 0 分数 0.90。
    detection[0, 0, 0] = 320.0
    detection[0, 1, 0] = 320.0
    detection[0, 2, 0] = 64.0
    detection[0, 3, 0] = 64.0
    detection[0, 4, 0] = 0.90

    parsed = parse_yolo_segmentation_output(detection, prototypes)
    assert parsed.boxes_xywh.shape == (8400, 4)
    assert parsed.class_scores.shape == (8400, 80)
    assert parsed.mask_coefficients.shape == (8400, 32)
    assert parsed.mask_prototypes.shape == (32, 160, 160)

    selected = filter_candidates_above_threshold(parsed, 0.5)
    assert len(selected) == 1, f"应保留 1 个候选，实际 {len(selected)}"
    class_id, target = selected[0]
    assert class_id == 0
    assert abs(target.confidence - 0.90) < 1e-6

    x1, y1, x2, y2 = convert_selected_box_to_pixels(
        target,
        model_input_size=640,
        original_width=1280,
        original_height=960,
    )
    assert abs((x2 - x1) - 128.0) < 1e-3, f"框宽应缩放为 128，实际 {x2 - x1}"
    assert abs((y2 - y1) - 96.0) < 1e-3, f"框高应缩放为 96，实际 {y2 - y1}"
    return f"框=({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f})"


def check_color_detection() -> str:
    """样例图中四色方块全部识别，且按红蓝绿黄排序。"""

    targets = detect_color_targets(_sample_image())
    labels = [target.color for target in targets]
    assert labels == list(COLOR_PRIORITY), f"四色结果不符：{labels}"
    detail = " ".join(
        f"{target.color}({target.pixel_center[0]:.0f},"
        f"{target.pixel_center[1]:.0f})"
        for target in targets
    )
    return detail


def check_board_detection() -> str:
    """新布局画面中的黑板尺寸与四角是否合理。"""

    board = _board()
    assert len(board.corners_mm) == 4
    assert abs(board.width_mm - BOARD_WIDTH_MM) <= 60.0
    assert abs(board.height_mm - BOARD_HEIGHT_MM) <= 60.0
    return (
        f"{board.width_mm:.2f}x{board.height_mm:.2f} mm "
        f"(期望 {BOARD_WIDTH_MM:.0f}x{BOARD_HEIGHT_MM:.0f})"
    )


def check_gpu_inference() -> str:
    """真实 GPU 模型加载与一次推理的输出形状。"""

    segmenter = _segmenter()
    started = time.perf_counter()
    outputs = segmenter.infer(_sample_image())
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert len(outputs) == 2, f"应有两个输出，实际 {len(outputs)}"
    assert outputs[0].shape == (1, 116, 8400), outputs[0].shape
    assert outputs[1].shape == (1, 32, 160, 160), outputs[1].shape
    return f"推理 {elapsed_ms:.1f} ms"


def check_pipeline_selection() -> str:
    """完整流水线最终选中红色，并给出工作平面坐标。"""

    result = _pipeline_result()
    assert result.selected_target is not None, "流水线没有选中颜色目标"
    assert result.selected_target.label == "blue", (
        f"新画面应选中 blue，实际 {result.selected_target.label}"
    )
    assert result.workspace_position_mm is not None
    x_mm, y_mm, z_mm = result.workspace_position_mm
    assert abs(x_mm - 228.08) <= 20.0, f"X 偏差过大：{x_mm:.2f}"
    assert abs(y_mm - 178.18) <= 20.0, f"Y 偏差过大：{y_mm:.2f}"
    assert abs(z_mm - BLOCK_HEIGHT_MM) < 1e-6
    return (
        f"选中={result.selected_target.label} "
        f"XYZ=({x_mm:.2f},{y_mm:.2f},{z_mm:.2f}) "
        f"合并={len(result.merged_targets)}"
    )


def check_shared_memory() -> str:
    """发布有效与无效记录，读回字段一致且序号递增。"""

    result = _pipeline_result()

    # 清理上一次异常退出可能残留的同名共享内存。
    try:
        leftover = SharedMemoryPublisher(SMOKE_MEMORY_NAME)
        leftover.close(unlink=True)
    except Exception:
        pass

    publisher = SharedMemoryPublisher(SMOKE_MEMORY_NAME)
    try:
        first_sequence = publisher.publish(result)
        record = read_shared_record(SMOKE_MEMORY_NAME)
        assert record.valid is True, "有效记录读回为无效"
        expected_color_code = COLOR_CODES[result.selected_target.label]
        assert record.color_code == expected_color_code, (
            f"{result.selected_target.label} 应为 "
            f"{expected_color_code}，实际 {record.color_code}"
        )
        assert record.source_code == 1, "来源应为颜色识别"
        assert record.sequence == first_sequence
        assert record.sequence % 2 == 0, "写入完成后序号应为偶数"
        assert record.frame_id == result.frame_id
        expected_x, expected_y, expected_z = result.workspace_position_mm
        assert abs(record.x_mm - expected_x) < 1e-4
        assert abs(record.y_mm - expected_y) < 1e-4
        assert abs(record.z_mm - expected_z) < 1e-4

        invalid = VisionFrameResult(
            frame_id=result.frame_id + 1,
            timestamp_ns=time.time_ns(),
            yolo_targets=[],
            color_targets=[],
            merged_targets=[],
            selected_target=None,
            workspace_position_mm=None,
        )
        second_sequence = publisher.publish(invalid)
        empty_record = read_shared_record(SMOKE_MEMORY_NAME)
        assert second_sequence > first_sequence, "序号必须递增"
        assert empty_record.valid is False, "无目标记录应为无效"
        assert empty_record.color_code == 0
    finally:
        publisher.close(unlink=True)

    return f"seq {first_sequence} -> {second_sequence}"


def check_main_importable() -> str:
    """主程序可以在不启动摄像头的情况下被导入。"""

    import main

    assert callable(main.main)
    assert main.MODEL_PATH.is_file(), f"模型路径无效：{main.MODEL_PATH}"
    return "导入正常，模型路径存在"


CHECKS = (
    ("工作平面换算", check_workspace_mapping),
    ("标定矩阵误差", check_calibration_matrix),
    ("YOLO 后处理", check_yolo_postprocess),
    ("四色识别", check_color_detection),
    ("黑板检测", check_board_detection),
    ("GPU 推理", check_gpu_inference),
    ("流水线选择", check_pipeline_selection),
    ("共享内存读写", check_shared_memory),
    ("主程序导入", check_main_importable),
)


def main() -> int:
    """依次运行全部检查并输出汇总。"""

    print("=== R0–R2 冒烟测试 ===")
    passed = 0
    for name, check in CHECKS:
        started = time.perf_counter()
        try:
            detail = check()
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - started) * 1000.0
            print(f"[FAIL] {name:<12} {elapsed:7.1f} ms  "
                  f"{type(exc).__name__}: {exc}")
        else:
            elapsed = (time.perf_counter() - started) * 1000.0
            print(f"[PASS] {name:<12} {elapsed:7.1f} ms  {detail}")
            passed += 1

    failed = len(CHECKS) - passed
    print(f"=== 结果: {passed} passed, {failed} failed ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
