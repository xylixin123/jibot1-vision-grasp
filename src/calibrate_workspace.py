"""硬件位置变化后，重新计算像素到工作板毫米坐标的标定矩阵。

本工具不修改任何现有源码，只做三件事：
1. 从摄像头或图片中检测黑色工作板四角像素。
2. 用旧矩阵检查当前偏差，并算出新矩阵。
3. 打印可直接粘贴到 workspace_calibration.py 的矩阵。

用法：
    .venv\\Scripts\\python.exe src\\calibrate_workspace.py
    .venv\\Scripts\\python.exe src\\calibrate_workspace.py --image 新照片.png
    .venv\\Scripts\\python.exe src\\calibrate_workspace.py --board-width 430 --board-height 340
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from board_detection import (
    BOARD_SIZE_TOLERANCE_MM,
    _contour_candidate,
    _dark_masks,
)
from color_detection import detect_color_targets
from workspace_calibration import (
    BOARD_HEIGHT_MM,
    BOARD_WIDTH_MM,
    PIXEL_TO_WORKSPACE_MATRIX,
)
from workspace_mapping import calculate_mapping, pixel_to_workspace_mm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FRAME = PROJECT_ROOT / "outputs" / "calibration_frame.png"

CAMERA_INDEX = 0


def capture_frame(image_path: str | None) -> tuple[np.ndarray, str]:
    """读取一张待标定的画面，返回图像和来源说明。"""

    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            raise SystemExit(f"无法读取图片：{image_path}")
        return frame, f"图片 {image_path}"

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise SystemExit(f"无法打开 {CAMERA_INDEX} 号摄像头")
    try:
        # 先丢弃若干帧，等自动曝光稳定后再取图。
        for _ in range(20):
            camera.read()
        frame = None
        for _ in range(10):
            ok, candidate = camera.read()
            if ok and candidate is not None:
                frame = candidate
        if frame is None:
            raise SystemExit("摄像头读取失败")
        return frame, f"摄像头 {CAMERA_INDEX}"
    finally:
        camera.release()


def detect_board_pixel_corners(
    frame: np.ndarray,
) -> tuple[np.ndarray, float] | None:
    """只检测黑板四角的像素坐标，不依赖任何毫米矩阵。

    复用了 board_detection 内部的暗区掩码和候选筛选，
    保证与运行时检测的判定标准一致。
    """

    hsv_image = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    image_height, image_width = frame.shape[:2]

    best_points = None
    best_score = -1.0
    for mask in _dark_masks(hsv_image):
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in contours:
            candidate = _contour_candidate(
                contour,
                image_width,
                image_height,
            )
            if candidate is None:
                continue
            corners, base_score = candidate
            if base_score > best_score:
                best_score = base_score
                best_points = corners

    if best_points is None:
        return None
    return best_points, float(best_score)


def _side_lengths_mm(points: np.ndarray) -> tuple[float, float]:
    """按左上、右上、右下、左下顺序求平均宽高。"""

    top = np.linalg.norm(points[1] - points[0])
    bottom = np.linalg.norm(points[2] - points[3])
    left = np.linalg.norm(points[3] - points[0])
    right = np.linalg.norm(points[2] - points[1])
    return float((top + bottom) / 2.0), float((left + right) / 2.0)


def _format_matrix(matrix: np.ndarray) -> str:
    """按 workspace_calibration.py 的写法输出矩阵。"""

    rows = ",\n".join(
        "        [" + ", ".join(f"{value:.8f}" for value in row) + "]"
        for row in matrix
    )
    return (
        "PIXEL_TO_WORKSPACE_MATRIX = np.array(\n"
        "    [\n"
        f"{rows},\n"
        "    ],\n"
        "    dtype=np.float64,\n"
        ")"
    )


def main() -> int:
    """执行一次标定测量并打印结果。"""

    parser = argparse.ArgumentParser(description="像素到工作板毫米矩阵标定")
    parser.add_argument("--image", default=None, help="使用图片而不是摄像头")
    parser.add_argument(
        "--board-width",
        type=float,
        default=BOARD_WIDTH_MM,
        help="黑板实际宽度，单位毫米",
    )
    parser.add_argument(
        "--board-height",
        type=float,
        default=BOARD_HEIGHT_MM,
        help="黑板实际高度，单位毫米",
    )
    parser.add_argument(
        "--origin-corner",
        choices=("bottom-right", "top-left"),
        default="bottom-right",
        help="工作平面坐标原点在画面的哪一角；默认右下角（画面转 180°）",
    )
    args = parser.parse_args()

    frame, source = capture_frame(args.image)
    height_px, width_px = frame.shape[:2]
    print(f"SOURCE={source}")
    print(f"RESOLUTION={width_px}x{height_px}")

    OUTPUT_FRAME.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_FRAME), frame)
    print(f"FRAME_SAVED={OUTPUT_FRAME}")

    found = detect_board_pixel_corners(frame)
    if found is None:
        print("BOARD=NOT_FOUND")
        print("提示：保证黑板四边完整、无遮挡、光照均匀后重试。")
        return 1

    corners_px, score = found
    pixel_width, pixel_height = _side_lengths_mm(
        corners_px.astype(np.float64)
    )
    print(f"BOARD_SCORE={score:.3f}")
    print(
        "BOARD_PIXEL_CORNERS="
        + " ".join(f"({x:.1f},{y:.1f})" for x, y in corners_px)
    )
    print(f"BOARD_PIXEL_SIZE={pixel_width:.1f}x{pixel_height:.1f} px")

    # 用旧矩阵看当前偏差：判断旧矩阵是否还有效。
    old_mm = pixel_to_workspace_mm(
        PIXEL_TO_WORKSPACE_MATRIX,
        corners_px.astype(np.float64),
    )
    old_width, old_height = _side_lengths_mm(old_mm.astype(np.float64))
    print(
        f"OLD_MATRIX_MM={old_width:.2f}x{old_height:.2f} "
        f"(期望 {args.board_width:.0f}x{args.board_height:.0f})"
    )
    width_error = old_width - args.board_width
    height_error = old_height - args.board_height
    print(
        f"OLD_MATRIX_ERROR={width_error:+.2f} mm / {height_error:+.2f} mm"
    )
    within_tolerance = (
        abs(width_error) <= BOARD_SIZE_TOLERANCE_MM
        and abs(height_error) <= BOARD_SIZE_TOLERANCE_MM
    )
    print(f"OLD_MATRIX_WITHIN_TOLERANCE={'YES' if within_tolerance else 'NO'}")
    if within_tolerance and (
        abs(width_error) > 5.0 or abs(height_error) > 5.0
    ):
        print("注意：在容差内但偏差已超过 5 mm，坐标会悄悄偏移，建议重标。")

    # 用四个角点和黑板真实尺寸计算新矩阵。
    # 摄像头画面相对物理方向转 180°：原点在画面右下角，X 向左，Y 向上。
    width_mm = args.board_width
    height_mm = args.board_height
    if args.origin_corner == "bottom-right":
        workspace_corners = np.array(
            [
                [width_mm, height_mm],  # 画面左上
                [0.0, height_mm],       # 画面右上
                [0.0, 0.0],             # 画面右下 = 原点
                [width_mm, 0.0],        # 画面左下
            ],
            dtype=np.float32,
        )
    else:
        workspace_corners = np.array(
            [
                [0.0, 0.0],             # 画面左上 = 原点
                [width_mm, 0.0],        # 画面右上
                [width_mm, height_mm],  # 画面右下
                [0.0, height_mm],       # 画面左下
            ],
            dtype=np.float32,
        )
    new_matrix = calculate_mapping(corners_px, workspace_corners)

    print("NEW_MATRIX_BEGIN")
    print(_format_matrix(new_matrix))
    print("NEW_MATRIX_END")

    # 用新矩阵打印各色方块的预测坐标，供卷尺核对。
    targets = detect_color_targets(frame)
    if targets:
        print("COLOR_TARGETS_MM（新矩阵预测，请用卷尺核对）:")
        for target in targets:
            point = pixel_to_workspace_mm(
                new_matrix,
                np.array([target.pixel_center], dtype=np.float32),
            )[0]
            print(
                f"  {target.color:<6} pixel=("
                f"{target.pixel_center[0]:.1f},"
                f"{target.pixel_center[1]:.1f}) "
                f"mm=({point[0]:.1f},{point[1]:.1f})"
            )
    else:
        print("COLOR_TARGETS_MM=无颜色目标")

    print("DONE=请把上面的矩阵替换到 src/workspace_calibration.py 后复测")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
