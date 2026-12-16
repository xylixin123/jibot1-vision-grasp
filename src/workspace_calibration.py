"""固定摄像头下的工作平面标定数据。

坐标约定（2026-12-15 起，摄像头画面相对物理方向转 180°）：
- 原点 (0, 0) 在画面右下角（对应黑板实际的左上角）。
- X 轴沿 34 cm 边向画面左，Y 轴沿 26 cm 边向画面向上。
- 因此画面左上角是 (340, 260)，右上角是 (0, 260)，左下角是 (340, 0)。

注意：
1. 本文件中的矩阵由黑板四角标定，对应黑板所在的平面。
2. 方块顶面高出板面 30 mm，斜视时颜色中心存在视差偏移，
   需要用卷尺抽检一次（见 calibration_frame 的预测坐标）。
3. 摄像头、黑色板、机械臂底座不能移动。
4. 一旦移动，本文件中的矩阵必须重新标定。
"""

import cv2
import numpy as np

from workspace_mapping import calculate_mapping

# 摄像头实际输出分辨率。
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 黑色工作板实际尺寸，单位毫米。
BOARD_WIDTH_MM = 340.0
BOARD_HEIGHT_MM = 260.0

# 方块高度，单位毫米。
BLOCK_HEIGHT_MM = 30.0

# 2026-12-15 重新标定：
# 摄像头距平面 30 cm、斜角 tan=0.3（约 16.7°）、黑色板 340×260 mm。
# 原点在画面右下角，X 向画面左，Y 向画面上。
# 输入像素 (u, v, 1)，输出工作板坐标 (x, y)。
PIXEL_TO_WORKSPACE_MATRIX = np.array(
    [
        [-0.72999393, 0.12547689, 410.89400040],
        [0.00483587, -0.71860959, 280.51336825],
        [0.00002883, 0.00070066, 1.0],
    ],
    dtype=np.float64,
)

# 标定时的黑板四角像素，顺序为画面左上、右上、右下、左下。
VALIDATION_CORNER_PIXELS = np.array(
    [
        [92.4, 22.5],
        [566.5, 21.1],
        [630.7, 394.6],
        [36.3, 390.6],
    ],
    dtype=np.float64,
)

# 与上面四角对应的期望毫米坐标（180° 约定）。
EXPECTED_CORNERS_MM = np.array(
    [
        [340.0, 260.0],
        [0.0, 260.0],
        [0.0, 0.0],
        [340.0, 0.0],
    ],
    dtype=np.float64,
)

# 第一版允许的最大误差。
MAX_ALLOWED_ERROR_MM = 10.0


def matrix_from_board_corners(corners_pixel) -> np.ndarray:
    """由现场确认到的黑板四角像素，现场计算本次运行的换算矩阵。

    参数:
        corners_pixel:
            黑板四角像素，顺序与 EXPECTED_CORNERS_MM 一致：
            画面左上、右上、右下、左下。
    返回:
        3×3 像素到工作板毫米坐标的透视矩阵。
    """

    pixels = np.asarray(corners_pixel, dtype=np.float32)
    expected = EXPECTED_CORNERS_MM.astype(np.float32)
    return calculate_mapping(pixels, expected)


if __name__ == "__main__":
    # 用保存的矩阵把标定时的黑板四角换算回毫米坐标。
    predicted_corners = cv2.perspectiveTransform(
        VALIDATION_CORNER_PIXELS.reshape(1, 4, 2),
        PIXEL_TO_WORKSPACE_MATRIX,
    )[0]

    # 计算预测四角与期望四角之间的最大误差。
    errors = np.linalg.norm(
        predicted_corners - EXPECTED_CORNERS_MM,
        axis=1,
    )
    max_error = float(np.max(errors))

    print(f"PREDICTED_CORNERS_MM={predicted_corners}")
    print(f"MAX_CORNER_ERROR_MM={max_error:.2f}")

    # 误差超过 10 毫米时停止。
    if max_error > MAX_ALLOWED_ERROR_MM:
        raise AssertionError(
            f"标定误差过大：{max_error:.2f} mm"
        )

    print("CALIBRATION TEST PASSED")
