"""固定摄像头下的工作平面标定数据。

注意：
1. 本文件使用的是方块顶部所在的平面。
2. 摄像头、黑色板、机械臂底座不能移动。
3. 一旦移动，本文件中的矩阵必须重新标定。
"""

import cv2
import numpy as np

# 摄像头实际输出分辨率。
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 黑色工作板实际尺寸，单位毫米。
BOARD_WIDTH_MM = 430.0
BOARD_HEIGHT_MM = 340.0

# 方块高度，单位毫米。
BLOCK_HEIGHT_MM = 30.0

# 已验证的像素坐标到工作板毫米坐标换算矩阵。
# 输入像素 (u, v, 1)，输出工作板坐标 (x, y)。
PIXEL_TO_WORKSPACE_MATRIX = np.array(
    [
        [1.11045461, -0.02644952, -105.085856],
        [0.05276664, 1.09583166, -183.126404],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# 检查时使用的独立中心点。
VALIDATION_RED_PIXEL = np.array(
    [[[298.47, 308.53]]],
    dtype=np.float32,
)

# 黑色板中心实际坐标，单位毫米。
EXPECTED_CENTER_MM = np.array([215.0, 170.0])

# 第一版允许的最大误差。
MAX_ALLOWED_ERROR_MM = 10.0


if __name__ == "__main__":
    # 使用保存的矩阵转换红方块中心像素。
    predicted_center_mm = cv2.perspectiveTransform(
        VALIDATION_RED_PIXEL,
        PIXEL_TO_WORKSPACE_MATRIX,
    )[0, 0]

    # 计算预测坐标与黑板中心之间的误差。
    error_mm = float(
        np.linalg.norm(predicted_center_mm - EXPECTED_CENTER_MM)
    )

    print(f"PREDICTED_MM={predicted_center_mm}")
    print(f"ERROR_MM={error_mm:.2f}")

    # 误差超过 10 毫米时停止。
    if error_mm > MAX_ALLOWED_ERROR_MM:
        raise AssertionError(
            f"标定误差过大：{error_mm:.2f} mm"
        )

    print("CALIBRATION TEST PASSED")
