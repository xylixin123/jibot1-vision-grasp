"""根据四组对应点，计算图片像素到工作板毫米坐标的换算矩阵。

坐标约定：
1. 图片坐标使用像素 (u, v)。
2. 工作板坐标使用毫米 (x, y)。
3. 工作板左上角为 (0, 0)。
4. X 轴向右，Y 轴向下。

四组点必须按相同顺序排列。例如：
    左上 → 右上 → 右下 → 左下
"""

import cv2
import numpy as np


def calculate_mapping(
    pixel_points: np.ndarray,
    workspace_points_mm: np.ndarray,
) -> np.ndarray:
    """计算像素坐标到工作板坐标的 3×3 透视换算矩阵。

    参数:
        pixel_points:
            形状必须是 (4, 2)。
            每一行依次是左上、右上、右下、左下四个点的
            图片像素坐标 (u, v)。

        workspace_points_mm:
            形状必须是 (4, 2)。
            每一行依次是上述四个点对应的
            工作板实际坐标 (x, y)，单位为毫米。

    返回:
        形状为 (3, 3) 的浮点矩阵。

    异常:
        点数量、形状或数值不合法时抛出 ValueError。
    """
    # 转成统一的小数类型，避免整数坐标导致计算误差。
    pixels = np.asarray(pixel_points, dtype=np.float32)
    workspace = np.asarray(workspace_points_mm, dtype=np.float32)

    # 必须正好提供四组二维坐标，才能计算透视换算关系。
    if pixels.shape != (4, 2) or workspace.shape != (4, 2):
        raise ValueError("两组点都必须是 4×2 坐标")

    # NaN 和无穷大无法参与坐标计算，因此直接拒绝。
    if not np.all(np.isfinite(pixels)):
        raise ValueError("像素坐标包含无效数字")
    if not np.all(np.isfinite(workspace)):
        raise ValueError("实际坐标包含无效数字")

    # OpenCV 根据四组对应点计算 3×3 透视变换矩阵。
    matrix = cv2.getPerspectiveTransform(pixels, workspace)

    # 如果矩阵中存在无效数字，说明标定点数据有问题。
    if not np.all(np.isfinite(matrix)):
        raise ValueError("坐标换算矩阵计算失败")

    # 统一返回 float64，方便后续坐标计算。
    return matrix.astype(np.float64)


def pixel_to_workspace_mm(
    transform_matrix: np.ndarray,
    pixel_points: np.ndarray,
) -> np.ndarray:
    """把图片像素坐标转换为工作板毫米坐标。

    参数:
        transform_matrix:
            calculate_mapping() 返回的 3×3 换算矩阵。
        pixel_points:
            形状为 (N, 2) 的像素坐标。
            每个点包含 (u, v) 两项。

    返回:
        形状为 (N, 2) 的毫米坐标，每行包含 (x, y)。
    """
    # 统一矩阵和小数的数据类型，避免后续计算类型不一致。
    matrix = np.asarray(transform_matrix, dtype=np.float32)
    pixels = np.asarray(pixel_points, dtype=np.float32)

    # 换算矩阵必须正好是三行三列。
    if matrix.shape != (3, 3):
        raise ValueError("坐标换算矩阵必须是 3×3")

    # 输入点必须是二维坐标，并且至少包含一个点。
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("像素点必须是 (N, 2) 坐标")
    if len(pixels) == 0:
        raise ValueError("像素点不能为空")

    # OpenCV 要求输入形状为 (N, 1, 2)。
    opencv_points = pixels.reshape(-1, 1, 2)

    # 使用透视矩阵完成像素到毫米坐标的换算。
    converted = cv2.perspectiveTransform(opencv_points, matrix)

    # 去掉 OpenCV 的中间维度，恢复为 (N, 2)。
    return converted.reshape(-1, 2).astype(np.float64)


# 直接运行本文件时，执行一个简单自检。
# 正式摄像头标定将在后续小任务中实现。
if __name__ == "__main__":
    # 假设 1720×1360 像素的画面完整对应 430×340 毫米工作板。
    pixel_points = np.array(
        [
            [0.0, 0.0],        # 左上角像素
            [1720.0, 0.0],     # 右上角像素
            [1720.0, 1360.0],  # 右下角像素
            [0.0, 1360.0],     # 左下角像素
        ],
        dtype=np.float32,
    )

    # 黑色板实际尺寸约为 430×340 毫米。
    workspace_points_mm = np.array(
        [
            [0.0, 0.0],      # 左上角实际坐标
            [430.0, 0.0],    # 右上角实际坐标
            [430.0, 340.0],  # 右下角实际坐标
            [0.0, 340.0],    # 左下角实际坐标
        ],
        dtype=np.float32,
    )

    # 计算四组点之间的透视换算矩阵。
    transform_matrix = calculate_mapping(
        pixel_points,
        workspace_points_mm,
    )

    # 图片中心像素是 (860, 680)。
    center_pixel = np.array(
        [[[860.0, 680.0]]],
        dtype=np.float32,
    )

    # 将图片中心像素换算成工作板毫米坐标。
    result = pixel_to_workspace_mm(
        transform_matrix,
        center_pixel.reshape(1, 2),
    )[0]

    # 图片中心应位于黑色板中心 (215, 170) 毫米。
    np.testing.assert_allclose(
        result,
        [215.0, 170.0],
        atol=1e-4,
    )

    # 所有检查通过时显示该提示。
    print("TEST PASSED")
