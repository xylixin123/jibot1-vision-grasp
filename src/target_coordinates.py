"""把全部筛选后的 YOLO 目标转换为工作板物理坐标。"""

import cv2
import numpy as np

from yolo_detection import SelectedTarget
from yolo_postprocess import convert_selected_box_to_pixels
from workspace_mapping import pixel_to_workspace_mm


def filtered_targets_to_workspace_mm(
    filtered_targets: list[tuple[int, SelectedTarget]],
    model_input_size: int,
    original_width: int,
    original_height: int,
    transform_matrix: np.ndarray,
) -> list[dict[str, object]]:
    """批量转换全部筛选结果，返回每个目标的真实坐标。"""

    locations = []

    # 逐个处理筛选后的目标，不对目标数量作限制。
    for class_id, target in filtered_targets:
        # 复用现有函数，把模型框恢复为原图像素框。
        x1, y1, x2, y2 = convert_selected_box_to_pixels(
            target,
            model_input_size,
            original_width,
            original_height,
        )

        # 框中心作为该目标的定位点。
        center_u = (x1 + x2) / 2.0
        center_v = (y1 + y2) / 2.0

        # 复用现有标定函数，把像素中心转换为毫米坐标。
        workspace_point = pixel_to_workspace_mm(
            transform_matrix,
            np.array([[center_u, center_v]], dtype=np.float32),
        )[0]

        # 保留类别、分数、像素坐标和真实坐标，方便主函数输出。
        locations.append(
            {
                "class_id": int(class_id),
                "confidence": float(target.confidence),
                "pixel_box": (
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2),
                ),
                "pixel_center": (
                    float(center_u),
                    float(center_v),
                ),
                "workspace_mm": (
                    float(workspace_point[0]),
                    float(workspace_point[1]),
                ),
            }
        )

    return locations


def filter_locations_inside_board(
    locations: list[dict[str, object]],
    board_corners_mm: np.ndarray,
) -> list[dict[str, object]]:
    """只保留中心位于黑色板四边形内部的目标。

    board_corners_mm 按板子边界顺序提供四个角点：
    左上、右上、右下、左下，单位为毫米。
    本函数不假设板子从 (0, 0) 开始。
    """

    # 四个角点必须按板子边界顺序提供。
    corners = np.asarray(board_corners_mm, dtype=np.float32)
    if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
        raise ValueError("黑色板角点必须是四个有效的毫米坐标")

    # 面积为零时无法构成有效板子区域。
    if abs(cv2.contourArea(corners)) <= 0.0:
        raise ValueError("黑色板四个角点不能共线")

    filtered_locations = []

    # 使用已经换算好的 workspace_mm，不重复执行坐标转换。
    for location in locations:
        workspace_x, workspace_y = location["workspace_mm"]
        center_point = (float(workspace_x), float(workspace_y))

        # 返回值大于等于零表示点在四边形内部或边界上。
        distance = cv2.pointPolygonTest(
            corners,
            center_point,
            False,
        )
        if distance >= 0.0:
            filtered_locations.append(location)

    return filtered_locations
