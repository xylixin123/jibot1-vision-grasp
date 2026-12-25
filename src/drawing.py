"""在摄像头画面上绘制最终目标结果。"""

import cv2
import numpy as np


def draw_targets(
    frame: np.ndarray,
    locations: list[dict[str, object]],
) -> np.ndarray:
    """复制画面，并绘制最终目标的框、中心和真实坐标。"""

    # 复制原画面，避免绘图修改检测使用的原始图像。
    display_frame = frame.copy()

    for location in locations:
        # 取出坐标结果中已经计算好的数据。
        x1, y1, x2, y2 = location["pixel_box"]
        center_u, center_v = location["pixel_center"]
        workspace_x, workspace_y = location["workspace_mm"]
        class_id = location["class_id"]
        confidence = location["confidence"]

        # 优先画出按真实工作板坐标回投得到的旋转框；
        # 没有旋转框数据时（例如 YOLO 目标）退回正立外接框。
        corners = _drawable_corners(location.get("pixel_corners"))
        if corners is not None:
            cv2.polylines(
                display_frame,
                [corners.reshape(-1, 1, 2)],
                True,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            left = int(corners[:, 0].min())
            top = int(corners[:, 1].min())
        else:
            left, top = int(x1), int(y1)
            right, bottom = int(x2), int(y2)
            cv2.rectangle(
                display_frame,
                (left, top),
                (right, bottom),
                (0, 255, 0),
                2,
            )

        # 在框中心画一个红点。
        center = (int(center_u), int(center_v))
        cv2.circle(display_frame, center, 5, (0, 0, 255), -1)

        # 在框上方显示类别、置信度、真实毫米坐标和真实朝向角。
        label = (
            f"CLASS={class_id} "
            f"CONF={confidence:.2f} "
            f"XY=({workspace_x:.1f},{workspace_y:.1f})mm"
        )
        angle_deg = location.get("angle_deg")
        if isinstance(angle_deg, (int, float)):
            label += f" ANGLE={float(angle_deg):.1f}deg"
        cv2.putText(
            display_frame,
            label,
            (left, max(top - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    return display_frame


def _drawable_corners(pixel_corners: object) -> np.ndarray | None:
    """把旋转框四角转换为可绘制的整数坐标；无效时返回 None。"""
    if not isinstance(pixel_corners, (list, tuple)) or len(pixel_corners) != 4:
        return None
    try:
        corners = np.asarray(pixel_corners, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
        return None
    return np.round(corners).astype(np.int32)
