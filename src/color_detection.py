"""识别固定画面中的红、蓝、绿、黄四色方块。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from workspace_mapping import pixel_to_workspace_mm


__all__ = [
    "DetectedColor",
    "detect_color_targets",
    "select_priority_target",
]


@dataclass(frozen=True, slots=True)
class DetectedColor:
    """一个颜色方块的像素检测结果。

    属性:
        color:
            颜色名称，只会是 red、blue、green 或 yellow。
        pixel_center:
            颜色区域重心，格式为 (u, v)，单位是像素。
        pixel_box:
            外接框，格式为 (左, 上, 右, 下)，单位是像素。
        area:
            颜色轮廓面积，单位是平方像素。
        angle_deg:
            方块在工作板坐标系下的朝向角（度），归一化到 [-45, 45)。
            未提供坐标变换矩阵时为图像坐标系角度。
        pixel_corners:
            按真实工作板坐标回投到图像的旋转框四个角点，用于在画面上
            画出有方向的方块框，而不是正立外接矩形。
    """

    color: str
    pixel_center: tuple[float, float]
    pixel_box: tuple[int, int, int, int]
    area: int
    angle_deg: float = 0.0
    pixel_corners: tuple[tuple[float, float], ...] = ()


def detect_color_targets(
    image: np.ndarray,
    transform_matrix: np.ndarray | None = None,
) -> list[DetectedColor]:
    """检测图片中的四色方块。

    参数:
        image:
            OpenCV 的 H×W×3 uint8 BGR 图片。
        transform_matrix:
            可选的 3×3 像素→工作板毫米坐标变换矩阵；
            提供后会先把方块轮廓映射到工作板坐标系再计算真实朝向。

    返回:
        按红、蓝、绿、黄排列的有效颜色目标。
        没有目标时返回空列表。

    异常:
        图片格式不合法时抛出 ValueError。
    """

    height, width = _validate_bgr_image(image)
    image_area = width * height
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    targets = []
    for color in COLOR_PRIORITY:
        target = _find_color_target(
            hsv_image, color, image_area, transform_matrix
        )
        if target is not None:
            targets.append(target)
    return targets


def select_priority_target(
    targets: list[DetectedColor],
) -> DetectedColor | None:
    """按红、蓝、绿、黄选择优先级最高的目标。

    参数:
        targets:
            颜色检测结果，可以包含任意顺序的颜色目标。

    返回:
        优先级最高的目标；输入为空时返回 None。

    异常:
        目标中包含未知颜色时抛出 ValueError。
    """

    if not targets:
        return None

    priority = _priority_index()
    for target in targets:
        if target.color not in priority:
            raise ValueError(f"未知目标颜色：{target.color}")

    return min(targets, key=lambda target: priority[target.color])


# ---------------------------------------------------------------------------
# 以下为内部实现：不对外提供稳定接口。
# ---------------------------------------------------------------------------

# 第一版抓取顺序固定为红、蓝、绿、黄。
COLOR_PRIORITY = ("red", "blue", "green", "yellow")

# OpenCV HSV：H 为 0–179，S、V 为 0–255。
# 当前范围针对固定摄像头和照明，环境变化时需要重新验证。
COLOR_HSV_RANGES = {
    "red": (
        # 红色跨越 H=0，因此合并色相两端。
        # 下限放宽以纳入方块斜视时的暗红侧面，避免只抓到部分顶面导致填充率不足。
        ((0, 110, 35), (10, 255, 255)),
        ((165, 110, 35), (179, 255, 255)),
    ),
    "blue": (
        # 亮度下限用于减少黑色板上的蓝色反光噪点。
        ((95, 100, 80), (135, 255, 255)),
    ),
    "green": (((35, 100, 40), (95, 255, 255)),),
    "yellow": (
        # 饱和度下限用于排除黄色桌面。
        ((15, 100, 50), (38, 255, 255)),
    ),
}

# 轮廓面积按整图比例过滤，兼容不同分辨率。
MIN_AREA_RATIO = 0.0005
MAX_AREA_RATIO = 0.02

# 方块应接近方形，并基本填满外接框。
MIN_ASPECT_RATIO = 0.5
MAX_ASPECT_RATIO = 2.0
MIN_FILL_RATIO = 0.5


def _priority_index() -> dict[str, int]:
    """返回颜色名称到优先级序号的映射。"""

    return {
        color: index
        for index, color in enumerate(COLOR_PRIORITY)
    }


def _validate_bgr_image(image: np.ndarray) -> tuple[int, int]:
    """检查 OpenCV BGR 图片格式。"""

    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.shape[0] <= 0
        or image.shape[1] <= 0
    ):
        raise ValueError("image 必须是 H×W×3 的 uint8 BGR 图片")
    return int(image.shape[0]), int(image.shape[1])


def _build_color_mask(
    hsv_image: np.ndarray,
    color: str,
) -> np.ndarray:
    """生成指定颜色的二值掩码。"""

    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    for lower, upper in COLOR_HSV_RANGES[color]:
        mask = cv2.bitwise_or(
            mask,
            cv2.inRange(
                hsv_image,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8),
            ),
        )

    # 开运算去除反光噪点，闭运算填补颜色区域中的小空洞。
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _is_valid_block_contour(
    contour: np.ndarray,
    image_area: int,
) -> bool:
    """按面积、长宽比和填充率判断轮廓是否像方块。"""

    contour_area = float(cv2.contourArea(contour))
    if not MIN_AREA_RATIO <= contour_area / image_area <= MAX_AREA_RATIO:
        return False

    _, _, width, height = cv2.boundingRect(contour)
    if width <= 0 or height <= 0:
        return False
    if not MIN_ASPECT_RATIO <= width / height <= MAX_ASPECT_RATIO:
        return False

    return contour_area / float(width * height) >= MIN_FILL_RATIO


def _oriented_angle_from_rect(rect: tuple) -> float:
    """把 cv2.minAreaRect 的角度归一化为长边方向角 [-45, 45)。"""

    (_, (width, height), angle) = rect
    angle = float(angle)
    if width < height:
        angle += 90.0
    return ((angle + 45.0) % 90.0) - 45.0


def _block_geometry(
    contour: np.ndarray,
    transform_matrix: np.ndarray | None,
) -> tuple[float, tuple[tuple[float, float], ...]]:
    """计算方块真实朝向角，并把工作板旋转框四角回投到图像坐标。"""

    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float32)
    if transform_matrix is not None:
        board_points = pixel_to_workspace_mm(
            transform_matrix, hull
        ).astype(np.float32)
        board_rect = cv2.minAreaRect(board_points)
        angle_deg = _oriented_angle_from_rect(board_rect)
        board_corners = cv2.boxPoints(board_rect).astype(np.float32)
        inverse_matrix = np.linalg.inv(
            np.asarray(transform_matrix, dtype=np.float64)
        ).astype(np.float32)
        image_corners = pixel_to_workspace_mm(
            inverse_matrix, board_corners.reshape(-1, 2)
        )
        corners = tuple(
            (float(x), float(y)) for x, y in image_corners
        )
        return angle_deg, corners

    image_rect = cv2.minAreaRect(hull)
    angle_deg = _oriented_angle_from_rect(image_rect)
    image_corners = cv2.boxPoints(image_rect).astype(np.float64)
    corners = tuple((float(x), float(y)) for x, y in image_corners)
    return angle_deg, corners


def _find_color_target(
    hsv_image: np.ndarray,
    color: str,
    image_area: int,
    transform_matrix: np.ndarray | None = None,
) -> DetectedColor | None:
    """查找指定颜色中面积最大的有效方块。"""

    mask = _build_color_mask(hsv_image, color)
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    valid_contours = [
        contour
        for contour in contours
        if _is_valid_block_contour(contour, image_area)
    ]
    if not valid_contours:
        return None

    # 同色多个候选时固定保留面积最大的一个。
    contour = max(valid_contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(contour))
    moments = cv2.moments(contour)
    if moments["m00"] <= 0.0:
        return None

    center_x = float(moments["m10"] / moments["m00"])
    center_y = float(moments["m01"] / moments["m00"])
    angle_deg, pixel_corners = _block_geometry(contour, transform_matrix)
    left, top, width, height = cv2.boundingRect(contour)
    return DetectedColor(
        color=color,
        pixel_center=(center_x, center_y),
        pixel_box=(int(left), int(top), int(left + width), int(top + height)),
        area=int(round(contour_area)),
        angle_deg=angle_deg,
        pixel_corners=pixel_corners,
    )
