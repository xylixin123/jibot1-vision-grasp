"""检测黑色工作板，并提供启动阶段的稳定范围确认。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from workspace_calibration import (
    BOARD_HEIGHT_MM,
    BOARD_WIDTH_MM,
    EXPECTED_CORNERS_MM,
    VALIDATION_CORNER_PIXELS,
    matrix_from_board_corners,
)
from workspace_mapping import pixel_to_workspace_mm


__all__ = [
    "BoardDetection",
    "detect_board",
    "confirm_board",
    "static_board",
]


@dataclass(frozen=True, slots=True)
class BoardDetection:
    """黑板检测结果。

    属性:
        corners_pixel:
            左上、右上、右下、左下四个像素角点。
        corners_mm:
            与 corners_pixel 对应的四个工作平面毫米角点。
        width_mm:
            上下两条边的平均宽度。
        height_mm:
            左右两条边的平均高度。
    """

    corners_pixel: tuple[tuple[float, float], ...]
    corners_mm: tuple[tuple[float, float], ...]
    width_mm: float
    height_mm: float


def static_board() -> BoardDetection:
    """无黑板时使用的固定工作区标定，不再依赖现场检测黑板。"""
    return BoardDetection(
        corners_pixel=tuple(
            (float(x), float(y)) for x, y in VALIDATION_CORNER_PIXELS
        ),
        corners_mm=tuple(
            (float(x), float(y)) for x, y in EXPECTED_CORNERS_MM
        ),
        width_mm=float(BOARD_WIDTH_MM),
        height_mm=float(BOARD_HEIGHT_MM),
    )


def detect_board(
    image: np.ndarray,
    transform_matrix: np.ndarray | None = None,
) -> BoardDetection | None:
    """从一帧 BGR 图片中检测黑色工作板。

    参数:
        image:
            OpenCV 的 H×W×3 uint8 BGR 图片。
        transform_matrix:
            可选的像素坐标到工作平面毫米坐标的 3×3 变换矩阵。
            不传时只在像素域按形状筛选，并用本次检出的四角现场生成矩阵，
            全程不参考历史标定，也不按默认尺寸拒绝候选；
            传入时按该矩阵换算，并校验估算出的黑板尺寸。

    返回:
        找到可靠黑板时返回候选得分最高的 BoardDetection；
        没有可靠候选时返回 None。

    异常:
        图片格式不合法时抛出 ValueError。
    """

    _validate_image(image)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    image_height, image_width = image.shape[:2]

    best_corners = None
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

            corners_pixel, base_score = candidate
            score = _score(corners_pixel, base_score)
            if score > best_score:
                best_score = score
                best_corners = corners_pixel

    if best_corners is None:
        return None

    if transform_matrix is not None:
        return _build_detection(best_corners, transform_matrix)

    # 现场标定：矩阵只由本次检出的四角生成，板在画面里的大小不再受限。
    live_matrix = matrix_from_board_corners(best_corners)
    return _build_detection(
        best_corners,
        live_matrix,
        check_size=False,
    )


def confirm_board(
    camera: object,
    attempts: int = 12,
    minimum_valid_frames: int = 5,
    max_corner_error_px: float = 8.0,
) -> BoardDetection | None:
    """连续读取画面，并确认黑板四角是否稳定。

    参数:
        camera:
            提供 read() -> (ok, frame) 的摄像头对象。
        attempts:
            最多读取的帧数。
        minimum_valid_frames:
            至少需要成功检测到黑板的帧数。
        max_corner_error_px:
            任一帧角点相对中位角点允许的最大像素偏差。

    返回:
        四角稳定时返回 BoardDetection，否则返回 None。

    异常:
        帧数参数不合法时抛出 ValueError。
    """

    if attempts <= 0 or minimum_valid_frames <= 0:
        raise ValueError("attempts 和 minimum_valid_frames 必须大于零")

    detections = []
    for _ in range(attempts):
        ok, frame = camera.read()
        if not ok or frame is None:
            continue
        detection = detect_board(frame)
        if detection is not None:
            detections.append(detection)

    if len(detections) < minimum_valid_frames:
        return None

    corner_stack = np.array(
        [detection.corners_pixel for detection in detections],
        dtype=np.float32,
    )
    median_corners = np.median(corner_stack, axis=0)
    distances = np.linalg.norm(
        corner_stack - median_corners[None, :, :],
        axis=2,
    )
    if float(np.max(distances)) > max_corner_error_px:
        return None

    # 用本次启动确认到的四角现场计算矩阵，本次运行内复用。
    # 矩阵由这组四角自身生成，换算结果恒为名义尺寸，不再做尺寸筛选，
    # 避免黑板在画面里位置/大小变化大时被默认尺寸误拒。
    live_matrix = matrix_from_board_corners(median_corners)
    return _build_detection(
        median_corners,
        live_matrix,
        check_size=False,
    )


# ---------------------------------------------------------------------------
# 以下为内部实现：不对外提供稳定接口。
# ---------------------------------------------------------------------------

# 多组阈值覆盖不同光照下的黑色工作板。
DARK_REGION_RANGES = ((50, 110), (70, 120), (90, 130))
MORPH_KERNEL_SIZE = (15, 15)
# 开运算核：切断画面边缘夹具、线缆等细长暗物体与黑板之间的窄连接，
# 避免它们并进黑板轮廓导致角点贴边而被判为无效。
OPEN_KERNEL_SIZE = (51, 51)

# 提取真实四边形顶点时依次尝试的近似精度比例。
QUAD_EPSILON_RATIOS = (0.02, 0.03, 0.04, 0.05)

# 工作板候选的面积、长宽比和矩形填充率范围。
MIN_AREA_RATIO = 0.08
MAX_AREA_RATIO = 0.75
MIN_ASPECT_RATIO = 1.0
MAX_ASPECT_RATIO = 1.6
MIN_FILL_RATIO = 0.60

# 检测尺寸与真实黑板尺寸之间允许的毫米误差。
BOARD_SIZE_TOLERANCE_MM = 60.0


def _validate_image(image: np.ndarray) -> None:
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


def _dark_masks(hsv_image: np.ndarray) -> Iterator[np.ndarray]:
    """生成不同光照条件下的黑色区域掩码。"""

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, OPEN_KERNEL_SIZE)
    for saturation_min, value_max in DARK_REGION_RANGES:
        lower = np.array((0, saturation_min, 0), dtype=np.uint8)
        upper = np.array((179, 255, value_max), dtype=np.uint8)
        mask = cv2.inRange(hsv_image, lower, upper)
        # 闭运算连接黑板纹理和反光造成的细小断裂。
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        yield cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)

    # 自适应阈值：处理反光条纹把暗部割成多条、固定阈值连不成整块，
    # 以及低饱和度黑色材料被饱和度下限排除的情况。
    value = cv2.GaussianBlur(hsv_image[:, :, 2], (5, 5), 0)
    _, adaptive = cv2.threshold(
        value,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    closed = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel)
    yield cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)


def _order_corners(points: np.ndarray) -> np.ndarray:
    """把四个角点排成左上、右上、右下、左下。"""

    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    by_y = points[np.argsort(points[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.array(
        [top[0], top[1], bottom[1], bottom[0]],
        dtype=np.float32,
    )


def _build_detection(
    corners_pixel: np.ndarray,
    transform_matrix: np.ndarray,
    *,
    check_size: bool = True,
) -> BoardDetection | None:
    """转换四角，并按需检查估算出的黑板尺寸。

    参数:
        check_size:
            为 True 时，换算出的宽高与默认板尺寸之差不得超过容差；
            矩阵由这组四角自身现场生成时应传 False。
    """

    ordered_pixels = _order_corners(corners_pixel)
    converted = pixel_to_workspace_mm(transform_matrix, ordered_pixels)

    # 对边分别求平均值，以减小透视和边缘像素造成的误差。
    top = np.linalg.norm(converted[1] - converted[0])
    bottom = np.linalg.norm(converted[2] - converted[3])
    left = np.linalg.norm(converted[3] - converted[0])
    right = np.linalg.norm(converted[2] - converted[1])
    width_mm = float((top + bottom) / 2.0)
    height_mm = float((left + right) / 2.0)

    if check_size:
        if abs(width_mm - BOARD_WIDTH_MM) > BOARD_SIZE_TOLERANCE_MM:
            return None
        if abs(height_mm - BOARD_HEIGHT_MM) > BOARD_SIZE_TOLERANCE_MM:
            return None

    return BoardDetection(
        corners_pixel=tuple(
            (float(x), float(y)) for x, y in ordered_pixels
        ),
        corners_mm=tuple(
            (float(x), float(y)) for x, y in converted
        ),
        width_mm=width_mm,
        height_mm=height_mm,
    )


def _quad_points(contour: np.ndarray) -> np.ndarray | None:
    """提取真实四边形顶点，保留斜视造成的梯形形状。

    不使用 minAreaRect，因为斜视时黑板在画面里是梯形，
    最小外接矩形的角点不是黑板真实角点。
    """

    hull = cv2.convexHull(contour)
    perimeter = float(cv2.arcLength(hull, True))
    if perimeter <= 0.0:
        return None
    for ratio in QUAD_EPSILON_RATIOS:
        approx = cv2.approxPolyDP(hull, ratio * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None


def _refine_quad(
    contour: np.ndarray,
    quad: np.ndarray,
) -> np.ndarray:
    """用四条边的直线拟合交点，修正粗糙四边形的角点位置。"""

    points = contour.reshape(-1, 2).astype(np.float32)
    ordered = _order_corners(quad)
    lines = []
    for index in range(4):
        start = ordered[index]
        end = ordered[(index + 1) % 4]
        edge = end - start
        length = float(np.linalg.norm(edge))
        if length <= 1e-6:
            return ordered
        unit = edge / length
        relative = points - start
        along = (relative @ unit) / length
        distance = np.abs(
            relative[:, 0] * unit[1] - relative[:, 1] * unit[0]
        )
        # 只取边中间段的点，避开角点附近的圆弧。
        selected = points[
            (along > 0.08) & (along < 0.92) & (distance < 3.0)
        ]
        if len(selected) < 10:
            return ordered
        vx, vy, x0, y0 = cv2.fitLine(
            selected,
            cv2.DIST_HUBER,
            0,
            0.01,
            0.01,
        ).ravel()
        lines.append((np.array([x0, y0], dtype=np.float64),
                      np.array([vx, vy], dtype=np.float64)))

    refined = []
    for index in range(4):
        first_point, first_direction = lines[(index - 1) % 4]
        second_point, second_direction = lines[index]
        matrix = np.column_stack([first_direction, -second_direction])
        if abs(float(np.linalg.det(matrix))) < 1e-6:
            return ordered
        scale = np.linalg.solve(matrix, second_point - first_point)
        refined.append(first_point + scale[0] * first_direction)
    return np.array(refined, dtype=np.float32)


def _contour_candidate(
    contour: np.ndarray,
    image_width: int,
    image_height: int,
) -> tuple[np.ndarray, float] | None:
    """检查轮廓是否像黑板，并返回四边形角点和基础得分。"""

    contour_area = float(cv2.contourArea(contour))
    area_ratio = contour_area / (float(image_width) * float(image_height))
    if not MIN_AREA_RATIO <= area_ratio <= MAX_AREA_RATIO:
        return None

    corners = _quad_points(contour)
    if corners is None:
        return None

    ordered = _order_corners(_refine_quad(contour, corners))

    # 任一角点贴到或超出画面边界时四角不完整，不能当作整块黑板。
    # 按细化后的四边形角点判断，避免外接框和粗近似被附近物体带偏。
    if (
        np.any(ordered[:, 0] <= 1.0)
        or np.any(ordered[:, 1] <= 1.0)
        or np.any(ordered[:, 0] >= image_width - 2.0)
        or np.any(ordered[:, 1] >= image_height - 2.0)
    ):
        return None
    top = float(np.linalg.norm(ordered[1] - ordered[0]))
    bottom = float(np.linalg.norm(ordered[2] - ordered[3]))
    left = float(np.linalg.norm(ordered[3] - ordered[0]))
    right = float(np.linalg.norm(ordered[2] - ordered[1]))
    width = (top + bottom) / 2.0
    height = (left + right) / 2.0
    if width <= 0.0 or height <= 0.0:
        return None

    aspect_ratio = max(width, height) / min(width, height)
    if not MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
        return None

    quad_area = float(cv2.contourArea(ordered))
    if quad_area <= 0.0:
        return None
    fill_ratio = contour_area / quad_area
    if fill_ratio < MIN_FILL_RATIO:
        return None

    return ordered, area_ratio * fill_ratio


def _score(
    corners_pixel: np.ndarray,
    base_score: float,
) -> float:
    """用像素四角的宽高比误差修正候选得分。

    只在像素域比较，不依赖任何历史标定矩阵。
    """
    top = float(np.linalg.norm(corners_pixel[1] - corners_pixel[0]))
    bottom = float(np.linalg.norm(corners_pixel[2] - corners_pixel[3]))
    left = float(np.linalg.norm(corners_pixel[3] - corners_pixel[0]))
    right = float(np.linalg.norm(corners_pixel[2] - corners_pixel[1]))
    width = (top + bottom) / 2.0
    height = (left + right) / 2.0
    if width <= 0.0 or height <= 0.0:
        return base_score
    aspect_ratio = max(width, height) / min(width, height)
    aspect_error = abs(
        aspect_ratio - BOARD_WIDTH_MM / BOARD_HEIGHT_MM
    )
    return base_score - aspect_error * 0.1
