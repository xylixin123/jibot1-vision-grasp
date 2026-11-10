"""定义 YOLO 原始输出解析后的数据结构。"""

from dataclasses import dataclass

import cv2
import numpy as np

from yolo_errors import InvalidYoloDataError
from yolo_detection import SelectedTarget


# 当前 YOLO 模型描述一个目标框固定使用四个数字。
BOX_VALUE_COUNT = 4

# 当前模型使用 COCO 数据集，共 80 个目标类别。
CLASS_VALUE_COUNT = 80

# 当前模型提供 32 个掩码块。
MASK_VALUE_COUNT = 32

# 每个候选目标应包含 4 个框数字、80 个类别分数和 32 个掩码数字。
EXPECTED_DETECTION_VALUE_COUNT = (
    BOX_VALUE_COUNT
    + CLASS_VALUE_COUNT
    + MASK_VALUE_COUNT
)


@dataclass(frozen=True)
class ParsedYoloOutput:
    """保存拆分后的 YOLO 原始输出。"""

    # 边界框，形状为 (预测数量, 4)。
    boxes_xywh: np.ndarray

    # 类别分数，形状为 (预测数量, 类别数量)。
    class_scores: np.ndarray

    # 掩码系数，形状为 (预测数量, 掩码通道数)。
    mask_coefficients: np.ndarray

    # 掩码原型，形状为 (掩码通道数, 原型高度, 原型宽度)。
    mask_prototypes: np.ndarray


def parse_yolo_segmentation_output(
    detection_output: np.ndarray,
    mask_prototypes: np.ndarray,
) -> ParsedYoloOutput:
    """检查 YOLO 两个原始数组，并拆成后续需要的数据。"""

    # 两个输入都必须是浮点型 NumPy 数组。
    if (
        not isinstance(detection_output, np.ndarray)
        or not np.issubdtype(detection_output.dtype, np.floating)
        or not isinstance(mask_prototypes, np.ndarray)
        or not np.issubdtype(mask_prototypes.dtype, np.floating)
    ):
        raise InvalidYoloDataError("两个模型输出都必须是浮点型 NumPy 数组")

    # 当前固定模型的检测输出必须是 (1, 116, 8400)。
    expected_detection_shape = (
        1,
        EXPECTED_DETECTION_VALUE_COUNT,
        8400,
    )
    if detection_output.shape != expected_detection_shape:
        raise InvalidYoloDataError(
            "检测输出形状不正确："
            f"应为 {expected_detection_shape}，"
            f"实际为 {detection_output.shape}"
        )

    # 当前固定模型的掩码原型必须是 (1, 32, 160, 160)。
    expected_mask_shape = (1, MASK_VALUE_COUNT, 160, 160)
    if mask_prototypes.shape != expected_mask_shape:
        raise InvalidYoloDataError(
            "掩码原型形状不正确："
            f"应为 {expected_mask_shape}，"
            f"实际为 {mask_prototypes.shape}"
        )

    # 原形状是 (1, 116, 8400)：
    # 转置后每一行代表一个候选目标，每行包含 116 个数字。
    detection_values = detection_output[0].T
    class_start = BOX_VALUE_COUNT
    class_end = class_start + CLASS_VALUE_COUNT

    # 一次完成目标框、类别分数、掩码系数和掩码原型的拆分。
    return ParsedYoloOutput(
        boxes_xywh=detection_values[:, :class_start],
        class_scores=detection_values[:, class_start:class_end],
        mask_coefficients=detection_values[:, class_end:],
        mask_prototypes=mask_prototypes[0],
    )


def filter_candidates_above_threshold(
    parsed_output: ParsedYoloOutput,
    confidence_threshold: float,
    iou_threshold: float = 0.45,
    max_area_ratio: float = 0.20,
    model_input_size: int = 640,
) -> list[tuple[int, SelectedTarget]]:
    """筛选达标目标，并按类别去除重叠框。"""

    # 分数阈值必须是 0 到 1 之间的有限数字。
    if (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, (int, float))
        or not np.isfinite(confidence_threshold)
        or not 0.0 <= confidence_threshold <= 1.0
    ):
        raise InvalidYoloDataError(
            "置信度阈值必须是 0 到 1 之间的数字"
        )

    # 重叠阈值必须位于 0 到 1 之间。
    if (
        isinstance(iou_threshold, bool)
        or not isinstance(iou_threshold, (int, float))
        or not np.isfinite(iou_threshold)
        or not 0.0 <= iou_threshold <= 1.0
    ):
        raise InvalidYoloDataError(
            "重叠框阈值必须是 0 到 1 之间的数字"
        )

    # 最大框面积比例必须位于 0 到 1 之间。
    if (
        isinstance(max_area_ratio, bool)
        or not isinstance(max_area_ratio, (int, float))
        or not np.isfinite(max_area_ratio)
        or not 0.0 < max_area_ratio <= 1.0
    ):
        raise InvalidYoloDataError(
            "最大框面积比例必须大于 0 且不超过 1"
        )

    if (
        isinstance(model_input_size, bool)
        or not isinstance(model_input_size, int)
        or model_input_size <= 0
    ):
        raise InvalidYoloDataError("模型输入尺寸必须是正整数")

    boxes_xywh = parsed_output.boxes_xywh
    class_scores = parsed_output.class_scores

    # 每个候选框取分数最高的类别，而不是每类只留一个框。
    class_ids = np.argmax(class_scores, axis=1)
    row_indexes = np.arange(class_scores.shape[0])
    confidences = class_scores[row_indexes, class_ids]

    # 计算每个框占模型画面的面积比例。
    box_areas = boxes_xywh[:, 2] * boxes_xywh[:, 3]
    max_box_area = model_input_size * model_input_size * max_area_ratio

    # 去掉无效框、过大的框和分数不足的候选框。
    valid = (
        np.isfinite(confidences)
        & np.all(np.isfinite(boxes_xywh), axis=1)
        & (boxes_xywh[:, 2] > 0)
        & (boxes_xywh[:, 3] > 0)
        & (box_areas <= max_box_area)
        & (confidences >= confidence_threshold)
    )

    valid_indexes = np.flatnonzero(valid)

    # OpenCV 需要左上角坐标，因此转换 YOLO 的中心点框。
    nms_boxes = [
        [
            float(center_x - width / 2.0),
            float(center_y - height / 2.0),
            float(width),
            float(height),
        ]
        for center_x, center_y, width, height in boxes_xywh[
            valid_indexes
        ]
    ]

    # 按类别去除重叠超过 45% 的框。
    kept_indexes = np.asarray(
        cv2.dnn.NMSBoxesBatched(
            nms_boxes,
            confidences[valid_indexes].tolist(),
            class_ids[valid_indexes].tolist(),
            float(confidence_threshold),
            float(iou_threshold),
        )
    ).reshape(-1)

    selected_targets = []

    # 只保留去重后的候选框。
    for kept_index in kept_indexes:
        candidate_index = int(valid_indexes[int(kept_index)])
        selected_targets.append(
            (
                int(class_ids[candidate_index]),
                SelectedTarget(
                    candidate_index=int(candidate_index),
                    confidence=float(confidences[candidate_index]),
                    box_xywh=boxes_xywh[candidate_index].copy(),
                    mask_coefficients=(
                        parsed_output.mask_coefficients[
                            candidate_index
                        ].copy()
                    ),
                ),
            )
        )

    return selected_targets


def convert_selected_box_to_pixels(
    selected_target: SelectedTarget,
    model_input_size: int,
    original_width: int,
    original_height: int,
) -> tuple[float, float, float, float]:
    """把模型坐标中的目标框转换为原图像素坐标。"""

    # 模型输入尺寸和原图宽高都必须为正整数。
    # bool 是 int 的子类，因此需要单独排除 True 和 False。
    if (
        isinstance(model_input_size, bool)
        or not isinstance(model_input_size, int)
        or model_input_size <= 0
        or isinstance(original_width, bool)
        or not isinstance(original_width, int)
        or original_width <= 0
        or isinstance(original_height, bool)
        or not isinstance(original_height, int)
        or original_height <= 0
    ):
        raise InvalidYoloDataError(
            "模型尺寸和原图宽高都必须是正整数，"
            f"实际为 {model_input_size}、{original_width}×{original_height}"
        )

    # 取出模型坐标中的中心点、宽度和高度。
    center_x, center_y, box_width, box_height = (
        float(value) for value in selected_target.box_xywh
    )

    # 框坐标必须都是有效数字，宽高必须大于零。
    box_values = (center_x, center_y, box_width, box_height)
    if not all(np.isfinite(value) for value in box_values):
        raise InvalidYoloDataError(f"目标框包含无效数字：{box_values}")
    if box_width <= 0 or box_height <= 0:
        raise InvalidYoloDataError(
            f"目标框宽高必须大于零，实际为 {box_width}×{box_height}"
        )

    # 原图与模型输入尺寸不同，因此横纵坐标分别缩放。
    scale_x = original_width / model_input_size
    scale_y = original_height / model_input_size
    half_width = box_width * scale_x / 2.0
    half_height = box_height * scale_y / 2.0
    scaled_center_x = center_x * scale_x
    scaled_center_y = center_y * scale_y

    # 将框从中心点格式转换为左上角和右下角格式，
    # 同时把轻微越界的坐标限制在原图范围内。
    x1 = float(np.clip(scaled_center_x - half_width, 0.0, original_width))
    y1 = float(np.clip(scaled_center_y - half_height, 0.0, original_height))
    x2 = float(np.clip(scaled_center_x + half_width, 0.0, original_width))
    y2 = float(np.clip(scaled_center_y + half_height, 0.0, original_height))

    # 裁剪后必须仍然存在有效区域。
    if x1 >= x2 or y1 >= y2:
        raise InvalidYoloDataError(
            "目标框裁剪后没有有效区域："
            f"实际为 ({x1}, {y1}, {x2}, {y2})"
        )

    return x1, y1, x2, y2


