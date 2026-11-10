"""保存筛选后的 YOLO 目标数据。"""

from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True, slots=True)
class SelectedTarget:
    """保存筛选出的一个候选目标及其原始数据。"""

    # 这个目标在 8400 个候选目标中的编号。
    candidate_index: int

    # 这个目标属于指定类别的置信度。
    confidence: float

    # 四个目标框数字：中心横坐标、中心纵坐标、宽度和高度。
    box_xywh: np.ndarray

    # 32 个掩码系数，后续用于生成这个目标的掩码。
    mask_coefficients: np.ndarray
