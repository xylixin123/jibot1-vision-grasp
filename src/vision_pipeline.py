"""并行运行 YOLO 与颜色检测，并生成唯一视觉目标。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import numpy as np

from color_detection import (
    COLOR_PRIORITY,
    DetectedColor,
    detect_color_targets,
)
from target_coordinates import (
    filter_locations_inside_board,
    filtered_targets_to_workspace_mm,
)
from yolo_detection import SelectedTarget
from yolo_postprocess import (
    filter_candidates_above_threshold,
    parse_yolo_segmentation_output,
)
from workspace_mapping import pixel_to_workspace_mm


@dataclass(frozen=True, slots=True)
class VisionTarget:
    """YOLO 和颜色结果合并后的统一目标。"""

    # 目标来源："yolo" 或 "color"。
    source: str
    # YOLO 类别名或项目颜色名。
    label: str
    # YOLO 置信度；颜色检测没有置信度，因此为 None。
    confidence: float | None
    # 目标中心在原图中的像素坐标。
    pixel_center: tuple[float, float]
    # 目标在原图中的外接框。
    pixel_box: tuple[int, int, int, int]
    # 像素中心转换到工作板后的 (X, Y) 毫米坐标。
    workspace_mm: tuple[float, float]
    # 目标颜色区域或 YOLO 外接框的面积，单位为平方像素。
    area: int
    # 这两项用于确认 YOLO 和颜色结果来自同一帧。
    frame_id: int
    timestamp_ns: int
    # 方块在工作板坐标系下的朝向角（度），归一化到 [-45, 45)。
    angle_deg: float = 0.0
    # 按真实工作板旋转框回投到图像的四个角点，供绘制有方向的框。
    pixel_corners: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class VisionFrameResult:
    """保存同一帧的检测、合并和最终选择结果。"""

    frame_id: int
    timestamp_ns: int
    yolo_targets: list[VisionTarget]
    color_targets: list[VisionTarget]
    merged_targets: list[VisionTarget]
    selected_target: VisionTarget | None
    workspace_position_mm: tuple[float, float, float] | None


class VisionPipeline:
    """管理两个检测线程，并在主线程合并和选择目标。"""

    def __init__(
        self,
        segmenter: object,
        confidence_threshold: float,
        transform_matrix: np.ndarray,
        board_corners_mm: np.ndarray,
        block_height_mm: float,
        duplicate_iou_threshold: float = 0.5,
    ) -> None:
        """创建两个固定检测线程和坐标转换配置。

        参数:
            segmenter:
                提供 infer(image) 与 image_size 的 YOLO 推理对象。
            confidence_threshold:
                YOLO 置信度过滤阈值。
            transform_matrix:
                像素坐标到工作平面毫米坐标的 3×3 矩阵。
            board_corners_mm:
                黑板四个毫米角点，顺序不影响内部处理。
            block_height_mm:
                当前目标工作平面的 Z 高度。
            duplicate_iou_threshold:
                YOLO 与颜色框判为重复目标的最小 IoU。
        """

        # 模型只由 YOLO 单线程访问，避免 GPU 推理对象被并发调用。
        # transform_matrix 固定用于把像素坐标转换为工作板毫米坐标。
        self._segmenter = segmenter
        self._confidence_threshold = float(confidence_threshold)
        self._transform_matrix = np.asarray(
            transform_matrix,
            dtype=np.float64,
        ).copy()
        self._block_height_mm = float(block_height_mm)

        corners = np.asarray(board_corners_mm, dtype=np.float32)
        if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
            raise ValueError("board_corners_mm 必须是四个有效坐标")
        self._board_corners_mm = corners.copy()

        if not 0.0 <= duplicate_iou_threshold <= 1.0:
            raise ValueError("duplicate_iou_threshold 必须在 0 到 1 之间")
        self._duplicate_iou_threshold = float(duplicate_iou_threshold)

        # process_frame 使用该锁保证同一时间只处理一个完整帧。
        # 锁覆盖“提交两个任务并等待两路结果”的整个过程，
        # 因此不会出现第 2 帧任务混入第 1 帧结果的情况。
        self._process_lock = Lock()

        # 两个执行器各自只有一个工作线程，并在首次提交任务时创建。
        # 之后的帧会复用这两个线程，避免每帧重复创建线程。
        #
        # YOLO 和颜色任务提交到不同执行器，因此可以同时执行；
        # YOLO 模型也只会在 vision-yolo 线程中被访问。
        self._yolo_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="vision-yolo",
        )
        self._color_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="vision-color",
        )
        self._closed = False

    def process_frame(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp_ns: int,
    ) -> VisionFrameResult:
        """并行检测一帧，并返回合并后的完整视觉结果。

        参数:
            frame:
                OpenCV 的 H×W×3 uint8 BGR 图片。
            frame_id:
                单调递增的画面编号。
            timestamp_ns:
                画面采集的 Unix 纳秒时间。

        返回:
            包含 YOLO、颜色、合并和最终目标的结果。

        异常:
            流水线已关闭、编号非法或检测线程失败时抛出异常。
        """

        if self._closed:
            raise RuntimeError("VisionPipeline 已关闭")
        if frame_id < 0 or timestamp_ns < 0:
            raise ValueError("frame_id 和 timestamp_ns 不能为负数")

        with self._process_lock:
            # 两个任务先连续提交，随后才等待结果，因此可以并行执行。
            yolo_future = self._yolo_executor.submit(
                self._run_yolo,
                frame,
                frame_id,
                timestamp_ns,
            )
            color_future = self._color_executor.submit(
                self._run_color,
                frame,
                frame_id,
                timestamp_ns,
            )
            yolo_result = yolo_future.result()
            color_result = color_future.result()

            if (
                yolo_result.frame_id != frame_id
                or color_result.frame_id != frame_id
            ):
                raise RuntimeError("YOLO 和颜色结果不是同一帧")

            image_height, image_width = frame.shape[:2]
            yolo_locations = self._yolo_locations(
                yolo_result.yolo_targets or [],
                image_width,
                image_height,
            )
            color_locations = self._color_locations(
                color_result.color_targets or []
            )

            # 两路结果先统一过滤黑板外目标，再执行跨来源去重。
            yolo_locations = filter_locations_inside_board(
                yolo_locations,
                self._board_corners_mm,
            )
            color_locations = filter_locations_inside_board(
                color_locations,
                self._board_corners_mm,
            )
            merged_locations = self._merge_locations(
                yolo_locations,
                color_locations,
            )

            # 第一版只从颜色目标中选择抓取目标。
            selected_location = self._select_color_location(color_locations)
            yolo_targets = self._to_vision_targets(
                yolo_locations,
                frame_id,
                timestamp_ns,
            )
            color_targets = self._to_vision_targets(
                color_locations,
                frame_id,
                timestamp_ns,
            )
            merged_targets = self._to_vision_targets(
                merged_locations,
                frame_id,
                timestamp_ns,
            )
            selected_target = None
            workspace_position_mm = None
            if selected_location is not None:
                selected_target = self._to_vision_targets(
                    [selected_location],
                    frame_id,
                    timestamp_ns,
                )[0]
                workspace_x, workspace_y = selected_target.workspace_mm
                workspace_position_mm = (
                    workspace_x,
                    workspace_y,
                    self._block_height_mm,
                )

            return VisionFrameResult(
                frame_id=frame_id,
                timestamp_ns=timestamp_ns,
                yolo_targets=yolo_targets,
                color_targets=color_targets,
                merged_targets=merged_targets,
                selected_target=selected_target,
                workspace_position_mm=workspace_position_mm,
            )

    def close(self) -> None:
        """关闭两个检测线程，重复调用不会产生副作用。"""

        if self._closed:
            return
        self._closed = True
        self._yolo_executor.shutdown(wait=True)
        self._color_executor.shutdown(wait=True)

    def __enter__(self) -> "VisionPipeline":
        """进入上下文时直接返回当前流水线。"""

        return self

    def __exit__(self, *args: object) -> None:
        """离开上下文时自动关闭检测线程。"""

        self.close()


    def _run_yolo(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp_ns: int,
    ) -> _SourceResult:
        """在 YOLO 线程内完成推理和线程内过滤。"""

        # 这里运行在 vision-yolo 工作线程中。
        # 原始模型输出先解析，再完成置信度、尺寸和 NMS 过滤。
        raw_outputs = self._segmenter.infer(frame)
        parsed_output = parse_yolo_segmentation_output(
            raw_outputs[0],
            raw_outputs[1],
        )
        filtered_targets = filter_candidates_above_threshold(
            parsed_output,
            self._confidence_threshold,
        )
        return _SourceResult(
            frame_id=frame_id,
            timestamp_ns=timestamp_ns,
            yolo_targets=filtered_targets,
        )

    def _run_color(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp_ns: int,
    ) -> _SourceResult:
        """在颜色线程内完成颜色检测和线程内过滤。"""

        # 这里运行在 vision-color 工作线程中。
        # detect_color_targets 内部已经完成 HSV、轮廓、面积和形状过滤。
        return _SourceResult(
            frame_id=frame_id,
            timestamp_ns=timestamp_ns,
            color_targets=detect_color_targets(
                frame, self._transform_matrix
            ),
        )

    def _yolo_locations(
        self,
        targets: list[tuple[int, SelectedTarget]],
        image_width: int,
        image_height: int,
    ) -> list[dict[str, object]]:
        """把 YOLO 结果转换为统一的像素和工作平面坐标。"""

        # YOLO 输出尺寸固定为 640×640，原图尺寸可能不同。
        # 该函数先恢复原图像素框，再把框中心转换为工作板毫米坐标。
        locations = filtered_targets_to_workspace_mm(
            targets,
            int(self._segmenter.image_size),
            image_width,
            image_height,
            self._transform_matrix,
        )
        for location in locations:
            # 补充与颜色目标共用的字段，方便后续统一合并。
            x1, y1, x2, y2 = location["pixel_box"]
            location.update(
                {
                    "source": "yolo",
                    "label": f"class_{int(location['class_id'])}",
                    "confidence": float(location["confidence"]),
                    "area": int(
                        round((float(x2) - float(x1)) *
                              (float(y2) - float(y1)))
                    ),
                }
            )
        return locations

    def _color_locations(
        self,
        targets: list[DetectedColor],
    ) -> list[dict[str, object]]:
        """把颜色结果转换为统一的像素和工作平面坐标。"""

        locations = []
        for target in targets:
            # 颜色中心本身已经是原图像素坐标，只需转换到工作板坐标。
            center_u, center_v = target.pixel_center
            workspace_point = pixel_to_workspace_mm(
                self._transform_matrix,
                np.array([[center_u, center_v]], dtype=np.float32),
            )[0]
            locations.append(
                {
                    "source": "color",
                    "label": target.color,
                    "confidence": None,
                    "pixel_box": target.pixel_box,
                    "pixel_center": target.pixel_center,
                    "workspace_mm": (
                        float(workspace_point[0]),
                        float(workspace_point[1]),
                    ),
                    "area": target.area,
                    "angle_deg": float(target.angle_deg),
                    "pixel_corners": target.pixel_corners,
                }
            )
        return locations

    def _to_vision_targets(
        self,
        locations: list[dict[str, object]],
        frame_id: int,
        timestamp_ns: int,
    ) -> list[VisionTarget]:
        """把位置字典转换为对外统一的目标对象。"""

        # 过渡阶段使用字典兼容现有坐标函数；
        # 对外返回不可变的 VisionTarget，避免后续步骤修改检测结果。
        return [
            VisionTarget(
                source=str(location["source"]),
                label=str(location["label"]),
                confidence=location["confidence"],
                pixel_center=location["pixel_center"],
                pixel_box=location["pixel_box"],
                workspace_mm=location["workspace_mm"],
                area=int(location["area"]),
                frame_id=frame_id,
                timestamp_ns=timestamp_ns,
                angle_deg=float(location.get("angle_deg", 0.0)),
                pixel_corners=tuple(
                    location.get("pixel_corners", ()) or ()
                ),
            )
            for location in locations
        ]

    def _merge_locations(
        self,
        yolo_locations: list[dict[str, object]],
        color_locations: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        """合并两路结果，并在空间重叠时优先保留颜色目标。"""

        # 建立一个颜色框列表。每个 YOLO 框都要与这些颜色框比较 IoU。
        color_boxes = [
            tuple(float(value) for value in location["pixel_box"])
            for location in color_locations
        ]
        kept_yolo_locations = []
        for location in yolo_locations:
            yolo_box = tuple(
                float(value) for value in location["pixel_box"]
            )
            # 当前第一版以颜色识别为抓取依据。
            # 因此 YOLO 与颜色框明显重叠时，删除 YOLO 重复框。
            overlaps_color = any(
                _box_iou(yolo_box, color_box) >= self._duplicate_iou_threshold
                for color_box in color_boxes
            )
            if not overlaps_color:
                kept_yolo_locations.append(location)

        # 颜色目标排在前面；YOLO-only 目标保留为辅助检测结果。
        return color_locations + kept_yolo_locations

    def _select_color_location(
        self,
        color_locations: list[dict[str, object]],
    ) -> dict[str, object] | None:
        """从颜色目标中按红、蓝、绿、黄选择最终目标。"""

        if not color_locations:
            return None

        priority = {
            color: index
            for index, color in enumerate(COLOR_PRIORITY)
        }
        return min(
            color_locations,
            key=lambda location: priority[str(location["label"])],
        )


# ---------------------------------------------------------------------------
# 以下为内部实现：不对外提供稳定接口。
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _SourceResult:
    """保存单个检测线程的过滤结果和帧标识。"""

    frame_id: int
    timestamp_ns: int
    yolo_targets: list[tuple[int, SelectedTarget]] | None = None
    color_targets: list[DetectedColor] | None = None


def _box_iou(
    first_box: tuple[float, float, float, float],
    second_box: tuple[float, float, float, float],
) -> float:
    """计算两个像素框的交并比。"""

    first_left, first_top, first_right, first_bottom = first_box
    second_left, second_top, second_right, second_bottom = second_box

    intersection_width = max(
        0.0,
        min(first_right, second_right) - max(first_left, second_left),
    )
    intersection_height = max(
        0.0,
        min(first_bottom, second_bottom) - max(first_top, second_top),
    )
    intersection_area = intersection_width * intersection_height
    if intersection_area <= 0.0:
        return 0.0

    first_area = max(0.0, first_right - first_left) * max(
        0.0,
        first_bottom - first_top,
    )
    second_area = max(0.0, second_right - second_left) * max(
        0.0,
        second_bottom - second_top,
    )
    union_area = first_area + second_area - intersection_area
    return intersection_area / union_area if union_area > 0.0 else 0.0

