"""把视觉检测、坐标换算和机械臂抓取封装成 Agent 可调用的工具。"""

from __future__ import annotations

import random
import secrets
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from arm_commander import ArmAbortedError, ArmCommander
from arm_serial import ArmSerialError, ArmSerialLink
from board_detection import BoardDetection, static_board
from config import Config
from drawing import draw_targets
from target_coordinates import filter_locations_inside_board
from vision_pipeline import VisionFrameResult, VisionPipeline, VisionTarget
from workspace_calibration import matrix_from_board_corners
from yolo_adapter import YoloSegmenter

__all__ = ["RobotTools", "get_tool_definitions"]


def _error(message: str, *, sent: bool | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "error", "message": message}
    if sent is not None:
        result["sent"] = sent
    return result


class RobotTools:
    """视觉检测与机械臂抓取工具集，一次性初始化并复用设备资源。"""

    def __init__(
        self,
        config: Config | None = None,
        preview: bool = False,
    ) -> None:
        self._config = config or Config.from_env()
        self._preview = preview
        self._preview_stop = threading.Event()
        self._preview_thread: threading.Thread | None = None
        self._preview_lock = threading.Lock()
        self._preview_locations: list[dict[str, Any]] = []
        self._preview_frame_id = 0
        self._target_lookup: dict[str, dict[str, Any]] = {}
        self._camera_lock = threading.Lock()
        self._pipeline_lock = threading.Lock()
        self._lock = threading.RLock()
        self._closed = False
        self._frame_id = 0
        self._last_frame: np.ndarray | None = None
        self._camera: cv2.VideoCapture | None = None
        self._arm_link: ArmSerialLink | None = None
        self._commander: ArmCommander | None = None
        self._pipeline: VisionPipeline | None = None
        self._board: BoardDetection | None = None
        self._arm_error: str | None = None
        try:
            self._initialize()
        except Exception:
            self.close()
            raise
        if self._preview and self._camera is not None:
            self._preview_thread = threading.Thread(
                target=self._preview_loop,
                name="camera-preview",
                daemon=True,
            )
            self._preview_thread.start()

    def _initialize(self) -> None:
        robot = self._config.robot
        camera = cv2.VideoCapture(robot.camera_index, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            raise RuntimeError(f"无法打开 {robot.camera_index} 号摄像头")
        self._camera = camera
        # 先开串口：控制器复位到垂直默认姿态，避免遮挡黑板。
        try:
            self._arm_link = ArmSerialLink(
                robot.arm_serial_port, robot.arm_serial_baudrate
            )
            self._commander = ArmCommander(self._arm_link)
            time.sleep(1.0)
        except ArmSerialError as exc:
            self._arm_error = str(exc)
        for _ in range(robot.warmup_frames):
            camera.read()
            time.sleep(0.03)
        # 无黑板模式固定使用静态标定，避免把画面里的黑色机械臂误识别成黑板。
        board = static_board()
        self._board = board
        segmenter = YoloSegmenter(robot.model_path)
        segmenter.load()
        self._pipeline = VisionPipeline(
            segmenter=segmenter,
            confidence_threshold=robot.confidence_threshold,
            transform_matrix=matrix_from_board_corners(board.corners_pixel),
            board_corners_mm=board.corners_mm,
            block_height_mm=robot.block_height_mm,
        )

    @property
    def last_frame(self) -> np.ndarray | None:
        return self._last_frame

    @property
    def arm_available(self) -> bool:
        return self._commander is not None

    @property
    def board_size_mm(self) -> tuple[float, float] | None:
        if self._board is None:
            return None
        return (float(self._board.width_mm), float(self._board.height_mm))

    def detect_targets(self, image_path: str | None = None) -> dict[str, Any]:
        """检测当前帧或指定图片，返回带工作板毫米坐标的目标列表。"""
        with self._lock:
            self._require_open()
            if image_path is not None:
                frame = cv2.imread(str(image_path))
                if frame is None:
                    return _error(f"无法读取图片：{image_path}")
            else:
                if self._camera is None:
                    return _error("摄像头未打开")
                with self._camera_lock:
                    ok, frame = self._camera.read()
                if not ok or frame is None:
                    return _error("摄像头读取失败")
            if self._pipeline is None:
                return _error("视觉流水线未初始化")

            self._frame_id += 1
            timestamp_ns = time.time_ns()
            with self._pipeline_lock:
                result = self._pipeline.process_frame(
                    frame, self._frame_id, timestamp_ns
                )
            self._last_frame = frame
            if image_path is None:
                self._show_preview(frame, result)
            selected = result.selected_target
            board = self.board_size_mm
            target_dicts: list[dict[str, Any]] = []
            selected_dict: dict[str, Any] | None = None
            lookup: dict[str, dict[str, Any]] = {}
            ordered_targets = list(result.merged_targets)
            random.shuffle(ordered_targets)
            for target in ordered_targets:
                target_id = self._new_target_id(lookup)
                target_dict = self._target_to_dict(target, target_id)
                target_dicts.append(target_dict)
                lookup[target_id] = {
                    "label": target.label,
                    "source": target.source,
                    "workspace_mm": tuple(
                        float(v) for v in target.workspace_mm
                    ),
                    "angle_deg": float(target.angle_deg),
                }
                if target is selected:
                    selected_dict = target_dict
            self._target_lookup = lookup
            return {
                "status": "ok",
                "frame_id": self._frame_id,
                "timestamp_ns": timestamp_ns,
                "targets": target_dicts,
                "selected_target": selected_dict,
                "workspace_position_mm": (
                    [float(v) for v in result.workspace_position_mm]
                    if result.workspace_position_mm is not None
                    else None
                ),
                "board_size_mm": (
                    {"width": board[0], "height": board[1]} if board else None
                ),
            }

    def discard_frames(self, count: int = 8) -> None:
        """丢弃摄像头缓冲区中的旧帧，避免抓取后旧画面重复触发目标。"""
        with self._lock:
            self._require_open()
            if self._camera is not None:
                with self._camera_lock:
                    for _ in range(count):
                        self._camera.read()

    def grab_and_place(
        self,
        target_id: str | None = None,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """按 detect_targets 返回的 target_id 执行一次完整抓取并放回。"""
        with self._lock:
            self._require_open()
            if self._commander is None:
                return _error(
                    f"机械臂串口不可用：{self._arm_error or '未连接'}", sent=False
                )
            if target_id is None or not str(target_id).strip():
                return _error("必须指定 detect_targets 返回的 target_id", sent=False)
            key = str(target_id).strip()
            entry = self._target_lookup.get(key)
            if entry is None:
                return _error(
                    f"未知或已过期的 target_id：{key}，请重新调用 detect_targets",
                    sent=False,
                )
            label = str(entry["label"])
            target_x, target_y = entry["workspace_mm"]
            target_x = float(target_x)
            target_y = float(target_y)
            target_z = float(self._config.robot.block_height_mm)

            if not self._point_inside_board(target_x, target_y):
                return _error("目标不在工作板范围内", sent=False)

            timestamp_ns = time.time_ns()
            target = VisionTarget(
                source="manual",
                label=label,
                confidence=None,
                pixel_center=(0.0, 0.0),
                pixel_box=(0, 0, 0, 0),
                workspace_mm=(target_x, target_y),
                area=0,
                frame_id=self._frame_id,
                timestamp_ns=timestamp_ns,
                angle_deg=float(entry.get("angle_deg", 0.0)),
            )
            move_input = VisionFrameResult(
                frame_id=self._frame_id,
                timestamp_ns=timestamp_ns,
                yolo_targets=[],
                color_targets=[],
                merged_targets=[target],
                selected_target=target,
                workspace_position_mm=(target_x, target_y, target_z),
            )
            try:
                arm_result = self._commander.grab_and_place(
                    move_input, abort_check=abort_check
                )
            except ArmAbortedError:
                return {
                    "status": "cancelled",
                    "sent": False,
                    "message": "抓取已被用户中止",
                }
            except ArmSerialError as exc:
                return _error(f"串口异常：{exc}", sent=False)

            response: dict[str, Any] = {
                "status": "ok" if arm_result.sent else "error",
                "sent": bool(arm_result.sent),
                "error_code": int(arm_result.error_code),
                "message": arm_result.message,
                "target_id": key,
                "color": label,
                "workspace_position_mm": [target_x, target_y, target_z],
            }
            for key, values in (
                ("base_position_cm", arm_result.base_position_cm),
                ("servo_angles", arm_result.servo_angles),
                ("servo_pwms", arm_result.servo_pwms),
            ):
                if values is not None:
                    cast = int if key == "servo_pwms" else float
                    response[key] = [cast(v) for v in values]
            return response

    @staticmethod
    def _new_target_id(existing: dict[str, dict[str, Any]]) -> str:
        """生成随机、无顺序含义且不与本次检测已有编号重复的 target_id。"""
        while True:
            target_id = f"t_{secrets.token_hex(3)}"
            if target_id not in existing:
                return target_id

    @staticmethod
    def _target_to_dict(
        target: VisionTarget, target_id: str
    ) -> dict[str, Any]:
        return {
            "target_id": target_id,
            "source": target.source,
            "label": target.label,
            "confidence": target.confidence,
            "pixel_center": [float(v) for v in target.pixel_center],
            "pixel_box": [int(v) for v in target.pixel_box],
            "workspace_mm": [float(v) for v in target.workspace_mm],
            "x_mm": float(target.workspace_mm[0]),
            "y_mm": float(target.workspace_mm[1]),
            "angle_deg": float(target.angle_deg),
            "pixel_corners": [
                [float(u), float(v)] for u, v in target.pixel_corners
            ],
            "area": int(target.area),
        }

    def _point_inside_board(self, x_mm: float, y_mm: float) -> bool:
        if self._board is None:
            return False
        inside = filter_locations_inside_board(
            [{"workspace_mm": (float(x_mm), float(y_mm))}],
            self._board.corners_mm,
        )
        return bool(inside)

    def _show_preview(
        self, frame: np.ndarray, result: VisionFrameResult
    ) -> None:
        """预览模式下更新目标框并刷新窗口（不阻塞）。"""
        if not self._preview:
            return
        locations = self._result_to_locations(result)
        with self._preview_lock:
            self._preview_locations = locations
            self._imshow(frame, locations)

    @staticmethod
    def _result_to_locations(
        result: VisionFrameResult,
    ) -> list[dict[str, Any]]:
        """把视觉检测结果转成绘图函数需要的数据。"""
        return [
            {
                "class_id": target.label,
                "confidence": (
                    target.confidence
                    if target.confidence is not None
                    else 1.0
                ),
                "pixel_box": target.pixel_box,
                "pixel_center": target.pixel_center,
                "workspace_mm": target.workspace_mm,
                "angle_deg": target.angle_deg,
                "pixel_corners": target.pixel_corners,
            }
            for target in result.merged_targets
        ]

    def _imshow(
        self, frame: np.ndarray, locations: list[dict[str, Any]]
    ) -> None:
        try:
            display_frame = draw_targets(frame, locations)
            cv2.imshow("Workspace Camera", display_frame)
            cv2.waitKey(1)
        except cv2.error:
            pass

    def _preview_loop(self) -> None:
        """后台预览线程：持续读摄像头、调用检测流水线并刷新窗口。"""
        while not self._preview_stop.is_set():
            frame = None
            ok = False
            camera = self._camera
            if camera is not None:
                try:
                    with self._camera_lock:
                        ok, frame = camera.read()
                except Exception:
                    ok, frame = False, None
                if not ok or frame is None:
                    frame = None
            if frame is not None:
                pipeline = self._pipeline
                result = None
                if pipeline is not None:
                    self._preview_frame_id += 1
                    try:
                        with self._pipeline_lock:
                            result = pipeline.process_frame(
                                frame,
                                self._preview_frame_id,
                                time.time_ns(),
                            )
                    except Exception:
                        result = None
                with self._preview_lock:
                    if result is not None:
                        self._preview_locations = self._result_to_locations(
                            result
                        )
                    locations = list(self._preview_locations)
                    self._imshow(frame, locations)
            self._preview_stop.wait(0.03)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("RobotTools 已关闭")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._preview_stop.set()
        thread = self._preview_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._preview_thread = None
        for resource, action in (
            (self._pipeline, "close"),
            (self._arm_link, "close"),
            (self._camera, "release"),
        ):
            if resource is not None:
                try:
                    getattr(resource, action)()
                except Exception:
                    pass
        if self._preview:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        self._pipeline = self._arm_link = self._camera = self._commander = None

    def __enter__(self) -> "RobotTools":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def get_tool_definitions() -> list[dict[str, Any]]:
    """返回 OpenAI function 格式的 Agent 工具说明书（参数描述含示例）。"""

    return [
        {
            "type": "function",
            "function": {
                "name": "detect_targets",
                "description": (
                    "检测当前画面或指定图片中的目标（颜色方块与 YOLO 分割检测），"
                    "每个目标返回唯一 target_id；抓取时把该 target_id 传给 "
                    "grab_and_place。需要确认画面上有哪些目标或目标是否存在时调用。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_path": {
                            "type": "string",
                            "description": (
                                "可选：读取指定图片路径而不是摄像头当前帧，"
                                "例如 outputs/frame.png"
                            ),
                        }
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grab_and_place",
                "description": (
                    "让机械臂抓取并放回指定目标。只接受 detect_targets 返回的 "
                    "target_id，坐标由工具侧查表。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_id": {
                            "type": "string",
                            "description": (
                                "detect_targets 返回的目标编号，例如 t_a3f9c1；"
                                "必须逐字使用，不得自行编造"
                            ),
                        }
                    },
                    "required": ["target_id"],
                },
            },
        },
    ]
