"""项目主入口的第 1 步：打开一次摄像头并循环读取画面。"""

from dataclasses import replace
from pathlib import Path
import time

import cv2
from arm_commander import ArmCommander
from arm_serial import ArmSerialError, ArmSerialLink
from board_detection import static_board
from drawing import draw_targets
from vision_pipeline import VisionFrameResult, VisionPipeline
from workspace_calibration import (
    BLOCK_HEIGHT_MM,
    matrix_from_board_corners,
)
from yolo_adapter import YoloSegmenter
from yolo_errors import YoloAdapterError

# 第 1 步固定使用 0 号摄像头。
CAMERA_INDEX = 0

# 根据当前文件位置找到模型，避免依赖命令行当前目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "assets"
    / "models"
    / "yolov8n-seg_openvino_model"
    / "yolov8n-seg.xml"
)

# 再次临时降低阈值，仅用于观察这些方块是否进入候选结果。
TARGET_CONFIDENCE_THRESHOLD = 0.05

# 机械臂控制串口：CH340 串口（实测为 COM6），接线变化后按实际端口修改。
ARM_SERIAL_PORT = "COM6"
ARM_SERIAL_BAUDRATE = 115200

# 自动抓取顺序：红、蓝、绿、黄。
COLOR_PRIORITY_ORDER = {"red": 0, "blue": 1, "green": 2, "yellow": 3}

# 已尝试过的目标位置容差（毫米），同一位置不重复自动抓取。
SAME_TARGET_TOLERANCE_MM = 30.0

def main() -> int:
    """启动摄像头、黑板确认、视觉流水线和机械臂串口控制。

    返回:
        正常退出返回 0；摄像头、黑板、模型或通信失败返回非零值。

    执行顺序:
        1. 打开并读取摄像头。
        2. 启动阶段确认黑板四角。
        3. 加载 YOLO，创建视觉流水线。
        4. 每帧并行检测，有目标时直接经串口发给机械臂。
        5. 退出时关闭线程、串口和摄像头。
    """

    # Windows 下使用 DSHOW，和项目现有摄像头代码保持一致。
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        print("STATUS=ERROR")
        print(f"ERROR=无法打开 {CAMERA_INDEX} 号摄像头")
        return 1

    print(f"CAMERA={CAMERA_INDEX}")
    print("STATUS=READING")

    pipeline = None
    arm_link = None
    commander = None
    try:
        # 先打开机械臂串口：控制器会复位到垂直默认姿态，
        # 避免机械臂停在画面里遮挡黑板导致确认失败。
        try:
            arm_link = ArmSerialLink(ARM_SERIAL_PORT, ARM_SERIAL_BAUDRATE)
        except ArmSerialError as exc:
            print(f"ARM_SERIAL=UNAVAILABLE ({exc})")
        else:
            commander = ArmCommander(arm_link)
            print(
                f"ARM_SERIAL={ARM_SERIAL_PORT}@{ARM_SERIAL_BAUDRATE}"
            )
            time.sleep(1.0)
        # 摄像头刚打开时前几帧偏暗或未稳定，先丢弃若干帧再确认黑板。
        for _ in range(15):
            camera.read()
            time.sleep(0.03)
        # 黑板固定在抓取期间不移动，因此只在启动阶段检测一次。
        print("STATUS=BOARD_DETECTION")
        # 无黑板模式固定使用静态标定，避免把黑色机械臂误识别成黑板。
        board = static_board()
        print("BOARD_SOURCE=STATIC")
        print(
            "BOARD_SIZE_MM="
            f"{board.width_mm:.1f}x{board.height_mm:.1f}"
        )

        # 用本次启动确认到的黑板四角现场计算矩阵，之后整次运行复用这一份。
        transform_matrix = matrix_from_board_corners(board.corners_pixel)
        print("STATUS=CALIBRATED")

        # 模型在进入图片循环前只加载一次。
        segmenter = YoloSegmenter(MODEL_PATH)
        segmenter.load()
        print("STATUS=MODEL_LOADED")

        # 两个检测线程在进入循环前创建，并在整个运行期间复用。
        pipeline = VisionPipeline(
            segmenter=segmenter,
            confidence_threshold=TARGET_CONFIDENCE_THRESHOLD,
            transform_matrix=transform_matrix,
            board_corners_mm=board.corners_mm,
            block_height_mm=BLOCK_HEIGHT_MM,
        )

        print("STATUS=RUNNING")

        frame_id = 0
        # 已尝试抓取过的 (颜色, X, Y)；画面没有颜色目标时清空。
        tried_targets: list[tuple[str, float, float]] = []

        # 所有画面共用同一个摄像头对象，不会每次重新打开摄像头。
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("STATUS=ERROR")
                print("ERROR=摄像头读取失败")
                return 1

            frame_id += 1
            timestamp_ns = time.time_ns()
            result = pipeline.process_frame(
                frame,
                frame_id,
                timestamp_ns,
            )

            # 自动抓取：按红、蓝、绿、黄顺序依次抓取画面中的方块，
            # 每抓完一个继续抓下一个，直到四个都抓完；同一位置只抓一次。
            color_targets = result.color_targets
            if not color_targets:
                tried_targets.clear()
            elif commander is not None:
                candidate = _next_untried_target(color_targets, tried_targets)
                if candidate is not None:
                    tried_targets.append(
                        (
                            candidate.label,
                            candidate.workspace_mm[0],
                            candidate.workspace_mm[1],
                        )
                    )
                    grab_input = replace(
                        result,
                        selected_target=candidate,
                        workspace_position_mm=(
                            candidate.workspace_mm[0],
                            candidate.workspace_mm[1],
                            BLOCK_HEIGHT_MM,
                        ),
                    )
                    print(
                        f"STATUS=AUTO_GRAB_START "
                        f"COLOR={candidate.label}"
                    )
                    arm_result = commander.grab_and_place(grab_input)
                    if arm_result.sent:
                        print(f"ARM_GRAB=OK COLOR={candidate.label}")
                    else:
                        print(
                            f"ARM_IK_ERROR={arm_result.error_code} "
                            f"({arm_result.message})"
                        )
                    # 丢弃抓取期间积压的旧帧，避免用旧画面重复触发同一目标。
                    for _ in range(8):
                        camera.read()

            # 绘制合并后的结果，并突出显示最终选中的颜色目标。
            display_frame = draw_targets(
                frame,
                _to_draw_locations(result),
            )
            if result.selected_target is None:
                cv2.putText(
                    display_frame,
                    "NO COLOR TARGET",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                workspace_x, workspace_y, workspace_z = (
                    result.workspace_position_mm
                )
                cv2.putText(
                    display_frame,
                    (
                        f"SELECTED={result.selected_target.label} "
                        f"XYZ=({workspace_x:.1f},{workspace_y:.1f},"
                        f"{workspace_z:.1f})mm"
                    ),
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            # 显示带目标框和真实坐标的实时画面。
            cv2.imshow("Workspace Camera", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("g"):
                # 按 g 执行一次完整抓取：张开钩爪 -> 复位朝向工作区域 ->
                # 移动到目标 -> 合拢 -> 抬起 -> 回默认朝向 -> 放低 -> 张开。
                if commander is None:
                    print("ARM_UNAVAILABLE=串口未连接")
                elif (
                    result.selected_target is None
                    or result.workspace_position_mm is None
                ):
                    print("ARM_NO_TARGET=当前画面没有可抓取目标")
                else:
                    tried_targets.append(
                        (
                            result.selected_target.label,
                            result.selected_target.workspace_mm[0],
                            result.selected_target.workspace_mm[1],
                        )
                    )
                    print(f"STATUS=GRAB_START COLOR={result.selected_target.label}")
                    arm_result = commander.grab_and_place(result)
                    if arm_result.sent:
                        print(f"ARM_GRAB=OK COLOR={result.selected_target.label}")
                    else:
                        print(
                            f"ARM_IK_ERROR={arm_result.error_code} "
                            f"({arm_result.message})"
                        )
            if key in (ord("q"), 27):
                print("STATUS=STOPPED")
                break
    except YoloAdapterError as exc:
        # 模型加载失败时给出明确原因，并正常释放摄像头。
        print("STATUS=YOLO_ERROR")
        print(f"ERROR={exc}")
        return 1
    except (RuntimeError, ValueError) as exc:
        # 视觉线程、坐标换算或机械臂串口发生错误时停止运行。
        print("STATUS=ERROR")
        print(f"ERROR={exc}")
        return 1
    except KeyboardInterrupt:
        # 按 Ctrl+C 也能正常结束。
        print("STATUS=STOPPED")
    finally:
        # 无论怎样退出，都释放摄像头并关闭显示窗口。
        if pipeline is not None:
            pipeline.close()
        if arm_link is not None:
            arm_link.close()
        camera.release()
        cv2.destroyAllWindows()

    return 0


# ---------------------------------------------------------------------------
# 以下为内部辅助函数。
# ---------------------------------------------------------------------------


def _next_untried_target(
    color_targets: list,
    tried_targets: list[tuple[str, float, float]],
):
    """按红、蓝、绿、黄顺序返回下一个还没抓过的颜色目标。"""

    ordered = sorted(
        color_targets,
        key=lambda target: COLOR_PRIORITY_ORDER.get(target.label, 99),
    )
    for target in ordered:
        target_x, target_y = target.workspace_mm
        already_tried = any(
            target.label == label
            and (
                (target_x - tried_x) ** 2
                + (target_y - tried_y) ** 2
            )
            ** 0.5
            < SAME_TARGET_TOLERANCE_MM
            for label, tried_x, tried_y in tried_targets
        )
        if not already_tried:
            return target
    return None


def _to_draw_locations(
    result: VisionFrameResult,
) -> list[dict[str, object]]:
    """把统一目标转换为现有绘图函数需要的数据。"""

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


if __name__ == "__main__":
    raise SystemExit(main())
