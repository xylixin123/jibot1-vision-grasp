"""项目主入口的第 1 步：打开一次摄像头并循环读取画面。"""

from pathlib import Path
import time

import cv2
from board_detection import confirm_board
from drawing import draw_targets
from shared_memory_output import SharedMemoryPublisher
from vision_pipeline import VisionFrameResult, VisionPipeline
from workspace_calibration import (
    BLOCK_HEIGHT_MM,
    PIXEL_TO_WORKSPACE_MATRIX,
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

def main() -> int:
    """启动摄像头、黑板确认、视觉流水线和共享内存发布。

    返回:
        正常退出返回 0；摄像头、黑板、模型或通信失败返回非零值。

    执行顺序:
        1. 打开并读取摄像头。
        2. 启动阶段确认黑板四角。
        3. 加载 YOLO，创建视觉流水线。
        4. 每帧并行检测并发布最新目标。
        5. 退出时关闭线程、共享内存和摄像头。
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
    publisher = None
    try:
        # 黑板固定在抓取期间不移动，因此只在启动阶段检测一次。
        print("STATUS=BOARD_DETECTION")
        board = confirm_board(camera)
        if board is None:
            print("STATUS=ERROR")
            print("ERROR=无法稳定确认黑色工作板范围")
            return 1
        print(
            "BOARD_SIZE_MM="
            f"{board.width_mm:.1f}x{board.height_mm:.1f}"
        )

        # 模型在进入图片循环前只加载一次。
        segmenter = YoloSegmenter(MODEL_PATH)
        segmenter.load()
        print("STATUS=MODEL_LOADED")

        # 两个检测线程在进入循环前创建，并在整个运行期间复用。
        pipeline = VisionPipeline(
            segmenter=segmenter,
            confidence_threshold=TARGET_CONFIDENCE_THRESHOLD,
            transform_matrix=PIXEL_TO_WORKSPACE_MATRIX,
            board_corners_mm=board.corners_mm,
            block_height_mm=BLOCK_HEIGHT_MM,
        )
        publisher = SharedMemoryPublisher()
        print(f"SHARED_MEMORY={publisher.memory_name}")
        print("STATUS=RUNNING")

        frame_id = 0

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
            publisher.publish(result)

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
            if key in (ord("q"), 27):
                print("STATUS=STOPPED")
                break
    except YoloAdapterError as exc:
        # 模型加载失败时给出明确原因，并正常释放摄像头。
        print("STATUS=YOLO_ERROR")
        print(f"ERROR={exc}")
        return 1
    except (RuntimeError, ValueError) as exc:
        # 视觉线程、坐标换算或共享内存发生错误时停止运行。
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
        if publisher is not None:
            publisher.close()
        camera.release()
        cv2.destroyAllWindows()

    return 0


# ---------------------------------------------------------------------------
# 以下为内部辅助函数。
# ---------------------------------------------------------------------------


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
        }
        for target in result.merged_targets
    ]


if __name__ == "__main__":
    raise SystemExit(main())
