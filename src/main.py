"""项目主入口的第 1 步：打开一次摄像头并循环读取画面。"""

from pathlib import Path

import cv2
from drawing import draw_targets
from target_coordinates import (
    filter_locations_inside_board,
    filtered_targets_to_workspace_mm,
)
from workspace_calibration import PIXEL_TO_WORKSPACE_MATRIX
from yolo_adapter import YoloSegmenter
from yolo_errors import YoloAdapterError
from yolo_postprocess import (
    filter_candidates_above_threshold,
    parse_yolo_segmentation_output,
)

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

# 临时的黑色板范围，覆盖整个图片；后续替换为真实毫米角点。
BOARD_CORNERS_MM = [
    [-1_000_000.0, -1_000_000.0],
    [1_000_000.0, -1_000_000.0],
    [1_000_000.0, 1_000_000.0],
    [-1_000_000.0, 1_000_000.0],
]


def main() -> int:
    """打开一次摄像头，循环读取并显示画面。"""

    # Windows 下使用 DSHOW，和项目现有摄像头代码保持一致。
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        print("STATUS=ERROR")
        print(f"ERROR=无法打开 {CAMERA_INDEX} 号摄像头")
        return 1

    print(f"CAMERA={CAMERA_INDEX}")
    print("STATUS=READING")

    try:
        # 模型在进入图片循环前只加载一次。
        segmenter = YoloSegmenter(MODEL_PATH)
        segmenter.load()
        print("STATUS=MODEL_LOADED")

        # 所有画面共用同一个摄像头对象，不会每次重新打开摄像头。
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("STATUS=ERROR")
                print("ERROR=摄像头读取失败")
                return 1

            # 取得原图宽高，后续计算框中心时需要用到。
            height, width = frame.shape[:2]

            # 每一帧都调用同一个模型执行检测。
            raw_outputs = segmenter.infer(frame)

            # 每一帧都把检测输出拆成框、类别分数和掩码数据。
            parsed_output = parse_yolo_segmentation_output(
                raw_outputs[0],
                raw_outputs[1],
            )

            # 每一帧筛选全部达到阈值的目标。
            filtered_targets = filter_candidates_above_threshold(
                parsed_output,
                TARGET_CONFIDENCE_THRESHOLD,
            )

            # 把全部筛选结果一次性交给坐标转换接口。
            locations = filtered_targets_to_workspace_mm(
                filtered_targets,
                segmenter.image_size,
                width,
                height,
                PIXEL_TO_WORKSPACE_MATRIX,
            )

            # 临时范围覆盖全部目标，真实板角点确认后再替换。
            final_locations = filter_locations_inside_board(
                locations,
                BOARD_CORNERS_MM,
            )


            # 在画面副本上绘制最终目标，不修改原始检测画面。
            display_frame = draw_targets(frame, final_locations)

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
    except KeyboardInterrupt:
        # 按 Ctrl+C 也能正常结束。
        print("STATUS=STOPPED")
    finally:
        # 无论怎样退出，都释放摄像头并关闭显示窗口。
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
