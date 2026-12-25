"""src/tool.py 的离线测试：用假摄像头/假串口/假流水线验证工具逻辑。

运行：
    .venv\\Scripts\\python.exe src\\test_tool.py
"""

from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# 跳过真实舵机等待，让抓取流程瞬间完成。
time.sleep = lambda _seconds: None

import numpy as np

import tool
from arm_kinematics import (
    BASE_TRANSFORM,
    inverse_kinematics,
    workspace_to_base,
)
from config import Config
from vision_pipeline import VisionFrameResult, VisionTarget


class FakeCamera:
    def __init__(self, *args, **kwargs):
        pass

    def isOpened(self):
        return True

    def read(self):
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self):
        pass


class FakeLink:
    last = None

    def __init__(self, *args, **kwargs):
        self.sent_batches = []
        FakeLink.last = self

    def send_commands(self, commands):
        self.sent_batches.append(list(commands))
        return list(commands)

    def close(self):
        pass


class FakeBoard:
    corners_pixel = np.array(
        [[92, 22], [566, 21], [630, 394], [36, 390]], dtype=np.float32
    )
    corners_mm = np.array(
        [[340, 260], [0, 260], [0, 0], [340, 0]], dtype=np.float32
    )
    width_mm = 340.0
    height_mm = 260.0


class FakeSegmenter:
    def __init__(self, *args, **kwargs):
        self.image_size = 640

    def load(self):
        pass


class FakePipeline:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.process_count = 0

    def process_frame(self, frame, frame_id, timestamp_ns):
        self.process_count += 1
        color_target = VisionTarget(
            source="color",
            label="red",
            confidence=None,
            pixel_center=(300.0, 300.0),
            pixel_box=(280, 280, 320, 320),
            workspace_mm=(100.7, 202.1),
            area=1600,
            frame_id=frame_id,
            timestamp_ns=timestamp_ns,
            angle_deg=12.5,
        )
        return VisionFrameResult(
            frame_id=frame_id,
            timestamp_ns=timestamp_ns,
            yolo_targets=[],
            color_targets=[color_target],
            merged_targets=[color_target],
            selected_target=color_target,
            workspace_position_mm=(100.7, 202.1, 30.0),
        )

    def close(self):
        pass


def main() -> int:
    tool.cv2.VideoCapture = FakeCamera
    tool.ArmSerialLink = FakeLink
    tool.confirm_board = lambda camera: FakeBoard()
    tool.matrix_from_board_corners = lambda corners: np.eye(3)
    tool.YoloSegmenter = FakeSegmenter
    tool.VisionPipeline = FakePipeline

    config = Config()
    config.robot.warmup_frames = 2

    definitions = tool.get_tool_definitions()
    names = [item["function"]["name"] for item in definitions]
    assert names == ["detect_targets", "grab_and_place"], names
    grab_schema = definitions[1]["function"]["parameters"]
    assert list(grab_schema["properties"]) == ["target_id"], grab_schema
    assert grab_schema["required"] == ["target_id"], grab_schema
    print("TEST tool_definitions: PASS", names)

    # 基座前方 y<0 区域的目标，底座角应走负方向（atan2 象限），不能反转到对侧。
    bx, by, bz = workspace_to_base(
        BASE_TRANSFORM, 275.3, 110.4, 20.0
    )
    assert bx < 0 and by < 0, (bx, by, bz)
    ik_blue = inverse_kinematics(bx, by, bz, -45.0)
    assert ik_blue.ok, ik_blue
    assert ik_blue.servo_pwms is not None
    assert ik_blue.servo_pwms[0] < 1500, ik_blue.servo_pwms
    print("TEST base_angle_quadrant: PASS", ik_blue.servo_pwms)

    with tool.RobotTools(config) as tools:
        assert tools.arm_available is True
        assert tools.board_size_mm == (340.0, 255.0)

        detected = tools.detect_targets()
        assert detected["status"] == "ok", detected
        assert detected["selected_target"]["label"] == "red"
        assert detected["selected_target"]["workspace_mm"] == [100.7, 202.1]
        first_id = detected["targets"][0]["target_id"]
        assert re.fullmatch(r"t_[0-9a-f]{6}", first_id), first_id
        assert detected["workspace_position_mm"] == [100.7, 202.1, 30.0]
        assert detected["targets"][0]["angle_deg"] == 12.5
        print("TEST detect_targets: PASS")

        grabbed = tools.grab_and_place(target_id=first_id)
        assert grabbed["sent"] is True, grabbed
        assert grabbed["status"] == "ok"
        assert grabbed["target_id"] == first_id
        sent_batches = FakeLink.last.sent_batches
        sent_count = sum(len(batch) for batch in sent_batches)
        assert len(sent_batches) == 9, len(sent_batches)
        assert sent_count == 22, sent_count
        assert all(
            command.endswith("!")
            for batch in sent_batches
            for command in batch
        )
        # 第 3 批：备用舵机 4 暂不转向（GRIPPER_ALIGN_SIGN=0），保持中位 1500。
        assert sent_batches[2] == ["#004P1500T0800!"], sent_batches[2]
        # 第 7 批复位默认姿态时把备用舵机 4 放回 1500。
        assert len(sent_batches[6]) == 5, sent_batches[6]
        assert "#004P1500T1500!" in sent_batches[6], sent_batches[6]
        print("TEST grab_and_place: PASS (9 批 / 22 段原生命令)")

        unknown = tools.grab_and_place(target_id="t_000000")
        assert unknown["status"] == "error", unknown
        print("TEST unknown_target_id: PASS")

        no_args = tools.grab_and_place()
        assert no_args["status"] == "error", no_args
        print("TEST no_args: PASS")

        stale = tools.grab_and_place(target_id="  ")
        assert stale["status"] == "error", stale
        print("TEST bad_target_id: PASS")

        batches_before_abort = len(FakeLink.last.sent_batches)
        abort_checks = {"count": 0}

        def abort_after_first_check() -> bool:
            abort_checks["count"] += 1
            # 第一次检查放行（发出第 1 批命令），之后检查到退出信号即中止。
            return abort_checks["count"] > 1

        aborted = tools.grab_and_place(
            target_id=first_id,
            abort_check=abort_after_first_check,
        )
        assert aborted["status"] == "cancelled", aborted
        assert aborted["sent"] is False
        batches_after_abort = len(FakeLink.last.sent_batches)
        assert batches_after_abort == batches_before_abort + 1, (
            batches_before_abort,
            batches_after_abort,
        )
        print("TEST abort_during_grab: PASS (中止后不再下发剩余命令)")

    shown: list[str] = []
    destroyed: list[bool] = []
    tool.cv2.imshow = lambda name, frame: shown.append(name)
    tool.cv2.waitKey = lambda delay: -1
    tool.cv2.destroyAllWindows = lambda: destroyed.append(True)
    with tool.RobotTools(config, preview=True) as preview_tools:
        thread = preview_tools._preview_thread
        assert thread is not None and thread.is_alive()
        threading.Event().wait(0.15)
        assert preview_tools._pipeline.process_count > 0, (
            "预览线程应持续调用检测流水线"
        )
        assert preview_tools._preview_locations, "预览应输出检测结果"
        preview_tools.detect_targets()
        assert shown and shown[0] == "Workspace Camera", shown
    assert not thread.is_alive(), "预览线程应在 close() 后退出"
    assert destroyed, "预览模式下 close() 应关闭窗口"
    print("TEST preview_thread: PASS")

    print("ALL TOOL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
