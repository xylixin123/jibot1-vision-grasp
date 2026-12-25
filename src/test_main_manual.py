"""src/main_manual.py 的离线测试：辅助函数与主循环（假工具）。

运行：
    .venv\\Scripts\\python.exe src\\test_main_manual.py
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import main_manual


class FakeTools:
    def __init__(self, config) -> None:
        self.config = config
        self.last_frame = None
        self.arm_available = True
        self.board_size_mm = (340.0, 260.0)
        self.grab_calls: list[tuple[object, ...]] = []
        self.discard_calls: list[int] = []
        self.closed = False
        self.detect_count = 0
        self.abort_on_grab = False
        self.last_abort_check = None
        self.abort_requested = None

    def detect_targets(self, image_path: str | None = None) -> dict[str, object]:
        self.detect_count += 1
        self.last_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        target = {
            "target_id": "T0001",
            "source": "color",
            "label": "red",
            "confidence": None,
            "pixel_box": [1, 1, 5, 5],
            "pixel_center": [3.0, 3.0],
            "workspace_mm": [100.7, 202.1],
            "area": 16,
        }
        return {
            "status": "ok",
            "frame_id": self.detect_count,
            "targets": [target],
            "selected_target": target,
            "workspace_position_mm": [100.7, 202.1, 30.0],
            "board_size_mm": {"width": 340.0, "height": 260.0},
        }

    def grab_and_place(
        self,
        target_id: str | None = None,
        abort_check: object = None,
    ) -> dict[str, object]:
        self.grab_calls.append((target_id,))
        self.last_abort_check = abort_check
        if self.abort_on_grab and abort_check is not None:
            self.abort_requested = bool(abort_check())
            if self.abort_requested:
                return {
                    "status": "cancelled",
                    "sent": False,
                    "message": "抓取已被用户中止",
                }
        return {
            "status": "ok",
            "sent": True,
            "error_code": 0,
            "message": "成功",
        }

    def discard_frames(self, count: int = 8) -> None:
        self.discard_calls.append(count)

    def close(self) -> None:
        self.closed = True


def main() -> int:
    targets = [
        {"label": "blue", "workspace_mm": [200.0, 100.0]},
        {"label": "red", "workspace_mm": [50.0, 50.0]},
    ]
    picked = main_manual._next_untried_target(targets, [])
    assert picked is not None and picked["label"] == "red", picked
    picked = main_manual._next_untried_target(
        targets, [("red", 50.0, 50.0)]
    )
    assert picked is not None and picked["label"] == "blue", picked
    assert main_manual._next_untried_target(
        targets, [("red", 50.0, 50.0), ("blue", 200.0, 100.0)]
    ) is None
    print("TEST next_untried_target: PASS")

    locations = main_manual._to_draw_locations(
        [
            {
                "label": "red",
                "confidence": None,
                "pixel_box": [1, 2, 3, 4],
                "pixel_center": [2.0, 3.0],
                "workspace_mm": [1.0, 2.0],
            }
        ]
    )
    assert locations[0]["class_id"] == "red"
    assert locations[0]["confidence"] == 1.0
    print("TEST to_draw_locations: PASS")

    created_tools: list[FakeTools] = []

    def make_fake_tools(config):
        fake = FakeTools(config)
        created_tools.append(fake)
        return fake

    buffer = io.StringIO()
    with mock.patch.object(main_manual, "RobotTools", make_fake_tools), \
         mock.patch.object(
             main_manual, "draw_targets",
             lambda frame, locations: frame,
         ), \
         mock.patch.object(main_manual.cv2, "imshow", lambda *a, **k: None), \
         mock.patch.object(
             main_manual.cv2, "waitKey", lambda *a, **k: ord("q")
         ), \
         mock.patch.object(
             main_manual.cv2, "destroyAllWindows", lambda *a, **k: None
         ), \
         mock.patch.object(main_manual.cv2, "putText", lambda *a, **k: None):
        with redirect_stdout(buffer):
            rc = main_manual.main()

    assert rc == 0, rc
    fake = created_tools[0]
    assert fake.grab_calls and fake.grab_calls[0][0] == "T0001"
    assert fake.discard_calls == [8]
    assert fake.closed is True
    output = buffer.getvalue()
    assert "STATUS=RUNNING" in output, output
    assert "ARM_GRAB=OK COLOR=red" in output, output
    assert "STATUS=STOPPED" in output, output
    print("TEST main_loop: PASS")

    abort_tools: list[FakeTools] = []

    def make_abort_tools(config):
        fake = FakeTools(config)
        fake.abort_on_grab = True
        abort_tools.append(fake)
        return fake

    abort_buffer = io.StringIO()
    with mock.patch.object(main_manual, "RobotTools", make_abort_tools), \
         mock.patch.object(
             main_manual, "draw_targets",
             lambda frame, locations: frame,
         ), \
         mock.patch.object(main_manual.cv2, "imshow", lambda *a, **k: None), \
         mock.patch.object(
             main_manual.cv2, "waitKey", lambda *a, **k: ord("q")
         ), \
         mock.patch.object(
             main_manual.cv2, "destroyAllWindows", lambda *a, **k: None
         ), \
         mock.patch.object(main_manual.cv2, "putText", lambda *a, **k: None):
        with redirect_stdout(abort_buffer):
            abort_rc = main_manual.main()

    assert abort_rc == 0, abort_rc
    abort_fake = abort_tools[0]
    assert abort_fake.grab_calls and abort_fake.grab_calls[0][0] == "T0001"
    assert abort_fake.last_abort_check is main_manual._abort_requested
    assert abort_fake.abort_requested is True
    assert abort_fake.discard_calls == []
    assert abort_fake.closed is True
    abort_output = abort_buffer.getvalue()
    assert "STATUS=AUTO_GRAB_START COLOR=red" in abort_output, abort_output
    assert "STATUS=STOPPED" in abort_output, abort_output
    assert "ARM_GRAB=OK" not in abort_output, abort_output
    print("TEST abort_exit: PASS")

    print("ALL MAIN_MANUAL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
