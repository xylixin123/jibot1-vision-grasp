"""手动模式入口：沿用原 main.py 的 while 循环与按键，改为调用 tool.py 的工具。"""

from __future__ import annotations

import math

import cv2

try:
    import msvcrt
except ImportError:
    msvcrt = None

from config import Config
from drawing import draw_targets
from tool import RobotTools
from yolo_errors import YoloAdapterError

COLOR_PRIORITY_ORDER = {"red": 0, "blue": 1, "green": 2, "yellow": 3}
SAME_TARGET_TOLERANCE_MM = 30.0


def main() -> int:
    """手动模式：自动按红蓝绿黄抓取，g 抓当前选中目标，q/Esc 退出。"""

    config = Config.from_env()

    tools = None
    try:
        tools = RobotTools(config)
        print(f"CAMERA={config.robot.camera_index}")
        board_size = tools.board_size_mm
        if board_size is not None:
            print(f"BOARD_SIZE_MM={board_size[0]:.1f}x{board_size[1]:.1f}")
        if tools.arm_available:
            print(
                f"ARM_SERIAL={config.robot.arm_serial_port}"
                f"@{config.robot.arm_serial_baudrate}"
            )
        else:
            print("ARM_SERIAL=UNAVAILABLE")
        print("STATUS=RUNNING")

        tried_targets: list[tuple[str, float, float]] = []
        while True:
            detected = tools.detect_targets()
            if detected.get("status") != "ok":
                print("STATUS=ERROR")
                print(f"ERROR={detected.get('message', '视觉检测失败')}")
                return 1

            frame = tools.last_frame
            targets = detected["targets"]
            color_targets = [
                target for target in targets
                if target.get("source") == "color"
            ]
            selected = detected["selected_target"]
            workspace_position = detected["workspace_position_mm"]

            # 自动抓取：按红、蓝、绿、黄顺序依次抓取画面中的方块，
            # 每抓完一个继续抓下一个；同一位置只抓一次。
            if not color_targets:
                tried_targets.clear()
            elif tools.arm_available:
                candidate = _next_untried_target(
                    color_targets, tried_targets
                )
                if candidate is not None:
                    candidate_label = str(candidate["label"])
                    candidate_x, candidate_y = candidate["workspace_mm"]
                    tried_targets.append(
                        (candidate_label, candidate_x, candidate_y)
                    )
                    print(
                        f"STATUS=AUTO_GRAB_START COLOR={candidate_label}"
                    )
                    grab_result = tools.grab_and_place(
                        target_id=str(candidate["target_id"]),
                        abort_check=_abort_requested,
                    )
                    if grab_result.get("status") == "cancelled":
                        print("STATUS=STOPPED")
                        break
                    _print_grab_result(grab_result, candidate_label)
                    tools.discard_frames(8)

            display_frame = draw_targets(
                frame,
                _to_draw_locations(targets),
            )
            if selected is None:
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
                workspace_x, workspace_y, workspace_z = workspace_position
                cv2.putText(
                    display_frame,
                    (
                        f"SELECTED={selected['label']} "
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

            cv2.imshow("Workspace Camera", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("g"):
                if not tools.arm_available:
                    print("ARM_UNAVAILABLE=串口未连接")
                elif selected is None or workspace_position is None:
                    print("ARM_NO_TARGET=当前画面没有可抓取目标")
                else:
                    selected_label = str(selected["label"])
                    selected_x, selected_y = selected["workspace_mm"]
                    tried_targets.append(
                        (selected_label, selected_x, selected_y)
                    )
                    print(f"STATUS=GRAB_START COLOR={selected_label}")
                    grab_result = tools.grab_and_place(
                        target_id=str(selected["target_id"]),
                        abort_check=_abort_requested,
                    )
                    if grab_result.get("status") == "cancelled":
                        print("STATUS=STOPPED")
                        break
                    _print_grab_result(grab_result, selected_label)
                    tools.discard_frames(8)
            if key in (ord("q"), 27):
                print("STATUS=STOPPED")
                break
    except YoloAdapterError as exc:
        print("STATUS=YOLO_ERROR")
        print(f"ERROR={exc}")
        return 1
    except (RuntimeError, ValueError) as exc:
        print("STATUS=ERROR")
        print(f"ERROR={exc}")
        return 1
    except KeyboardInterrupt:
        print("STATUS=STOPPED")
    finally:
        if tools is not None:
            tools.close()
        cv2.destroyAllWindows()
    return 0


def _abort_requested() -> bool:
    """抓取等待期间轮询退出键：画面窗口或终端的 Esc/q。"""

    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        return True
    if msvcrt is not None:
        try:
            if msvcrt.kbhit():
                char = msvcrt.getwch()
                if char in ("\x1b", "q", "Q"):
                    return True
        except OSError:
            pass
    return False


def _print_grab_result(grab_result: dict[str, object], label: str) -> None:
    if grab_result.get("sent"):
        print(f"ARM_GRAB=OK COLOR={label}")
    else:
        print(
            f"ARM_IK_ERROR={grab_result.get('error_code')} "
            f"({grab_result.get('message')})"
        )


def _next_untried_target(
    color_targets: list[dict[str, object]],
    tried_targets: list[tuple[str, float, float]],
) -> dict[str, object] | None:
    """按红、蓝、绿、黄顺序返回下一个还没抓过的颜色目标。"""

    ordered = sorted(
        color_targets,
        key=lambda target: COLOR_PRIORITY_ORDER.get(
            str(target.get("label")), 99
        ),
    )
    for target in ordered:
        target_label = str(target.get("label"))
        workspace_mm = target.get("workspace_mm")
        if not workspace_mm:
            continue
        target_x = float(workspace_mm[0])
        target_y = float(workspace_mm[1])
        already_tried = any(
            target_label == label
            and math.hypot(target_x - tried_x, target_y - tried_y)
            < SAME_TARGET_TOLERANCE_MM
            for label, tried_x, tried_y in tried_targets
        )
        if not already_tried:
            return target
    return None


def _to_draw_locations(
    targets: list[dict[str, object]],
) -> list[dict[str, object]]:
    """把 detect_targets 返回的目标列表转成现有绘图函数需要的数据。"""

    return [
        {
            "class_id": target.get("label"),
            "confidence": (
                target.get("confidence")
                if target.get("confidence") is not None
                else 1.0
            ),
            "pixel_box": target.get("pixel_box"),
            "pixel_center": target.get("pixel_center"),
            "workspace_mm": target.get("workspace_mm"),
            "angle_deg": target.get("angle_deg"),
            "pixel_corners": target.get("pixel_corners"),
        }
        for target in targets
    ]


if __name__ == "__main__":
    raise SystemExit(main())
