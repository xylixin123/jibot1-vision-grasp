"""临时诊断：按当前正式抓取补偿链路把机械臂移动到检测到的方块抓取位置（不夹取）。

到达每个方块抓取位置后停留观察并拍照，随后抬起复位；用于量取当前残余偏移。
运行：
    .venv\\Scripts\\python.exe src\\_diag_grasp_pose.py
    .venv\\Scripts\\python.exe src\\_diag_grasp_pose.py --color red --hold 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tool
from arm_commander import (
    DEFAULT_ALPHA_DEG,
    DEFAULT_RESET_PWMS,
    FACING_RESET_PWMS,
    GRAB_ALPHA_FALLBACK_DEG,
    GRASP_Z_OFFSET_MM,
    GRIPPER_OPEN_PWM,
    GRIPPER_SERVO_ID,
    GRIPPER_TIME_MS,
    LIFT_PWMS,
    LIFT_TIME_MS,
    SEQUENCE_MOVE_TIME_MS,
    SEQUENCE_SETTLE_S,
    _calibrated_command_xy,
    _corrected_workspace_xy,
    _grasp_compensated_workspace_xy,
)
from arm_kinematics import (
    BASE_TRANSFORM,
    DEFAULT_LINKS_CM,
    ERROR_MESSAGES,
    SERVO_IDS,
    inverse_kinematics,
    workspace_to_base,
)
from config import Config

COLORS = ("red", "blue", "green", "yellow")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main() -> int:
    parser = argparse.ArgumentParser(description="移动到检测方块的抓取位置观察偏移")
    parser.add_argument(
        "--color",
        choices=COLORS,
        help="只移动到该颜色；不指定则依次访问所有检测到的颜色方块",
    )
    parser.add_argument(
        "--hold", type=float, default=3.0, help="到达抓取位置后停留观察秒数"
    )
    args = parser.parse_args()
    config = Config.from_env()
    config.robot.warmup_frames = 2
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tool.RobotTools(config) as tools:
        detected = tools.detect_targets()
        if detected.get("status") != "ok":
            print("DETECT_FAIL", detected)
            return 1
        targets = detected["targets"]
        print("ALL TARGETS:")
        for t in targets:
            print(
                " ", t.get("source"), t.get("label"), t.get("target_id"),
                [round(float(v), 1) for v in t.get("workspace_mm", [])],
            )
        by_color = {}
        for color in COLORS:
            matches = [
                t for t in targets
                if str(t.get("label")) == color
                and t.get("source") == "color"
            ] or [
                t for t in targets if str(t.get("label")) == color
            ]
            if matches:
                by_color[color] = matches[0]
        commander = tools._commander
        camera = tools._camera
        if commander is None or camera is None:
            print("NO ARM OR CAMERA")
            return 4
        selected_colors = (
            [args.color] if args.color else list(COLORS)
        )
        for color in selected_colors:
            target = by_color.get(color)
            if target is None:
                print(color, "NOT DETECTED")
                continue
            x, y = [float(v) for v in target["workspace_mm"]]
            z = float(config.robot.block_height_mm)
            corr_x, corr_y = _corrected_workspace_xy(x, y)
            true_x, true_y = _grasp_compensated_workspace_xy(x, y)
            x_des_cm, y_des_cm, z_cm = workspace_to_base(
                BASE_TRANSFORM, true_x, true_y, z + GRASP_Z_OFFSET_MM
            )
            x_cm, y_cm = _calibrated_command_xy(x_des_cm, y_des_cm)
            ik = None
            used_alpha = None
            attempts = []
            for alpha in (DEFAULT_ALPHA_DEG,) + GRAB_ALPHA_FALLBACK_DEG:
                candidate = inverse_kinematics(
                    x_cm, y_cm, z_cm, alpha, DEFAULT_LINKS_CM
                )
                ik = candidate
                if candidate.ok:
                    used_alpha = alpha
                    break
                attempts.append(
                    f"alpha={alpha}:code={candidate.error_code}"
                    f"({ERROR_MESSAGES.get(candidate.error_code, '未知错误')})"
                )
            print(
                f"{color}: visual=({x:.1f},{y:.1f}) "
                f"corrected=({corr_x:.1f},{corr_y:.1f}) "
                f"compensated=({true_x:.1f},{true_y:.1f}) "
                f"desired_base=({x_des_cm:.2f},{y_des_cm:.2f},{z_cm:.2f}) "
                f"cmd_base=({x_cm:.2f},{y_cm:.2f}) alpha={used_alpha}"
            )
            if ik is None or not ik.ok or ik.servo_pwms is None:
                code = ik.error_code if ik is not None else -1
                reason = ERROR_MESSAGES.get(code, "未知错误")
                print(
                    f"{color} 不可达 IK_FAIL: code={code} reason={reason} "
                    f"cmd_base=({x_cm:.2f},{y_cm:.2f},{z_cm:.2f})cm "
                    f"desired_base=({x_des_cm:.2f},{y_des_cm:.2f},{z_cm:.2f})cm "
                    f"alpha_tries=[{'; '.join(attempts)}]"
                )
                continue
            print(f"{color} pwms={ik.servo_pwms}")
            # 与 grab_and_place 第 1~2 步一致：张开、复位朝向、移动到抓取位置；不夹取。
            commander._send_pwms(
                ((GRIPPER_SERVO_ID, GRIPPER_OPEN_PWM),),
                GRIPPER_TIME_MS,
                0.5,
            )
            commander._send_pwms(
                tuple(zip(SERVO_IDS, FACING_RESET_PWMS)),
                SEQUENCE_MOVE_TIME_MS,
                SEQUENCE_SETTLE_S,
            )
            commander._send_pwms(
                tuple(zip(SERVO_IDS, ik.servo_pwms)),
                SEQUENCE_MOVE_TIME_MS,
                SEQUENCE_SETTLE_S,
            )
            print(f"{color} at grasp pose, hold {args.hold:.1f}s ...")
            time.sleep(max(0.0, float(args.hold)))
            for _ in range(3):
                camera.read()
            ok, frame = camera.read()
            if ok and frame is not None:
                photo = OUTPUT_DIR / f"hover_{color}.png"
                cv2.imwrite(str(photo), frame)
                print(f"{color} saved {photo}")
            commander._send_pwms(
                ((1, LIFT_PWMS[0]), (2, LIFT_PWMS[1])),
                LIFT_TIME_MS,
                1.5,
            )
            commander._send_pwms(
                tuple(zip(SERVO_IDS, DEFAULT_RESET_PWMS)),
                SEQUENCE_MOVE_TIME_MS,
                SEQUENCE_SETTLE_S,
            )
        print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
