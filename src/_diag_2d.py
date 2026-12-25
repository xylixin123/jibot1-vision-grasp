"""临时诊断（二维标定用）：把四块摆成 2×2 后，依次移动到四块位置上方的
抓取高度（不夹取）并拍照，同时把本次下发的基座坐标写入 outputs/cal2d.json，
供离线量取夹爪实际落点并重拟合 BASE_CALIBRATION_A/T。

与 _diag_y.py 的区别：
1. 默认不使用旧的仿射修正 _calibrated_command_xy，直接下发期望基座坐标，
   这样量出来的数据描述机械臂本身的响应；加 --affine 则与正式抓取流程一致。
2. 会把每一块被检测到的像素位置和下发基座坐标一起存盘，不必手抄日志。
3. --prefix 可以改输出文件名前缀，避免覆盖上一轮数据。
"""

from __future__ import annotations

import argparse
import json
import sys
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
    GRIPPER_ALIGN_NEUTRAL_PWM,
    GRIPPER_ALIGN_SERVO_ID,
    GRIPPER_ALIGN_SETTLE_S,
    GRIPPER_ALIGN_TIME_MS,
    GRIPPER_OPEN_PWM,
    GRIPPER_SERVO_ID,
    GRIPPER_TIME_MS,
    LIFT_PWMS,
    LIFT_TIME_MS,
    SEQUENCE_MOVE_TIME_MS,
    SEQUENCE_SETTLE_S,
    _calibrated_command_xy,
    _gripper_align_pwm,
)
from arm_kinematics import (
    BASE_TRANSFORM,
    DEFAULT_LINKS_CM,
    SERVO_IDS,
    inverse_kinematics,
    workspace_to_base,
)
from config import Config

COLORS = ("red", "blue", "green", "yellow")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main() -> int:
    parser = argparse.ArgumentParser(description="二维标定诊断测量")
    parser.add_argument(
        "--affine",
        action="store_true",
        help="与正式抓取流程一致，先经过 _calibrated_command_xy 仿射修正",
    )
    parser.add_argument("--prefix", default="cal2d", help="输出文件名前缀")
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
                " ", t.get("source"), t.get("label"),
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
        records = []
        for color in COLORS:
            target = by_color.get(color)
            if target is None:
                print(color, "NOT DETECTED")
                continue
            x, y = [float(v) for v in target["workspace_mm"]]
            z = float(config.robot.block_height_mm)
            x_des_cm, y_des_cm, z_cm = workspace_to_base(
                BASE_TRANSFORM, x, y, z + GRASP_Z_OFFSET_MM
            )
            if args.affine:
                # 与正式抓取流程一致：先做旧仿射修正再下发。
                x_cm, y_cm = _calibrated_command_xy(x_des_cm, y_des_cm)
            else:
                x_cm, y_cm = x_des_cm, y_des_cm
            ik = None
            used_alpha = None
            for alpha in (DEFAULT_ALPHA_DEG,) + GRAB_ALPHA_FALLBACK_DEG:
                candidate = inverse_kinematics(
                    x_cm, y_cm, z_cm, alpha, DEFAULT_LINKS_CM
                )
                ik = candidate
                if candidate.ok:
                    used_alpha = alpha
                    break
            print(
                f"{color}: visual=({x:.1f},{y:.1f}) cmd_base=("
                f"{x_cm:.2f},{y_cm:.2f},{z_cm:.2f}) alpha={used_alpha}"
            )
            if ik is None or not ik.ok or ik.servo_pwms is None:
                print(f"{color} IK_FAIL {ik}")
                continue
            print(f"{color} pwms={ik.servo_pwms}")
            target_angle_deg = float(target.get("angle_deg", 0.0))
            align_pwm = _gripper_align_pwm(target_angle_deg)
            print(f"{color} angle={target_angle_deg:.1f}deg align_pwm={align_pwm}")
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
                ((GRIPPER_ALIGN_SERVO_ID, align_pwm),),
                GRIPPER_ALIGN_TIME_MS,
                GRIPPER_ALIGN_SETTLE_S,
            )
            commander._send_pwms(
                tuple(zip(SERVO_IDS, ik.servo_pwms)),
                SEQUENCE_MOVE_TIME_MS,
                SEQUENCE_SETTLE_S,
            )
            for _ in range(3):
                camera.read()
            ok, frame = camera.read()
            photo = f"{args.prefix}_{color}.png"
            if ok and frame is not None:
                cv2.imwrite(str(OUTPUT_DIR / photo), frame)
                print(f"{color} saved outputs/{photo}")
            records.append(
                {
                    "color": color,
                    "pixel_center": [float(v) for v in target["pixel_center"]],
                    "pixel_box": [int(v) for v in target["pixel_box"]],
                    "workspace_mm": [x, y],
                    "cmd_base_cm": [x_cm, y_cm, z_cm],
                    "alpha_deg": used_alpha,
                    "servo_pwms": [int(v) for v in ik.servo_pwms],
                    "photo": photo,
                }
            )
            commander._send_pwms(
                ((1, LIFT_PWMS[0]), (2, LIFT_PWMS[1])),
                LIFT_TIME_MS,
                1.5,
            )
            commander._send_pwms(
                tuple(zip(SERVO_IDS, DEFAULT_RESET_PWMS))
                + ((GRIPPER_ALIGN_SERVO_ID, GRIPPER_ALIGN_NEUTRAL_PWM),),
                SEQUENCE_MOVE_TIME_MS,
                SEQUENCE_SETTLE_S,
            )
        record_path = OUTPUT_DIR / f"{args.prefix}.json"
        record_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"SAVED {record_path}")
        print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
