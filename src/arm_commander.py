"""把视觉选中的目标直接换算成机械臂命令，并经串口发给机械臂。

流程：视觉目标工作平面坐标(mm) -> 基座坐标(cm) -> 逆运动学 ->
接口 B 的 move JSON -> 串口发送并校验应答。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from workspace_calibration import PIXEL_TO_WORKSPACE_MATRIX

from arm_kinematics import (
    BASE_TRANSFORM,
    DEFAULT_ALPHA_DEG,
    DEFAULT_LINKS_CM,
    ERROR_MESSAGES,
    SERVO_IDS,
    BaseTransform,
    build_native_commands,
    inverse_kinematics,
    workspace_to_base,
)
from arm_serial import ArmSerialLink
from vision_pipeline import VisionFrameResult


__all__ = [
    "DEFAULT_MIN_INTERVAL_S",
    "DEFAULT_MOVE_TIME_MS",
    "ArmAbortedError",
    "ArmCommander",
    "ArmMoveResult",
]


DEFAULT_MOVE_TIME_MS = 800

# 两次发送机械臂命令之间的最小间隔（秒），避免每帧都驱动舵机。
DEFAULT_MIN_INTERVAL_S = 0.5

# 钩爪舵机：ID 5，PWM 越小张得越大，1800 左右合拢。
GRIPPER_SERVO_ID = 5
GRIPPER_OPEN_PWM = 1100
GRIPPER_CLOSE_PWM = 1700

# 垂直朝向工作区域的复位姿态（底座、肩、肘、腕），实测底座 997 正对黑板。
FACING_RESET_PWMS = (997, 1500, 1500, 1500)

# 默认朝向（底座 1500）的垂直复位姿态。
DEFAULT_RESET_PWMS = (1500, 1500, 1500, 1500)

# 夹住后抬起（肩、肘）。
LIFT_PWMS = (1450, 2200)

# 默认朝向下放低机械臂（肩、肘、腕），底座保持 1500。
PLACE_LOWER_PWMS = (1615, 2376, 1150)

# 完整抓取流程中每一段的动作时间（毫秒）和等待稳定时间（秒）。
SEQUENCE_MOVE_TIME_MS = 1500
# 抓取高度相对视觉平面（方块顶面）的实测 Z 补偿（毫米）：下降 20mm。
GRASP_Z_OFFSET_MM = -20.0
# 2026-12-19 四色方块实测坐标与摄像头检测坐标拟合的位置相关修正（黑板 mm）：
#   x_true = a00*x_det + a01*y_det + b0
#   y_true = a10*x_det + a11*y_det + b1
# 用于替换原先固定 Y 轴 +20mm 的抓取补偿。
WORKSPACE_CORRECTION_A = (
    (0.96708857, 0.00776974),
    (-0.02764346, 0.85722616),
)
WORKSPACE_CORRECTION_B = (6.22885662, 22.51992431)
# 斜视摄像头高度视差补偿：夹爪在抓取高度（20mm）的投影相对方块基准面有偏移，
# 且误差随工作板 Y 增大。由顶面修正矩阵反推等效投影中心与高度系数：
#   y_grasp = y_true + k * (y_true - C_y)
# 底部（Y≈110mm）几乎不补偿，顶部（Y≈190mm）约补 +8mm。
GRASP_Y_PARALLAX_CENTER_MM = 115.7943718
GRASP_Y_PARALLAX_FACTOR = 0.10519532
# 2026-12-19 现场悬停观察得到的位置相关精细补偿（按像素双线性插值）。
# 四角像素点顺序：左上、右上、左下、右下；对应偏移 (X, Y) 单位 mm。
# 2026-12-24 按各位置实测调整：左上 Y -10；右下 X -10、Y -10；
# 右上 X +5、Y +5；左下不变。
# 原值：左上 (+20, +50)、右上 (+5.9, +56.5，由其余三点拟合)、
#       左下 (+15, +15)、右下 (0, +25)。
GRASP_FINE_OFFSETS_MM = (
    (20.0, 40.0),
    (10.9, 61.5),
    (15.0, 15.0),
    (-10.0, 15.0),
)
# 2026-12-24 四张照片（outputs/1~4.png）实测得到的位置相关 X 追加修正。
# 每点为 (工作板 X, 工作板 Y, ΔX)，单位 mm，只看位置、与颜色无关。
# 图1 三行 ΔX = 25 / 25 / 10；图2 = 20 / 20 / 10；
# 图3 = 15 / 15 / 0；图4 = 5 / 5 / 5。
GRASP_POSITION_X_OFFSETS_MM = (
    (53.0, 101.3, 25.0),
    (51.4, 171.7, 25.0),
    (50.6, 229.5, 10.0),
    (110.6, 100.5, 20.0),
    (107.1, 174.3, 20.0),
    (108.1, 232.4, 10.0),
    (210.4, 110.5, 15.0),
    (214.1, 172.8, 15.0),
    (214.1, 223.1, 0.0),
    (291.0, 104.6, 5.0),
    (297.5, 172.6, 5.0),
    (297.2, 231.9, 5.0),
)
# 2026-12-24 四张照片（outputs/5~8.png）实测得到的位置相关 Y 追加修正。
# 每点为 (工作板 X, 工作板 Y, ΔY)，单位 mm，只看位置、与颜色无关。
# 图5 全部超出臂展不录；图6 一行 ΔY = -10 / 0 / 0 / -10（蓝块未检出，用估位）；
# 图7 = 0 / +10 / +10 / 0；图8 = -10 / +10 / +10 / 0。
GRASP_POSITION_Y_OFFSETS_MM = (
    (39.1, 94.0, -10.0),
    (123.9, 92.1, 0.0),
    (213.8, 92.4, 0.0),
    (314.3, 91.8, -10.0),
    (36.9, 150.4, 0.0),
    (121.2, 151.0, 10.0),
    (216.1, 161.4, 10.0),
    (314.6, 155.4, 0.0),
    (38.9, 212.2, -10.0),
    (128.2, 210.6, 10.0),
    (213.9, 219.8, 10.0),
    (313.1, 216.9, 0.0),
)
# 单位正方形 (s,t) -> 像素 (u,v) 的透视映射，用于把任意像素反算为 (s,t)。
_GRASP_FINE_PIXEL_FROM_UNIT = (
    (146.1554664743958, -34.556386177376424, 169.1),
    (16.37307948791566, 102.60816072453933, 81.8),
    (0.08001187555462767, -0.09337187451062283, 1.0),
)
_GRASP_FINE_UNIT_FROM_PIXEL = np.linalg.inv(
    np.array(_GRASP_FINE_PIXEL_FROM_UNIT, dtype=np.float64)
)
# 静态标定：像素 -> 原始工作坐标的逆矩阵（原始坐标 -> 像素）。
_PIXEL_FROM_WORKSPACE_MATRIX = np.linalg.inv(PIXEL_TO_WORKSPACE_MATRIX)
# 真机二维标定（2026-12-18，四块摆成 2×2 两轮共 10 个点）的基座坐标仿射修正
# （单位 cm）：实际夹爪落点基座坐标 = A * 指令基座坐标 + T。
# 各点残差 RMS 由旧标定的 1.89 cm 降到 0.63 cm；
# 抓取时用逆映射反算指令基座坐标来按位置补偿。
BASE_CALIBRATION_A = (
    (1.25858432, -0.09582352),
    (0.02626354, 1.22401830),
)
BASE_CALIBRATION_T = (10.20585793, -6.63285444)
# 默认夹爪俯仰角逆解失败时，依次尝试的替代俯仰角（度）。
GRAB_ALPHA_FALLBACK_DEG = (-55.0, -50.0, -60.0, -65.0)
GRIPPER_TIME_MS = 800
GRIPPER_CLOSE_TIME_MS = 1200
LIFT_TIME_MS = 1000
SEQUENCE_SETTLE_S = 2.0
# 备用舵机 ID 4：按检测到的方块朝向旋转夹爪，使夹合方向与方块边垂直。
# 约定 1500 对应“夹合方向垂直于工作板 X 轴（90°）”，
# 方块长边角 angle_deg 的旋转量就是 angle_deg 本身。
# 2026-12-24 实机验证默认转动方向相反，故取负号翻转。
GRIPPER_ALIGN_SERVO_ID = 4
GRIPPER_ALIGN_NEUTRAL_PWM = 1500
# 暂不按角度转向：SIGN=0 时对齐 PWM 恒为 1500（中位）。
# 以后恢复转向时把这里改回 -1.0（实机验证过的方向）。
GRIPPER_ALIGN_SIGN = 0.0
GRIPPER_ALIGN_EXTRA_DEG = 0.0
GRIPPER_ALIGN_TIME_MS = 800
GRIPPER_ALIGN_SETTLE_S = 0.8


def _gripper_align_pwm(angle_deg: float) -> int:
    """按方块朝向计算备用舵机 PWM，使夹合方向与方块边垂直。"""
    delta_deg = float(angle_deg) * GRIPPER_ALIGN_SIGN + GRIPPER_ALIGN_EXTRA_DEG
    pwm = GRIPPER_ALIGN_NEUTRAL_PWM + round(2000.0 * delta_deg / 270.0)
    return max(500, min(2500, int(pwm)))


def _corrected_workspace_xy(
    x_mm: float, y_mm: float
) -> tuple[float, float]:
    """按位置把检测到的工作板坐标修正为方块真实坐标。"""
    a00, a01 = WORKSPACE_CORRECTION_A[0]
    a10, a11 = WORKSPACE_CORRECTION_A[1]
    b0, b1 = WORKSPACE_CORRECTION_B
    return (
        a00 * x_mm + a01 * y_mm + b0,
        a10 * x_mm + a11 * y_mm + b1,
    )


def _fine_offset_from_pixel(px: float, py: float) -> tuple[float, float]:
    """按四角像素锚点对偏移量做双线性插值，边界外取边缘值。"""
    u = (
        _GRASP_FINE_UNIT_FROM_PIXEL[0, 0] * px
        + _GRASP_FINE_UNIT_FROM_PIXEL[0, 1] * py
        + _GRASP_FINE_UNIT_FROM_PIXEL[0, 2]
    )
    v = (
        _GRASP_FINE_UNIT_FROM_PIXEL[1, 0] * px
        + _GRASP_FINE_UNIT_FROM_PIXEL[1, 1] * py
        + _GRASP_FINE_UNIT_FROM_PIXEL[1, 2]
    )
    w = (
        _GRASP_FINE_UNIT_FROM_PIXEL[2, 0] * px
        + _GRASP_FINE_UNIT_FROM_PIXEL[2, 1] * py
        + _GRASP_FINE_UNIT_FROM_PIXEL[2, 2]
    )
    s = max(0.0, min(1.0, u / w))
    t = max(0.0, min(1.0, v / w))
    tl, tr, bl, br = GRASP_FINE_OFFSETS_MM
    dx = (
        (1.0 - s) * (1.0 - t) * tl[0]
        + s * (1.0 - t) * tr[0]
        + (1.0 - s) * t * bl[0]
        + s * t * br[0]
    )
    dy = (
        (1.0 - s) * (1.0 - t) * tl[1]
        + s * (1.0 - t) * tr[1]
        + (1.0 - s) * t * bl[1]
        + s * t * br[1]
    )
    return dx, dy


def _position_offset_mm(
    offsets: tuple[tuple[float, float, float], ...],
    x_mm: float,
    y_mm: float,
) -> float:
    """按工作板位置对偏移表 (x, y, Δ) 插值（毫米）。

    先拟合全局线性趋势，再用反距离加权插值残差，
    使结果在实测点处等于给定修正量。
    """
    points = np.asarray(offsets, dtype=np.float64)
    px = points[:, 0]
    py = points[:, 1]
    pd = points[:, 2]
    design = np.column_stack([np.ones_like(px), px, py])
    coef, _, _, _ = np.linalg.lstsq(design, pd, rcond=None)
    trend = float(coef[0] + coef[1] * x_mm + coef[2] * y_mm)
    residual = pd - design @ coef
    d2 = (px - x_mm) ** 2 + (py - y_mm) ** 2
    if np.any(d2 < 1e-9):
        return float(pd[int(np.argmin(d2))])
    weights = 1.0 / d2
    return float(trend + np.sum(weights * residual) / np.sum(weights))


def _position_x_extra_mm(x_mm: float, y_mm: float) -> float:
    """按工作板位置返回额外的 X 方向修正（毫米）。"""
    return _position_offset_mm(GRASP_POSITION_X_OFFSETS_MM, x_mm, y_mm)


def _position_y_extra_mm(x_mm: float, y_mm: float) -> float:
    """按工作板位置返回额外的 Y 方向修正（毫米）。"""
    return _position_offset_mm(GRASP_POSITION_Y_OFFSETS_MM, x_mm, y_mm)


def _grasp_compensated_workspace_xy(
    x_mm: float, y_mm: float
) -> tuple[float, float]:
    """修正视觉坐标，补偿高度视差，再叠加位置偏移与按位置 X/Y 追加修正。"""
    corrected_x, corrected_y = _corrected_workspace_xy(x_mm, y_mm)
    compensated_y = corrected_y + GRASP_Y_PARALLAX_FACTOR * (
        corrected_y - GRASP_Y_PARALLAX_CENTER_MM
    )
    point = _PIXEL_FROM_WORKSPACE_MATRIX @ np.array(
        [x_mm, y_mm, 1.0], dtype=np.float64
    )
    px = float(point[0] / point[2])
    py = float(point[1] / point[2])
    dx, dy = _fine_offset_from_pixel(px, py)
    return (
        corrected_x
        + dx
        + _position_x_extra_mm(x_mm, y_mm),
        compensated_y
        + dy
        + _position_y_extra_mm(x_mm, y_mm),
    )


def _calibrated_command_xy(
    x_cm: float, y_cm: float
) -> tuple[float, float]:
    """把期望落点的基座坐标反算成需要下发的指令基座坐标。"""
    a00, a01 = BASE_CALIBRATION_A[0]
    a10, a11 = BASE_CALIBRATION_A[1]
    det = a00 * a11 - a01 * a10
    dx = x_cm - BASE_CALIBRATION_T[0]
    dy = y_cm - BASE_CALIBRATION_T[1]
    return (
        (a11 * dx - a01 * dy) / det,
        (-a10 * dx + a00 * dy) / det,
    )


class ArmAbortedError(Exception):
    """抓取流程被用户中止。"""


@dataclass(frozen=True, slots=True)
class ArmMoveResult:
    """一次机械臂命令的换算与发送结果。

    属性:
        sent:
            命令是否已发出并收到应答。
        seq:
            已发送命令的序号；未发送时为 None。
        error_code / message:
            逆解错误码与说明；成功时为 0 和“成功”。
        base_position_cm:
            换算后的基座坐标 (x, y, z)，单位 cm。
        servo_angles / servo_pwms:
            逆解得到的 4 个舵机角度与 PWM。
    """

    sent: bool
    seq: int | None
    error_code: int
    message: str
    base_position_cm: tuple[float, float, float] | None = None
    servo_angles: tuple[float, float, float, float] | None = None
    servo_pwms: tuple[int, int, int, int] | None = None


class ArmCommander:
    """视觉结果 -> 基座坐标 -> 逆运动学 -> 串口 JSON 命令。"""

    def __init__(
        self,
        link: ArmSerialLink,
        transform: BaseTransform = BASE_TRANSFORM,
        links_cm: tuple[float, float, float, float] = DEFAULT_LINKS_CM,
        alpha_deg: float = DEFAULT_ALPHA_DEG,
        move_time_ms: int = DEFAULT_MOVE_TIME_MS,
        min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
    ) -> None:
        """创建发送器。

        参数:
            link:
                已打开的串口连接（ArmSerialLink）。
            transform:
                黑板坐标到基座坐标的变换参数。
            links_cm:
                四段连杆长度 (L0, L1, L2, L3)，单位 cm。
            alpha_deg:
                夹爪俯仰角，单位度。
            move_time_ms:
            动作时间，单位毫秒。
            min_interval_s:
                两次发送之间的最小间隔秒数。

        异常:
            时间或间隔参数不合法时抛出 ValueError。
        """

        if move_time_ms <= 0:
            raise ValueError("move_time_ms 必须大于零")
        if min_interval_s < 0.0:
            raise ValueError("min_interval_s 不能为负数")

        self._link = link
        self._transform = transform
        self._links_cm = links_cm
        self._alpha_deg = float(alpha_deg)
        self._move_time_ms = int(move_time_ms)
        self._min_interval_s = float(min_interval_s)
        self._next_sequence = 1
        self._last_send_at: float | None = None
        self._last_commands: tuple[str, ...] | None = None
        self._abort_check: Callable[[], bool] | None = None

    def publish(self, result: VisionFrameResult) -> ArmMoveResult | None:
        """有目标时换算并发送一条 move 命令。

        参数:
            result:
                视觉流水线返回的完整单帧结果。

        返回:
            无目标或被限频跳过时返回 None；
            有目标时返回换算与发送结果（sent=False 表示逆解失败未发送）。

        异常:
            串口收发或应答异常时抛出 ArmSerialError。
        """

        position = result.workspace_position_mm
        if result.selected_target is None or position is None:
            return None

        now = time.monotonic()
        if (
            self._last_send_at is not None
            and now - self._last_send_at < self._min_interval_s
        ):
            return None

        x_cm, y_cm, z_cm = workspace_to_base(self._transform, *position)
        base_cm = (x_cm, y_cm, z_cm)
        ik = inverse_kinematics(
            x_cm,
            y_cm,
            z_cm,
            self._alpha_deg,
            self._links_cm,
        )
        if (
            not ik.ok
            or ik.servo_angles is None
            or ik.servo_pwms is None
        ):
            return ArmMoveResult(
                sent=False,
                seq=None,
                error_code=ik.error_code,
                message=ERROR_MESSAGES.get(ik.error_code, "未知错误"),
                base_position_cm=base_cm,
            )

        sequence = self._next_sequence
        commands = build_native_commands(
            ik.servo_pwms,
            self._move_time_ms,
        )
        if commands == self._last_commands:
            # 目标和姿态都没变，不重复发送相同命令。
            return None
        self._link.send_commands(commands)
        self._last_commands = commands
        self._next_sequence += 1
        self._last_send_at = now
        return ArmMoveResult(
            sent=True,
            seq=sequence,
            error_code=0,
            message=ERROR_MESSAGES[0],
            base_position_cm=base_cm,
            servo_angles=ik.servo_angles,
            servo_pwms=ik.servo_pwms,
        )

    def grab_and_place(
        self,
        result: VisionFrameResult,
        abort_check: Callable[[], bool] | None = None,
    ) -> ArmMoveResult:
        """执行一次完整抓取并放回默认朝向的流程。

        顺序：张开钩爪 -> 复位到垂直朝向工作区域 -> 移动到目标 ->
        合拢钩爪 -> 抬起 -> 恢复默认朝向（底座 1500）-> 放低机械臂 ->
        张开钩爪。

        参数:
            result:
                视觉流水线返回的完整单帧结果，需包含选中目标和坐标。
            abort_check:
                可选的取消检查回调；返回 True 时中止后续动作并抛出
                ArmAbortedError。

        返回:
            sent=True 表示整套动作已发送；无目标或逆解失败时 sent=False。

        异常:
            串口收发或应答异常时抛出 ArmSerialError；
            abort_check 返回 True 时抛出 ArmAbortedError。
        """

        self._abort_check = abort_check

        position = result.workspace_position_mm
        if result.selected_target is None or position is None:
            return ArmMoveResult(
                sent=False,
                seq=None,
                error_code=0,
                message="没有可抓取目标",
            )

        x_true_mm, y_true_mm = _grasp_compensated_workspace_xy(
            position[0], position[1]
        )
        x_des_cm, y_des_cm, z_cm = workspace_to_base(
            self._transform,
            x_true_mm,
            y_true_mm,
            position[2] + GRASP_Z_OFFSET_MM,
        )
        x_cm, y_cm = _calibrated_command_xy(x_des_cm, y_des_cm)
        base_cm = (x_cm, y_cm, z_cm)
        ik = None
        # 默认俯仰角不可解时（例如肘关节超限），依次尝试更陡的角度。
        for alpha_deg in (self._alpha_deg,) + GRAB_ALPHA_FALLBACK_DEG:
            candidate = inverse_kinematics(
                x_cm,
                y_cm,
                z_cm,
                alpha_deg,
                self._links_cm,
            )
            ik = candidate
            if candidate.ok:
                break
        if (
            ik is None
            or not ik.ok
            or ik.servo_angles is None
            or ik.servo_pwms is None
        ):
            error_code = ik.error_code if ik is not None else 5
            return ArmMoveResult(
                sent=False,
                seq=None,
                error_code=error_code,
                message=ERROR_MESSAGES.get(error_code, "未知错误"),
                base_position_cm=base_cm,
            )

        target_angle_deg = float(
            getattr(result.selected_target, "angle_deg", 0.0)
        )
        align_pwm = _gripper_align_pwm(target_angle_deg)

        sequence = self._next_sequence
        # 1. 张开钩爪，避免移动时碰到目标。
        self._send_pwms(
            ((GRIPPER_SERVO_ID, GRIPPER_OPEN_PWM),),
            GRIPPER_TIME_MS,
            0.5,
        )
        # 2. 复位到垂直朝向工作区域。
        self._send_pwms(
            tuple(zip(SERVO_IDS, FACING_RESET_PWMS)),
            SEQUENCE_MOVE_TIME_MS,
            SEQUENCE_SETTLE_S,
        )
        # 3. 备用舵机按方块角度旋转，使夹合方向与方块边垂直。
        self._send_pwms(
            ((GRIPPER_ALIGN_SERVO_ID, align_pwm),),
            GRIPPER_ALIGN_TIME_MS,
            GRIPPER_ALIGN_SETTLE_S,
        )
        # 4. 移动到目标位置。
        self._send_pwms(
            tuple(zip(SERVO_IDS, ik.servo_pwms)),
            SEQUENCE_MOVE_TIME_MS,
            SEQUENCE_SETTLE_S,
        )
        # 5. 合拢钩爪夹住目标。
        self._send_pwms(
            ((GRIPPER_SERVO_ID, GRIPPER_CLOSE_PWM),),
            GRIPPER_CLOSE_TIME_MS,
            1.5,
        )
        # 6. 抬起。
        self._send_pwms(
            ((1, LIFT_PWMS[0]), (2, LIFT_PWMS[1])),
            LIFT_TIME_MS,
            1.5,
        )
        # 7. 恢复默认朝向，并把备用舵机放回中性位置。
        self._send_pwms(
            tuple(zip(SERVO_IDS, DEFAULT_RESET_PWMS))
            + ((GRIPPER_ALIGN_SERVO_ID, GRIPPER_ALIGN_NEUTRAL_PWM),),
            SEQUENCE_MOVE_TIME_MS,
            SEQUENCE_SETTLE_S,
        )
        # 8. 在默认朝向下放低机械臂。
        self._send_pwms(
            ((1, PLACE_LOWER_PWMS[0]),
             (2, PLACE_LOWER_PWMS[1]),
             (3, PLACE_LOWER_PWMS[2])),
            SEQUENCE_MOVE_TIME_MS,
            SEQUENCE_SETTLE_S,
        )
        # 9. 张开钩爪放下目标。
        self._send_pwms(
            ((GRIPPER_SERVO_ID, GRIPPER_OPEN_PWM),),
            GRIPPER_TIME_MS,
            1.0,
        )

        self._abort_check = None
        self._next_sequence += 1
        self._last_commands = None
        self._last_send_at = time.monotonic()
        return ArmMoveResult(
            sent=True,
            seq=sequence,
            error_code=0,
            message=ERROR_MESSAGES[0],
            base_position_cm=base_cm,
            servo_angles=ik.servo_angles,
            servo_pwms=ik.servo_pwms,
        )

    def _send_pwms(
        self,
        pairs: tuple[tuple[int, int], ...],
        move_time_ms: int,
        settle_s: float,
    ) -> None:
        """逐段发送指定舵机的 PWM 命令并等待动作完成（可被中止）。"""

        abort_check = self._abort_check
        if abort_check is not None and abort_check():
            raise ArmAbortedError("用户中止抓取")

        commands = [
            f"#{int(servo_id):03d}P{int(pwm):04d}T{int(move_time_ms):04d}!"
            for servo_id, pwm in pairs
        ]
        self._link.send_commands(commands)
        if abort_check is None:
            time.sleep(settle_s)
            return

        deadline = time.monotonic() + settle_s
        while True:
            if abort_check():
                raise ArmAbortedError("用户中止抓取")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            time.sleep(min(0.05, remaining))
