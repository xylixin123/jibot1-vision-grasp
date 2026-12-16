"""把视觉选中的目标直接换算成机械臂命令，并经串口发给机械臂。

流程：视觉目标工作平面坐标(mm) -> 基座坐标(cm) -> 逆运动学 ->
接口 B 的 move JSON -> 串口发送并校验应答。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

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
# 抓取点相对视觉目标坐标的实测补偿（毫米）：夹爪需要更靠内、略偏 +X 并下探，
# 否则会悬在方块上方/侧上方而抓空。
GRASP_OFFSET_MM = (6.0, -33.0, -25.0)
# 默认夹爪俯仰角逆解失败时，依次尝试的替代俯仰角（度）。
GRAB_ALPHA_FALLBACK_DEG = (-55.0, -50.0, -60.0, -65.0)
GRIPPER_TIME_MS = 800
GRIPPER_CLOSE_TIME_MS = 1200
LIFT_TIME_MS = 1000
SEQUENCE_SETTLE_S = 2.0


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

    def grab_and_place(self, result: VisionFrameResult) -> ArmMoveResult:
        """执行一次完整抓取并放回默认朝向的流程。

        顺序：张开钩爪 -> 复位到垂直朝向工作区域 -> 移动到目标 ->
        合拢钩爪 -> 抬起 -> 恢复默认朝向（底座 1500）-> 放低机械臂 ->
        张开钩爪。

        参数:
            result:
                视觉流水线返回的完整单帧结果，需包含选中目标和坐标。

        返回:
            sent=True 表示整套动作已发送；无目标或逆解失败时 sent=False。

        异常:
            串口收发或应答异常时抛出 ArmSerialError。
        """

        position = result.workspace_position_mm
        if result.selected_target is None or position is None:
            return ArmMoveResult(
                sent=False,
                seq=None,
                error_code=0,
                message="没有可抓取目标",
            )

        x_cm, y_cm, z_cm = workspace_to_base(
            self._transform,
            position[0] + GRASP_OFFSET_MM[0],
            position[1] + GRASP_OFFSET_MM[1],
            position[2] + GRASP_OFFSET_MM[2],
        )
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
        # 3. 移动到目标位置。
        self._send_pwms(
            tuple(zip(SERVO_IDS, ik.servo_pwms)),
            SEQUENCE_MOVE_TIME_MS,
            SEQUENCE_SETTLE_S,
        )
        # 4. 合拢钩爪夹住目标。
        self._send_pwms(
            ((GRIPPER_SERVO_ID, GRIPPER_CLOSE_PWM),),
            GRIPPER_CLOSE_TIME_MS,
            1.5,
        )
        # 5. 抬起。
        self._send_pwms(
            ((1, LIFT_PWMS[0]), (2, LIFT_PWMS[1])),
            LIFT_TIME_MS,
            1.5,
        )
        # 6. 恢复默认朝向（底座 1500，四关节垂直）。
        self._send_pwms(
            tuple(zip(SERVO_IDS, DEFAULT_RESET_PWMS)),
            SEQUENCE_MOVE_TIME_MS,
            SEQUENCE_SETTLE_S,
        )
        # 7. 在默认朝向下放低机械臂。
        self._send_pwms(
            ((1, PLACE_LOWER_PWMS[0]),
             (2, PLACE_LOWER_PWMS[1]),
             (3, PLACE_LOWER_PWMS[2])),
            SEQUENCE_MOVE_TIME_MS,
            SEQUENCE_SETTLE_S,
        )
        # 8. 张开钩爪放下目标。
        self._send_pwms(
            ((GRIPPER_SERVO_ID, GRIPPER_OPEN_PWM),),
            GRIPPER_TIME_MS,
            1.0,
        )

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
        """逐段发送指定舵机的 PWM 命令并等待动作完成。"""

        commands = [
            f"#{int(servo_id):03d}P{int(pwm):04d}T{int(move_time_ms):04d}!"
            for servo_id, pwm in pairs
        ]
        self._link.send_commands(commands)
        time.sleep(settle_s)
