"""机械臂坐标变换与逆运动学（从 cpp/ 移植到 Python）。

对应 C++ 的两个文件：
- cpp/workspace_transform.cpp：黑板坐标(mm) -> 基座坐标(cm)。
- cpp/kinematics.cpp：基座坐标(cm) + 夹爪俯仰角 -> 4 个舵机角度和 PWM。

坐标约定（与 cpp/workspace_transform.hpp 一致）：
- 黑板坐标系：由 workspace_calibration.py 定义。
- 基座坐标系：原点在机械臂底座中心，y 轴为机械臂正前方。
- 变换公式：p_B = R(-theta) * (p_W - origin)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


__all__ = [
    "BASE_TRANSFORM",
    "DEFAULT_ALPHA_DEG",
    "DEFAULT_LINKS_CM",
    "ERROR_MESSAGES",
    "SERVO_IDS",
    "BaseTransform",
    "IkResult",
    "build_native_commands",
    "forward_kinematics",
    "inverse_kinematics",
    "workspace_to_base",
]


# 机械臂 4 个总线舵机 ID：底座、肩、肘、腕/钩爪（自下而上）。
SERVO_IDS = (0, 1, 2, 3)


# 连杆长度（cm），对应官方数据 110/105/75/190 mm（四段之和 480 mm，
# 与实物 438 mm 尺度一致）；内部 ×10 后按 mm 参与计算。
DEFAULT_LINKS_CM = (11.0, 10.5, 7.5, 19.0)

# 夹爪俯仰角（度），C++ 建议范围 -25 ~ -65。
DEFAULT_ALPHA_DEG = -45.0

# 逆解错误码，语义与 cpp/kinematics.hpp 一致。
ERROR_MESSAGES = {
    0: "成功",
    1: "目标过低",
    2: "超出臂展",
    3: "几何无解",
    4: "肘关节超限",
    5: "几何无解",
    6: "肩关节超限",
    7: "腕关节超限",
}


@dataclass(frozen=True, slots=True)
class BaseTransform:
    """黑板坐标系到基座坐标系的二维刚体变换参数。"""

    origin_x_mm: float
    origin_y_mm: float
    theta_deg: float


# 基座原点 (170, 350) mm = (17, 35) cm，用户已确认（黄块在原点附近）。
# theta 为实测值：修正底座转向后，底座 PWM 997（theta6≈-67.9°）时机械臂
# 垂直正对工作区域（黑板 -y 方向），换算得 theta = -67.9 - 180 = 112.1°。
BASE_TRANSFORM = BaseTransform(170.0, 350.0, 112.1)


@dataclass(frozen=True, slots=True)
class IkResult:
    """逆运动学结果。

    error_code 为 0 时表示成功，此时 servo_angles / servo_pwms 有值；
    否则对应 ERROR_MESSAGES 中的失败原因。
    """

    error_code: int
    servo_angles: tuple[float, float, float, float] | None = None
    servo_pwms: tuple[int, int, int, int] | None = None

    @property
    def ok(self) -> bool:
        """是否逆解成功。"""

        return self.error_code == 0


def workspace_to_base(
    transform: BaseTransform,
    x_mm: float,
    y_mm: float,
    z_mm: float,
) -> tuple[float, float, float]:
    """把黑板坐标(mm)换算成基座坐标(cm)。

    参数:
        transform:
            基座原点在黑板坐标系的 (X, Y) 和朝向 theta。
        x_mm / y_mm / z_mm:
            黑板坐标系的毫米坐标。

    返回:
        基座坐标系的 (x, y, z)，单位 cm。
    """

    theta = math.radians(transform.theta_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    dx = x_mm - transform.origin_x_mm
    dy = y_mm - transform.origin_y_mm

    x_b_mm = cos_t * dx + sin_t * dy
    y_b_mm = -sin_t * dx + cos_t * dy

    return (x_b_mm / 10.0, y_b_mm / 10.0, z_mm / 10.0)


def inverse_kinematics(
    x_cm: float,
    y_cm: float,
    z_cm: float,
    alpha_deg: float,
    links_cm: tuple[float, float, float, float] = DEFAULT_LINKS_CM,
) -> IkResult:
    """逆运动学：基座坐标(cm) + 夹爪俯仰角 -> 舵机角度和 PWM。

    算法与 cpp/kinematics.cpp 的 kinematics_analysis 相同：
    - 第 1 步：底座旋转把 3D 降到 2D（沿用 atan(x/y)）。
    - 第 2 步：由 alpha 反推腕关节位置，检查过低和臂展。
    - 第 3 步：余弦定理解两连杆，得到肩 theta5、肘 theta4。
    - 第 4 步：腕角补偿，使夹爪保持 alpha。

    参数:
        x_cm / y_cm / z_cm:
            目标点在基座坐标系的坐标，单位 cm。
        alpha_deg:
            夹爪俯仰角，单位度。
        links_cm:
            四段连杆长度 (L0, L1, L2, L3)，单位 cm。

    返回:
        IkResult；error_code 非 0 时角度和 PWM 为 None。
    """

    l0, l1, l2, l3 = (value * 10.0 for value in links_cm)
    x = x_cm * 10.0
    y = y_cm * 10.0
    z = z_cm * 10.0

    # 第 1 步：底座旋转。沿用 C++ 的 atan(x/y)，y == 0 时等价于 ±90°。
    if x == 0.0:
        theta6 = 0.0
    elif y == 0.0:
        theta6 = 90.0 if x > 0.0 else -90.0
    else:
        theta6 = math.degrees(math.atan(x / y))

    # 第 2 步：由末端姿态 Alpha 反推腕关节位置。
    y = math.hypot(x, y)
    alpha_rad = math.radians(alpha_deg)
    y -= l3 * math.cos(alpha_rad)
    z = z - l0 - l3 * math.sin(alpha_rad)
    if z < -l0:
        return IkResult(1)

    reach = math.hypot(y, z)
    if reach > l1 + l2:
        return IkResult(2)
    if reach <= 0.0:
        return IkResult(5)

    # 第 3 步：余弦定理解两连杆（肩 theta5 / 肘 theta4）。
    cos_ccc = max(-1.0, min(1.0, y / reach))
    ccc = math.acos(cos_ccc)
    bbb = (y * y + z * z + l1 * l1 - l2 * l2) / (2.0 * l1 * reach)
    if bbb > 1.0 or bbb < -1.0:
        return IkResult(5)

    zf_flag = -1.0 if z < 0.0 else 1.0
    theta5 = math.degrees(ccc * zf_flag + math.acos(bbb))
    if theta5 > 180.0 or theta5 < 0.0:
        return IkResult(6)

    aaa = -(y * y + z * z - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if aaa > 1.0 or aaa < -1.0:
        return IkResult(3)
    theta4 = 180.0 - math.degrees(math.acos(aaa))
    if theta4 > 135.0 or theta4 < -135.0:
        return IkResult(4)

    # 第 4 步：腕角补偿，使夹爪保持 Alpha。
    theta3 = alpha_deg - theta5 + theta4
    if theta3 > 90.0 or theta3 < -90.0:
        return IkResult(7)

    # 与 C++ 的 servo_angle[4] 对应：底座、肩(减去 90°)、肘、腕。
    servo_angles = (
        theta6,
        theta5 - 90.0,
        theta4,
        theta3,
    )
    servo_pwms = (
        # 实测底座转向与公式相反：角度增大需增大 PWM，故此处为加号。
        int(1500.0 + 2000.0 * servo_angles[0] / 270.0),
        int(1500.0 + 2000.0 * servo_angles[1] / 270.0),
        int(1500.0 + 2000.0 * servo_angles[2] / 270.0),
        int(1500.0 + 2000.0 * servo_angles[3] / 270.0),
    )
    return IkResult(0, servo_angles, servo_pwms)


def forward_kinematics(
    theta6: float,
    theta5: float,
    theta4: float,
    theta3: float,
    links_cm: tuple[float, float, float, float] = DEFAULT_LINKS_CM,
) -> tuple[float, float, float, float]:
    """正运动学：4 个几何关节角(度) -> 末端 (x, y, z) cm 和 alpha(度)。

    与 cpp/kinematics.cpp 的 kinematics_forward 相同，用于闭环测试。
    """

    l0, l1, l2, l3 = (value * 10.0 for value in links_cm)
    t6 = math.radians(theta6)
    t5 = math.radians(theta5)
    t4 = math.radians(theta4)

    # 臂平面内（径向 r，竖直 z）：肩在原点高 l0 处。
    r_w = l1 * math.cos(t5) + l2 * math.cos(t5 - t4)
    z_w = l0 + l1 * math.sin(t5) + l2 * math.sin(t5 - t4)

    # 夹爪方向角 = theta5 - theta4 + theta3（与逆解第 4 步互逆）。
    alpha = theta5 - theta4 + theta3
    alpha_rad = math.radians(alpha)

    r = r_w + l3 * math.cos(alpha_rad)
    zz = z_w + l3 * math.sin(alpha_rad)

    x = r * math.sin(t6) / 10.0
    y = r * math.cos(t6) / 10.0
    z = zz / 10.0
    return (x, y, z, alpha)


def build_native_commands(
    servo_pwms: tuple[int, int, int, int],
    move_time_ms: int = 800,
    servo_ids: tuple[int, int, int, int] = SERVO_IDS,
) -> tuple[str, ...]:
    """按总线舵机原生协议为 4 个舵机各生成一段命令。

    每段格式：`#IDP位置T时间!`，例如 `#000P1500T0800!`。
    控制器连续收多段时可能漏回显，因此由调用方逐段发送。

    参数:
        servo_pwms:
            4 个舵机 PWM（500–2500），顺序与 servo_ids 一致。
        move_time_ms:
            动作时间（毫秒）。
        servo_ids:
            4 个舵机 ID，默认 0–3（底座、肩、肘、腕/钩爪）。

    返回:
        4 段命令文本，顺序与 servo_pwms 一致。

    异常:
        PWM 超出 500–2500、ID 超出 0–255、时间非正或长度不对时抛出 ValueError。
    """

    if move_time_ms <= 0:
        raise ValueError("move_time_ms 必须大于零")
    if len(servo_pwms) != 4 or len(servo_ids) != 4:
        raise ValueError("PWM 和舵机 ID 必须各有 4 个")

    commands = []
    for servo_id, pwm in zip(servo_ids, servo_pwms):
        if not 0 <= int(servo_id) <= 255:
            raise ValueError(f"舵机 ID 超出范围：{servo_id}")
        if not 500 <= int(pwm) <= 2500:
            raise ValueError(f"舵机 PWM 超出 500–2500：{pwm}")
        commands.append(
            f"#{int(servo_id):03d}P{int(pwm):04d}T{int(move_time_ms):04d}!"
        )
    return tuple(commands)
