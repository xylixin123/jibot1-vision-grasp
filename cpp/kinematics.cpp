#include "kinematics.hpp"
#include <cmath>

static constexpr float PI = 3.1415926f;

void setup_kinematics(float L0, float L1, float L2, float L3, Kinematics& k) {
    k.L0 = L0 * 10;
    k.L1 = L1 * 10;
    k.L2 = L2 * 10;
    k.L3 = L3 * 10;
}

int kinematics_analysis(float x, float y, float z, float Alpha, Kinematics& k) {
    float theta3, theta4, theta5, theta6;
    float aaa, bbb, ccc, zf_flag;

    x *= 10; y *= 10; z *= 10;

    const float l0 = k.L0, l1 = k.L1, l2 = k.L2, l3 = k.L3;

    // 第1步：底座旋转，把 3D 降为 2D（注意：出厂用 atan 而非 atan2，象限处理粗糙，暂保留）
    if (x == 0) {
        theta6 = 0.0f;
    } else {
        theta6 = atan(x / y) * 180.0f / PI;
    }

    // 第2步：由末端姿态 Alpha 反推腕关节位置
    y = sqrt(x * x + y * y);
    y = y - l3 * cos(Alpha * PI / 180.0f);
    z = z - l0 - l3 * sin(Alpha * PI / 180.0f);
    if (z < -l0) {
        return 1;   // 目标过低
    }
    if (sqrt(y * y + z * z) > (l1 + l2)) {
        return 2;   // 超出臂展
    }

    // 第3步：余弦定理解两连杆（肩 theta5 / 肘 theta4）
    ccc = acos(y / sqrt(y * y + z * z));
    bbb = (y * y + z * z + l1 * l1 - l2 * l2) / (2 * l1 * sqrt(y * y + z * z));
    if (bbb > 1 || bbb < -1) {
        return 5;   // 几何无解
    }
    zf_flag = (z < 0) ? -1.0f : 1.0f;
    theta5 = ccc * zf_flag + acos(bbb);
    theta5 = theta5 * 180.0f / PI;
    if (theta5 > 180.0f || theta5 < 0.0f) {
        return 6;   // 肩关节超限
    }

    aaa = -(y * y + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2);
    if (aaa > 1 || aaa < -1) {
        return 3;   // 几何无解
    }
    theta4 = acos(aaa);
    theta4 = 180.0f - theta4 * 180.0f / PI;
    if (theta4 > 135.0f || theta4 < -135.0f) {
        return 4;   // 肘关节超限
    }

    // 第4步：腕角补偿，使夹爪保持 Alpha
    theta3 = Alpha - theta5 + theta4;
    if (theta3 > 90.0f || theta3 < -90.0f) {
        return 7;   // 腕关节超限
    }

    k.servo_angle[0] = theta6;
    k.servo_angle[1] = theta5 - 90;
    k.servo_angle[2] = theta4;
    k.servo_angle[3] = theta3;

    k.servo_pwm[0] = (int)(1500 - 2000.0f * k.servo_angle[0] / 270.0f);
    k.servo_pwm[1] = (int)(1500 + 2000.0f * k.servo_angle[1] / 270.0f);
    k.servo_pwm[2] = (int)(1500 + 2000.0f * k.servo_angle[2] / 270.0f);
    k.servo_pwm[3] = (int)(1500 + 2000.0f * k.servo_angle[3] / 270.0f);

    return 0;
}

void kinematics_forward(float theta6, float theta5, float theta4, float theta3,
                        const Kinematics& k,
                        float& x, float& y, float& z, float& alpha) {
    const float t5 = theta5 * PI / 180.0f;
    const float t4 = theta4 * PI / 180.0f;
    const float t6 = theta6 * PI / 180.0f;

    // 臂平面内（径向 r，竖直 z）：肩在原点高 l0 处
    const float r_w = k.L1 * cos(t5) + k.L2 * cos(t5 - t4);
    const float z_w = k.L0 + k.L1 * sin(t5) + k.L2 * sin(t5 - t4);

    // 夹爪方向角 = theta5 - theta4 + theta3（与逆解第4步互逆）
    alpha = theta5 - theta4 + theta3;
    const float ar = alpha * PI / 180.0f;

    const float r = r_w + k.L3 * cos(ar);
    const float zz = z_w + k.L3 * sin(ar);

    // 底座旋转回 3D（逆解 theta6 = atan(x/y) 的反变换）
    x = r * sin(t6) / 10.0f;
    y = r * cos(t6) / 10.0f;
    z = zz / 10.0f;
}
