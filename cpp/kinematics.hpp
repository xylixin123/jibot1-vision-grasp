#pragma once

// R3 逆运动学模块
// 算法参考出厂固件 z_kinematics.c（几何法，4 自由度），参数以实物校准为准。
// 单位约定：对外接口坐标用 cm（与出厂 main 调用习惯一致），内部计算用 mm。

struct Kinematics {
    float L0, L1, L2, L3;   // 连杆长度（内部单位 mm）
    float servo_angle[4];   // 输出：4 个舵机角度（度）
    int   servo_pwm[4];     // 输出：4 个舵机 PWM
};

// 初始化连杆长度，输入单位 cm（内部 x10 转 mm，与出厂一致）
void setup_kinematics(float L0, float L1, float L2, float L3, Kinematics& k);

// 逆运动学：目标点 (x,y,z) 单位 cm + 夹爪俯仰角 Alpha（度，建议 -25~-65）
// 返回 0 成功；非 0 为失败原因（语义与出厂代码一致）：
//   1 目标过低  2 超出臂展  3/5 几何无解  4 肘关节超限  6 肩关节超限  7 腕关节超限
int kinematics_analysis(float x, float y, float z, float Alpha, Kinematics& k);

// 正运动学（出厂代码没有，为闭环测试补写）
// 输入 4 个几何关节角（度）：theta6 底座 / theta5 肩 / theta4 肘 / theta3 腕
// 输出末端位置 (x,y,z) 单位 cm 与夹爪俯仰角 alpha（度）
void kinematics_forward(float theta6, float theta5, float theta4, float theta3,
                        const Kinematics& k,
                        float& x, float& y, float& z, float& alpha);
