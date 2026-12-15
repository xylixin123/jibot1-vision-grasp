#include "kinematics.hpp"
#include <cstdio>
#include <cmath>

// R3 闭环测试：正运动学 -> 逆运动学 -> 对比角度
// 纪律（继承 PROGRESS.md）：实际运行通过的才能写"已测试"

static int g_pass = 0, g_fail = 0;

static bool close(float a, float b, float tol = 0.5f) {
    return fabs(a - b) <= tol;
}

// 给定 4 个几何关节角，FK 算出末端位姿，再 IK 解回，检查是否还原
static void test_roundtrip(const char* name,
                           float t6, float t5, float t4, float t3) {
    Kinematics k;
    setup_kinematics(110, 105, 75, 190, k);   // 出厂 z_main.c 实测值

    float x, y, z, alpha;
    kinematics_forward(t6, t5, t4, t3, k, x, y, z, alpha);

    int ret = kinematics_analysis(x, y, z, alpha, k);

    bool ok = (ret == 0)
        && close(k.servo_angle[0], t6)
        && close(k.servo_angle[1] + 90, t5)   // 出厂约定 servo_angle[1] = theta5 - 90
        && close(k.servo_angle[2], t4)
        && close(k.servo_angle[3], t3);

    printf("[%s] %-16s FK=(%.2f, %.2f, %.2f, A=%.1f)  IK ret=%d  angle=(%.1f, %.1f, %.1f, %.1f)\n",
           ok ? "PASS" : "FAIL", name, x, y, z, alpha, ret,
           k.servo_angle[0], k.servo_angle[1] + 90, k.servo_angle[2], k.servo_angle[3]);
    ok ? g_pass++ : g_fail++;
}

// 指定期望错误码的用例
static void test_error(const char* name, float x, float y, float z, float alpha, int expect) {
    Kinematics k;
    setup_kinematics(110, 105, 75, 190, k);
    int ret = kinematics_analysis(x, y, z, alpha, k);
    bool ok = (ret == expect);
    printf("[%s] %-16s ret=%d (expect %d)\n", ok ? "PASS" : "FAIL", name, ret, expect);
    ok ? g_pass++ : g_fail++;
}

int main() {
    printf("=== R3 闭环测试（连杆参数: L0=110 L1=105 L2=75 L3=190，出厂 z_main.c 值）===\n");

    // 正常位姿闭环（theta5 取 0~180，theta4 <=135，theta3 在 ±90 内）
    test_roundtrip("mid-front",   0,  90, 45, -85);   // alpha = 90-45-85 = -40
    test_roundtrip("right-high", 30, 100, 60, -80);   // alpha = -40
    test_roundtrip("left-low",  -20,  60, 30, -80);   // alpha = -50
    test_roundtrip("straight",    0, 120, 40, -25);   // alpha = -55

    // 不可达 / 越界用例（单位 cm；数值经几何验算）
    test_error("too-far",    0, 320,  50, -45, 2);    // 腕点距离 > L1+L2=1800mm
    test_error("too-low",    0,  10, -150, -45, 1);   // z' < -L0

    // 已知边界问题（出厂代码缺陷，不是测试错误）：
    // theta3 恰为 -90 时，限位判断 theta3 < -90 无浮点裕量，
    // 合法边界角被误判超限。此处用 FK 现算的精确边界点复现。
    // 记录于 PROGRESS/失败案例，真机使用前修复（加 epsilon 裕量）。
    {
        Kinematics k;
        setup_kinematics(110, 105, 75, 190, k);
        float x, y, z, a;
        kinematics_forward(0, 90, 45, -90, k, x, y, z, a);   // alpha = -45，theta3 恰为 -90
        int ret = kinematics_analysis(x, y, z, a, k);
        bool ok = (ret == 7);
        printf("[%s] %-16s ret=%d (expect 7, 已知浮点边界问题)\n",
               ok ? "PASS" : "FAIL", "boundary-wrist", ret);
        ok ? g_pass++ : g_fail++;
    }

    printf("=== 结果: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
