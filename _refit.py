"""临时：按实测黑板 340×255mm、基座原点 (170,340)、抓取高度 +5mm 重新换算并重拟合 A/T。"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from workspace_mapping import calculate_mapping, pixel_to_workspace_mm
from arm_kinematics import BaseTransform, workspace_to_base

# 旧静态标定角点与旧期望角点（12-15 标定）
OLD_CORNERS_PX = np.array(
    [[92.4, 22.5], [566.5, 21.1], [630.7, 394.6], [36.3, 390.6]], dtype=np.float64
)
NEW_EXPECTED_MM = np.array(
    [[340.0, 255.0], [0.0, 255.0], [0.0, 0.0], [340.0, 0.0]], dtype=np.float32
)
M_NEW = calculate_mapping(OLD_CORNERS_PX, NEW_EXPECTED_MM)
print("NEW_MATRIX=\n", repr(M_NEW))
print("校验: 把旧角点代入新矩阵 ->")
print(np.round(pixel_to_workspace_mm(M_NEW, OLD_CORNERS_PX.astype(np.float32)), 2))

ZT = 30.0 + 5.0  # 新抓取高度：方块顶 30mm + 抬高后 5mm = 35mm
NEW_BASE = BaseTransform(170.0, 340.0, 112.1)

PADS = {
    ("cal2d", "red"): (404.2, 169.2),
    ("cal2d", "yellow"): (154.6, 161.3),
    ("cal2d_affine", "red"): (450.5, 232.9),
    ("cal2d_affine", "blue"): (193.8, 72.5),
    ("cal2d_affine", "green"): (392.9, 99.6),
    ("cal2d_affine", "yellow"): (245.8, 235.9),
    ("cal2d_check", "red"): (428.5, 192.3),
    ("cal2d_check", "blue"): (232.5, 66.0),
    ("cal2d_check", "green"): (414.25, 62.5),
    ("cal2d_check", "yellow"): (231.5, 200.0),
}
PADS_D3 = {
    "red": (341.5, 174.0),
    "green": (313.5, 109.9),
    "yellow": (374.85, 234.85),
    "blue": (278.05, 49.1),
}

cmd_list, act_list, names = [], [], []
for tag in ("cal2d", "cal2d_affine", "cal2d_check"):
    for rec in json.loads((ROOT / "outputs" / f"{tag}.json").read_text(encoding="utf-8")):
        key = (tag, rec["color"])
        if key not in PADS:
            continue
        px = PADS[key]
        xmm, ymm = pixel_to_workspace_mm(M_NEW, np.array([px], dtype=np.float32))[0]
        bx, by, _ = workspace_to_base(NEW_BASE, float(xmm), float(ymm), ZT)
        cmd_list.append(rec["cmd_base_cm"][:2])
        act_list.append([bx, by])
        names.append(f"{tag}_{rec['color']}")

# 旧竖排 diag3 样本：cmd 为当时用旧标定算出的下发值
OLD_A = ((1.55249888, -0.16582648), (0.35413629, 1.07157015))
OLD_T = (17.14284639, 2.55126497)


def old_command_xy(x_cm, y_cm):
    a00, a01 = OLD_A[0]
    a10, a11 = OLD_A[1]
    det = a00 * a11 - a01 * a10
    dx = x_cm - OLD_T[0]
    dy = y_cm - OLD_T[1]
    return ((a11 * dx - a01 * dy) / det, (-a10 * dx + a00 * dy) / det)


D3_BOARD_MM = {
    "red": (171.7, 133.2),
    "green": (173.4, 186.3),
    "yellow": (168.3, 80.3),
    "blue": (175.1, 236.5),
}
# 这些板坐标是旧口径(340×260/原点170,350)下检测的；先按旧口径转基座再算命令
OLD_BASE = BaseTransform(170.0, 350.0, 112.1)
for color, (bx_mm, by_mm) in D3_BOARD_MM.items():
    xd, yd, _ = workspace_to_base(OLD_BASE, bx_mm, by_mm, 20.0)
    cx, cy = old_command_xy(xd, yd)
    px = PADS_D3[color]
    xmm, ymm = pixel_to_workspace_mm(M_NEW, np.array([px], dtype=np.float32))[0]
    bx, by, _ = workspace_to_base(NEW_BASE, float(xmm), float(ymm), ZT)
    cmd_list.append([cx, cy])
    act_list.append([bx, by])
    names.append(f"diag3_{color}")

cmd = np.array(cmd_list, dtype=float)
act = np.array(act_list, dtype=float)
X = np.hstack([cmd, np.ones((len(cmd), 1))])
sol, *_ = np.linalg.lstsq(X, act, rcond=None)
A = sol[:2].T
T = sol[2]
res = act - (cmd @ A.T + T)
print("\n新 A =", repr(A.tolist()))
print("新 T =", repr(T.tolist()))
for n, r in zip(names, res):
    print(f"  {n:22s} 残差=({r[0]:+5.2f},{r[1]:+5.2f}) cm")
print("RMS =", round(float(np.sqrt(np.mean(np.sum(res**2, axis=1)))), 3), "cm")
det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
print("det(A) =", round(float(det), 4))
