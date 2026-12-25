# 机械臂视觉抓取项目进度

## 项目概览

- 创建日期：2026-11-05；最近更新：2026-12-17。
- 项目目标：固定摄像头识别桌面四色方块 → 换算工作板毫米坐标 → 逆运动学 →
  COM6 串口直控舵机 → 抓取并放回。
- 当前进度：R0–R2 及逆运动学、四色自动抓取已实测通过；下一步按 2026-12-17
  计划做 Agent 工具层封装。
- 历史计划（已废弃）：早期 R0–R6 与 Python→C++（TCP JSON）→STM32 三层方案已放弃，
  现由 Python 经 COM6 直接控制舵机（`#IDP位置T时间!`）。

## 阶段执行记录

### R0 基线确认

- 已测试 6 项：5 项通过，摄像头项因自动环境无设备而跳过；
  用户已现场确认摄像头、显示窗口和 YOLO 推理可工作。
- 工作平面换算通过，标定误差 3.27 毫米。
- 性能：GPU 模型加载约 1.275 秒，首次推理约 851 毫秒，
  第二次推理约 14.74 毫秒，后处理约 1.74 毫秒。
- 已验证的模块：`src/yolo_errors.py`、`src/yolo_detection.py`、
  `src/yolo_adapter.py`（`(1, 116, 8400)` 与 `(1, 32, 160, 160)`）、
  `src/yolo_postprocess.py`、`src/workspace_mapping.py`、
  `src/workspace_calibration.py`。
- 通用 YOLO 模型在置信度 0.05 下存在误检；该阈值只是临时观察值。

### R1 四色视觉识别

- 新增 `src/color_detection.py`：`detect_color_targets` 返回四色目标
  （颜色、像素中心、像素框、区域面积），`select_priority_target` 按优先级选一个。
- 范围限定：不转换毫米坐标、不输出 JSON、不控制机械臂；本阶段未改 `main.py`。
- 测试曾在两张现场图上执行，6 项全部通过，测试文件随后由用户删除。

### R2 视觉并行流水线

- YOLO 与颜色识别各用一个固定单线程执行器并行处理同一帧，带同帧校验、
  统一目标结构、颜色优先去重（IoU 0.5）、板内过滤和优先级选择。
- 第一版只有颜色目标可触发抓取，YOLO 仅作辅助检测；目标 `Z` 暂定 `30 mm`。
- 实现文件：`src/vision_pipeline.py`、`src/shared_memory_output.py`，
  并在 `src/main.py` 接入流水线与发布。
- 自动测试 10 项全部通过，覆盖双线程、同帧合并、优先级、YOLO-only 不触发抓取、
  无效记录和序号递增。
- 真实 GPU 模型 + `workspace_camera_raw.png` 集成验证：选中红色，
  读回坐标 `(218.27, 170.63, 30.00) mm`。
- 摄像头实时窗口验证延后，尚未由任何人确认。
- `src/shared_memory_output.py` 自 2026-12-14 起为历史实现，替换时机见“下一步”。

### R2-B 黑板范围动态确认

- 新增 `src/board_detection.py`：启动时主线程连读多帧，检测工作板最小外接旋转矩形，
  四角波动超阈值则拒绝启动；四角经 `pixel_to_workspace_mm` 转为毫米坐标。
- `main.py` 删除了覆盖全图的临时 `BOARD_CORNERS_MM`，改用动态确认结果；
  黑板确认完成后才加载 YOLO 并创建双检测线程。
- 现场图片检测尺寸 `439.49×335.49 mm`，与已知 `430×340 mm` 的误差在允许范围内。
- 接入真实 GPU 流水线后四色目标全部保留，仍选中红色，读回坐标同为
  `(218.27, 170.63, 30.00) mm`。
- 黑板检测 5 项测试 + 重建后的三个测试文件，全量 16 项测试通过。
- 同时统一了代码组织：公共接口在前，内部辅助实现在后。

### R3 C++ 坐标与逆运动学

- 已实现并实跑通过：
  - `cpp/kinematics.hpp`、`cpp/kinematics.cpp`、`cpp/test_kinematics.cpp`，
    另有手工编译产物 `test_kinematics.exe`。
  - 算法参考出厂固件 `z_kinematics.c` 的几何法 4 自由度解法。
  - `setup_kinematics` 初始化连杆；`kinematics_analysis` 逆解输出 4 个舵机角度和 PWM；
    `kinematics_forward` 正解为闭环测试补写（出厂代码没有）。
- 错误码：1 目标过低、2 超出臂展、3/5 几何无解、4 肘超限、6 肩超限、7 腕超限。
- 2026-12-14 实跑 `test_kinematics.exe`（`L0=110 L1=105 L2=75 L3=190`）：
  7 项通过、0 项失败（4 项正解→逆解往返，3 项错误码 `2`/`1`/`7`）。
- 已记录的出厂代码缺陷：
  - `theta3` 恰为 `-90` 时无浮点裕量，合法边界被误判超限（测试已复现）。
  - 底座用 `atan(x / y)` 而非 `atan2`，`y <= 0` 时存在除零和象限错误。
- 待确认：四个连杆值之和为 480，与实物 `438 mm` 尺度不符；因正逆解都对输入
  坐标乘 10，角度闭环不受影响，但“超出臂展”的实际边界可能相差 10 倍。
- 2026-12-15 用户决定：连杆尺寸继续按官方数据（`110/105/75/190`），不改成实测值；
  用户实测肩高 8 cm 与官方 `L0=110` 不一致，暂按官方数据，待真机确认。
- 基座位置：用户给出 X=17 cm、Y=-9 cm；该值按旧约定（画面左上角为原点）读，
  换成 180° 新约定后为 `(170, 350) mm`（X=17 cm、Y=35 cm），待用户确认是哪种约定。
- 基座正前方方向 θ 需等机械臂通电连接后确认，当前不猜测，保持参数化处理。
- 新增 `cpp/workspace_transform.hpp`、`cpp/workspace_transform.cpp`、
  `cpp/test_workspace_transform.cpp`：黑板坐标(mm) → 基座坐标(cm)，
  公式 `p_B = R(-θ)·(p_W - origin)`，origin/θ 作为参数，无默认测量值。
  实跑 `test_workspace_transform.exe` 8 项全部通过。
- 尚未实现：把 origin/θ 填成实测值并接入串口链路、关节限位、舵机 PWM 映射校验。
- 仍缺的输入：六轴方向与零位、连杆与工具中心偏移、基座朝向 θ、关节角度范围与
  舵机位置映射、抓取末端姿态要求。
- 本机实际可用 `g++ 16.2.0`（WinGet mingw64）和 `cmake`，临时编译命令：
  `g++ -std=c++17 -Wall -Wextra cpp/workspace_transform.cpp cpp/test_workspace_transform.cpp -o cpp/test_workspace_transform.exe`
  （尚未建立 CMake 工程）。

### 2026-12-16 Python 直控机械臂（逆解 + 串口 JSON）

- 把 `cpp/workspace_transform.cpp` 与 `cpp/kinematics.cpp` 移植为 Python：
  - 新增 `src/arm_kinematics.py`：`workspace_to_base`（黑板 mm → 基座 cm）、
    `inverse_kinematics`（返回 `IkResult`，错误码与 C++ 一致）、
    `forward_kinematics`、`build_move_command`、`format_command_line`；
    连杆默认 `110/105/75/190` cm，夹爪俯仰角默认 `-45°`；
    `BASE_TRANSFORM` 原点 `(170, 350) mm`，`theta` 暂用 0（待接机械臂实测）。
  - 新增 `src/arm_serial.py`：`ArmSerialLink` 按接口 B 走串口 115200 按行 JSON，
    校验应答 `ack == seq` 且 `status == "ok"`，超时/非法/拒绝均抛 `ArmSerialError`。
  - 新增 `src/arm_commander.py`：`ArmCommander` 把视觉目标 → 基座坐标 → 逆解 →
    串口 move 命令，默认限频 0.5 s。
  - `src/main.py` 接入：启动时打开 `ARM_SERIAL_PORT="COM5"`，失败打印
    `ARM_SERIAL=UNAVAILABLE` 并继续视觉；每帧有目标时发命令，逆解失败打印
    `ARM_IK_ERROR`。已安装 pyserial 3.5。
- 接口 B 的 `j` 为 C++ 的 `servo_angle`（底座、肩-90°、肘、腕），与 `pwm` 一一对应。
- 冒烟测试新增“机械臂逆解”（FK→IK 4 组闭环最大误差 0.000°，错误码 1/2 与 C++ 一致）
  和“机械臂串口”（假串口校验 JSON 行与应答、异常应答报错、限频），共 13 项通过。
- 已知差异：C++ 的腕关节 `-90°` float32 浮点边界误判在 Python float64 下不复现。
- 注意：`theta` 实测前默认 0，板内目标可能因朝向相反逆解失败（`ARM_IK_ERROR`）；
  接上机械臂后需实测朝向并更新 `BASE_TRANSFORM`。
- 用户确认 Python 逆解可用后，已删除 `cpp/` 全部文件
  （kinematics / workspace_transform 源码、测试和 exe），C++ 逆解与坐标变换不再保留。
- 2026-12-16 删除 Python 与 C++ 的通信代码：删除 `src/json_output.py`（TCP JSON 发送）
  和 `src/shared_memory_output.py`（共享内存）；`src/main.py` 不再向 C++ 发布，
  只在有目标时经逆解直接通过串口发给机械臂。冒烟测试移除“JSON 输出”项，
  共 12 项全部通过。接口 A 协议段落仅作历史记录。
- 2026-12-16 实测机械臂串口：机械臂控制器是 CH340 的 `COM6`（`COM5` 是另一个 USB 串口）。
  固件不认 JSON，只认总线舵机原生命令 `#IDP位置T时间!`（控制器把收到的命令原样回显）。
  实测舵机 ID：000 底座、001 肩、002 肘、003 腕/钩爪（自下而上）。
- 2026-12-16 发送端改为原生命令：`arm_kinematics.build_native_commands` 生成 4 段
  `#000PxxxxTxxxx!`；`ArmSerialLink.send_command/send_commands` 逐段发送并等回显
  （一次连发 4 段会漏回显；打开串口后等 0.4 s 并清启动信息）；`arm_commander`
  改用逐段发送；`main.py` 的 `ARM_SERIAL_PORT` 改为 `COM6`。
  实测：`#000P2000T1000!` 底座明显转动约 90°；逐段 4 段发送 0.11 s 全部回显正常。
- 用户已删除 `src/test_r0_r2_smoke.py`，当前没有自动测试文件。
- 2026-12-16 实测修正与抓取流程：
  - 底座 PWM 方向实测与公式相反，`inverse_kinematics` 的底座 PWM 改为
    `1500 + 2000*角度/270`；`BASE_TRANSFORM.theta` 由 110.0 改为 112.1
    （底座 PWM 997 垂直正对工作区域，约 -67.9°）。
  - 新增 5 号舵机控制钩爪：PWM 越小张得越大，`1100` 大张、`1700` 合拢、
    `1800` 完全合拢；1–5 号可用 `#IDPRAD!` 回读，0 号无回读数据。
  - 重新打开 COM6 串口会重启控制器并把各舵机复位到约 1500；整套动作需在
    同一次串口会话内连续发送。
  - `src/arm_commander.py` 新增 `grab_and_place`：张开钩爪(1100) -> 垂直
    朝向工作区域复位(997/1500/1500/1500) -> 移动到目标 -> 合拢(1700) ->
    抬起(肩1450/肘2200) -> 默认朝向复位(全1500) -> 放低(肩1615/肘2376/
    腕1150) -> 张开钩爪(1100)。
  - `src/main.py` 改为按 `g` 键触发一次完整抓取流程（原每帧自动 publish
    已移除）；假串口验证命令序列 20 段正确。真机夹取高度/位置仍偏高偏左，
    红块会被碰动但未被夹起，抓取点需继续校正。
  - `src/main.py` 增加自动抓取：检测到目标即自动执行一次完整抓取，
    抓完后需画面无目标才允许下一次自动抓取；`g` 键仍可手动触发。
  - `src/board_detection.py` 的 `OPEN_KERNEL_SIZE` 由 `(31, 31)` 改为
    `(41, 41)`（现场夹具支脚变宽到约 37 px，31 的核切不断）。
  - 抓取精度补偿：`arm_commander` 增加 `GRASP_OFFSET_MM = (6.0, -33.0, -40.0)`
    （视觉坐标 → 实际抓取点）；实测红块在 `(100.7, 202.1) mm` 时补偿后逆解
    为 `(1139, 1335, 2410, 1500)`，合拢 1700 并抬起后红块被成功夹起。
    后续按用户要求抓取 Z 向上提 1.5 cm，补偿改为 `(6.0, -33.0, -25.0)`。
    俯仰角回退顺序改为先试 `-55°`，再 `-50° / -60° / -65°`。
  - `main.py` 启动前丢弃 15 帧预热摄像头，避免前几帧偏暗导致黑板确认失败。
  - 自动抓取改为按红、蓝、绿、黄依次连续抓取四个方块：记录已尝试的
    (颜色, X, Y)（30 mm 内视为同一目标），画面无颜色目标时清空记录；
    抓取后丢弃 8 帧积压旧帧。实测 100 秒内四块全部被抓离画面。
  - 机械臂串口改为在黑板确认前打开（控制器复位到垂直默认姿态，
    避免停在画面里遮挡黑板）；`board_detection` 的 `OPEN_KERNEL_SIZE`
    再改为 `(51, 51)`（夹具支脚宽到 44–47 px）。

### 2026-12-17 Agent 工具层封装计划（未实现）

- 目标：把"视觉检测 + 坐标换算"封装成工具，把"机械臂抓取"封装成 agent 工具，
  并让不同入口文件运行不同的 `main` 函数。
- 参考项目：`ai-agent-learning/project/paper-qa/agentic-rag`（ReAct 架构：
  `config.py` / `tools.py` / `agent.py` / `main.py`）。
- 计划文件结构（现有 16 个底层文件保持不变）：
  - `src/config.py`：集中配置（串口、摄像头、模型、阈值、LLM 提供商/密钥、
    迭代轮数、verbose、抓取前二次确认开关）。
  - `src/tool.py`：`RobotTools` 类（一次性初始化并复用摄像头/模型/串口资源）
    + `detect_targets`、`grab_and_place` 两个工具 + `get_tool_definitions()`。
  - `src/agent.py`：`VisionGraspAgent`（系统提示词、工具分发、ReAct 循环）。
  - `src/main_manual.py`：原 `main.py` 保留 `while` 循环与 `g`/`q` 按键，
    改为调用工具层。
  - `src/main_agent.py`：agent 入口，调用 `agent.run()`。
  - `requirements/requirements.txt` 补充 `openai`、`python-dotenv`。
- 安全规则：抓取前必须先检测；只抓板内目标；无目标停下报告；保留急停与资源释放逻辑。
  同一位置不重复抓由原 `main.py` 的 `_next_untried_target` 逻辑负责（工具层不再重复实现）。
- 其他：2026-12-17 已删除 `cpp/` 残留目录（`kinematics.cpp`、`kinematics.hpp`、
  `test_kinematics.cpp`、`test_kinematics.exe`）并去掉 `README.md` 的 `cpp/` 说明；
  `src/arm_kinematics.py` 注释中仍保留"从 cpp/ 移植"的说明。
- 实施进度：第一步 `src/config.py` 已完成并通过导入测试与环境变量覆盖测试
  （provider/串口/摄像头/阈值/verbose/confirm 覆盖均正确）；第二步 `src/tool.py`
  已完成，实现 `RobotTools`（detect_targets / grab_and_place，检测含颜色+YOLO，
  板内检查复用 `filter_locations_inside_board`、抓取前确认；已删除与 `main.py`
  重复的 30mm 去重）与 `get_tool_definitions()`（工具描述只写用途/时机，参数描述
  含示例）；新增离线测试 `src/test_tool.py`（假摄像头/假串口/假流水线），7 项全部
  通过（含 8 批 20 段原生命令校验）。
  第三步 `src/agent.py` 已完成，实现 `VisionGraspAgent`（系统提示词、工具分发、
  ReAct 循环、对话历史、轮数上限、错误兜底）；新增离线测试 `src/test_agent.py`
  （假 LLM 客户端 + 假工具），5 项全部通过（react_loop / history / unknown_tool /
  max_iterations / close）。
  第四步 `src/main_agent.py` 已完成，提供 `--query` 单条/交互模式与
  `--provider`/`--model`/`--verbose`/`--no-verbose`/`--no-confirm` 参数；
  新增离线测试 `src/test_main_agent.py`，3 项全部通过（build_parser /
  interactive_mode / eof_exit）。
  第四步后半 `src/main_manual.py` 已完成，保留原 `main.py` 的 while 循环与
  `g`/`q` 按键，循环内改用 `RobotTools.detect_targets()` / `grab_and_place()`；
  `tool.py` 补充 `discard_frames()` 用于抓取后丢弃旧帧；新增离线测试
  `src/test_main_manual.py`，3 项全部通过（next_untried_target / to_draw_locations /
  main_loop）。旧 `src/main.py` 暂保留，待确认真机可用后决定删除/替换。
- 状态：计划四步全部实现并通过离线测试；待真机低速联调与旧 main.py 清理。

### 2026-12-18 二维标定重拟合（蓝/黄抓偏问题）

- 问题：旧 `BASE_CALIBRATION_A/T` 吸附于竖排四点（共线）拟合，误差在列两端放大：
  实测蓝块偏移约 30 mm、黄块约（+26,-16）mm，红/绿约 1 cm 内。
- 测量：新增临时脚本 `src/_diag_2d.py`（`--affine` 与正式流程一致、`--prefix`
  区分轮次、默认不修仿射），把四块摆成任意 2×2 后拍 `outputs/cal2d_*` 与
  位移记录 json；三轮共 14 个 `(指令基座坐标 -> 夹爪实际落点)` 样本。
- 拟合：对 10 个样本最小二乘拟合新 `BASE_CALIBRATION_A`（[[1.25858432,-0.09582352],
  [0.02626354,1.22401830]]）、`T=(10.20585793,-6.63285444)` cm，已写入
  `src/arm_commander.py`；残差 RMS 由旧标定 1.89 cm 降到 0.63 cm。
- 复测（`outputs/cal2d_check_*`，与运行时像素同口径）：夹爪中心与色块中心偏差
  红 2.5 mm、绿 4.7 mm、黄 2.5 mm、蓝约 13 mm（其中 ~7 mm 来自蓝块颜色质心
  偏向亮顶面，蓝块位置还触发了俯仰角 -55° 回退分支）。
- 已知：运行时由 `board_detection` 现算的像素→毫米矩阵与静态
  `PIXEL_TO_WORKSPACE_MATRIX` 有约 1 cm 差（黑塑料皮位置/检测角点差异），
  标定以运行时口径为准。


## 坐标与定位约定

- 相机坐标、工作平面坐标和机械臂基座坐标必须分别命名，不能混用。
- 工作板坐标系（2026-12-15 起，摄像头画面相对物理方向转 180°）：
  原点在画面右下角，X 轴沿 34 cm 边向画面左，Y 轴沿 25.5 cm 边向画面上；
  因此画面左上角是 `(340, 255)`、右上角是 `(0, 255)`、左下角是 `(340, 0)`。
- 第一版通过标定点建立“图片像素 → 工作平面坐标”映射，
  用颜色区域中心作为抓取点近似值。
- 颜色中心只表示目标与已知工作平面的对应点，不代表方块的真实三维质心。
- 单目视觉只能可靠定位已知工作平面上的点；需要真实三维位置时，
  再引入高度约束、深度相机或双目方案。

## 已确认条件

- 目标：红色、蓝色、黄色、绿色木质方块，边长约 3 厘米，
  多目标时按红色 → 蓝色 → 绿色 → 黄色选择。
- 背景：黑色薄板，固定平整（2026-12-15 更换为黑色塑料，2026-12-19 实测为
  `340×255 mm`，原为 `430×340 mm`）；物理桌面为黄色，不能直接作背景。
- 摄像头：`DS-UVC-E12`，固定安装（2026-12-15 调整为距平面约 30 cm、
  斜角 tan≈0.3，即约 16.7°；原为上方约 0.62 米垂直向下）；
  测试图 `assets/samples/test.png`，历史分辨率 `2796×1568`。
- 精度目标：第一版定位误差不超过 1 厘米。
- 机械臂：`Jiobt1`，`260×170×438 mm`，`1.24 kg`；6 个舵机
  `ZP15S×2`、`ZP15D×3`、`ZP25D×1`；控制器支持 STM32；供电 `8.4V 3A`。
- 总线舵机：`115200` 波特率，命令格式 `#IDP位置T时间!`，位置范围 `0500–2500`，
  默认 ID `000`，广播 ID `255`；须先逐个改为唯一 ID 再并入同一总线；
  支持角度、电压、温度回读，说明书为根目录 `1、总线舵机介绍-V1.0.pdf`。
- 验收：第一版建议 10 次至少成功 8 次，最终标准待真机联调确认。

## 实施原则与测试规则

- 现有代码先做回归验证，不因路线调整而直接重写。
- 每轮只处理一个小任务，每次最多修改一个文件。
- 涉及代码时，修改前先向用户展示位置和内容并等待确认。
- 逆运动学必须参数化，禁止硬编码未经确认的机械臂尺寸。
- 关节限位、工作空间检查和通信超时必须同时存在。
- 通信协议和测试数据先于真实硬件联调。
- 每个实现任务必须有对应测试代码，由用户运行和验收。
- 测试代码放在源目录，测试结果图片放在 `outputs`。
- 测试通过后保留还是删除临时测试代码，由用户决定。
- 未实际运行的测试不能写成“已测试”；完成一个小任务后必须在本文档记录结果。

## 当前限制

- 摄像头内参未标定；机械臂可达区域未测量；机械臂未通电、接线和运动测试。
- 每个舵机对应的关节、旋转方向、角度限位和接线顺序仍需说明书确认；
  实际舵机 ID、关节对应关系和 KPZ32 与电脑的通信方式未确认。
- 单目视觉只能定位已知工作平面上的点；当前矩阵由黑板四角得到（板平面），
  方块顶面高 30 mm，斜视下顶面中心视差估算约 10 mm（画面中心），
  尚未用卷尺做独立抽检；若偏差明显需改为顶面 4 点标定。
- 当前通用 YOLO 不识别项目要求的四种颜色方块，置信度 0.05 会产生误检，
  最终需调整或替换。
- `requirements/requirements.txt` 未列出实际使用的 OpenVINO 依赖。
- 历史测试文件已不存在：`src/test_p1_3_regression.py`、`src/test_r0_baseline.py`、
  `src/test_board_detection.py`、`src/test_vision_pipeline.py`、
  `src/test_shared_memory_output.py`；现已由临时冒烟测试
  `src/test_r0_r2_smoke.py`（11 项）覆盖主要链路，细粒度用例仍未恢复。
- 通信：Python 与 C++ 的通信代码（`src/json_output.py`、`src/shared_memory_output.py`）
  已删除；Python 现在只通过串口（COM6）向机械臂控制器发送总线舵机原生命令
  `#IDP位置T时间!`（`src/arm_serial.py`、`src/arm_commander.py`）。
- `assets/` 中的模型与图片体积较大，仍不进版本控制。

## 下一步

1. 实现 Agent 工具层封装计划（见 2026-12-17 记录）：`config.py` → `tool.py` →
   `agent.py` → `main_manual.py` / `main_agent.py`，并补对应测试。
2. 用卷尺抽检方块坐标；若顶面 30 mm 视差明显，改为顶面 4 点标定。

## 决策记录

只记录路线级决策；执行结果和测试数据写在上面的阶段执行记录中。

- 2026-11-05：废弃原 `P1.x` 路线，改为端到端阶段计划。
- 2026-11-05：确认四色约 3 厘米方块、摄像头高约 0.62 米、定位误差不超过 1 厘米。
- 2026-11-05：确认用黑色薄板替代黄色桌面作为识别背景。
- 2026-11-05：记录摄像头型号、样例图和 `Jiobt1` 机械臂与舵机参数。
- 2026-11-05：记录舵机 `115200` 波特率、命令格式和默认 ID。
- 2026-11-07：删除旧 M0–M7 计划，改用 R0–R6 阶段。
- 2026-11-07：确认 Python 视觉 + C++ 控制的两进程运行方式。
- 2026-11-10：确认三层架构：Python 视觉、电脑端 C++ 计算控制、STM32 固件。
- 2026-11-10：确认 R1 实现流程与接口；确认 R2 颜色优先、`Z=30 mm`。
- 2026-11-11：按“公共接口在前”的统一代码组织要求调整模块结构。
- 2026-12-14：废弃共享内存，Python↔C++ 与 C++↔STM32 两段链路统一改用 JSON 文本。
- 2026-12-15：黑板改为 340×260 mm、摄像头改为距平面 30 cm 斜角 tan=0.3，
  据此重标定；黑板检测改为 Otsu 自适应掩码 + 真实四边形角点。
- 2026-12-17：确定按 agentic-rag 的 ReAct 架构封装工具层与 agent；现有底层文件
  不动，新增工具/agent/入口与配置；实现尚未开始。
- 2026-12-19：黑板卷尺实测 340×255 mm（原按 340×260 mm），按四角像素重拟合
  静态矩阵，并同步更新期望角点与尺寸常量。
