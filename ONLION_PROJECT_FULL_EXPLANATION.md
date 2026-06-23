# Onlion 在线 SLAM 项目完整说明

本文档说明 `/home/zyf/imu/onlion/` 迁移包的完整项目逻辑：它为什么这样设计、每个目录放什么、运行时数据如何按真实时间流动、四条并行处理线如何协作、后端如何维护 NetworkX 语义地图、如何生成 QA DSG、HTML 与 RRD，以及迁移到 Jetson 时需要注意什么。本文只讲项目本身和必要工程细节，不写无关背景。

## 1. 项目的核心目标

这个项目要解决的问题不是“离线处理一批文件”，而是把原来的离线语义建图流程改造成接近真实机器人在线运行的系统。真实机器人不会一次性把所有图片、深度、雷达和轨迹都交给后端。真实机器人只有不断到来的传感器流：相机图像、深度、激光雷达、时间戳、位姿估计。在线系统必须按时间顺序消费这些数据，每到一个时间点，只能使用这个时间点之前已经产生的信息。

因此，项目的第一性原理是：

1. 只有传感器接入层可以接触原始数据集或真实设备。
2. 后面的算法不能直接扫数据集，不能提前读取未来帧。
3. 所有算法之间只传事件包，事件包带时间戳、必要资源路径和已经计算出的结果。
4. cuVSLAM 位姿线可以高频运行，因为位姿需要比语义处理更密。
5. YOLO/SAM/Object3D 和 TopoSLAM 线默认按 1Hz 处理完整语义帧，避免 Jetson 上负载过高。
6. 后端只在收到同一个语义帧的对象结果和拓扑结果之后才融合。
7. 中间过程只保存后续生成 HTML、RRD、QA 所必需的资源，不在每一帧生成沉重可视化。
8. 最终结束时统一生成完整 HTML、RRD、QA DSG 和统计文件。

离线版可以先算完所有中间文件再统一读取；在线版不能这样。在线版的正确性来自时间顺序、资源边界和状态维护。只要后续模块绕过传感器接入层直接读原始数据集，就会破坏在线假设，也容易造成位姿和图片错配，最终表现为物体全局位置混乱。

## 2. 迁移包的总体目录

`/home/zyf/imu/onlion/` 是复制出来的迁移包，不是把原工程移动过来。它应该在新设备上作为一个独立包运行，不能依赖原机器的 `/home/zyf/Public/slam` 或 `/home/zyf/online_slam`。

主要目录如下：

```text
/home/zyf/imu/onlion/
├── README.md
├── configs/
├── docs/
├── models/
├── online_slam/
├── reference/
├── scripts/
└── slam_core/
```

`README.md` 是入口说明，给出快速运行方式。

`configs/` 保存迁移配置。`sensor_topics.yaml` 描述真实传感器接入时的字段约定；`jetson_default.yaml` 保存 Jetson 推荐默认配置。

`docs/` 保存已有迁移文档，包括 Jetson 部署、在线架构、传感器输入约定和常见问题。本文档比这些文档更完整，重点解释内部逻辑。

`models/` 是模型权重备份。实际运行默认使用 `slam_core/models/` 下的权重。保留 `models/` 是为了迁移时容易检查文件完整性。

`online_slam/` 是在线运行时代码。最重要文件是 `online_slam/online_slam_runtime/parallel_runtime.py`，它负责启动多进程运行、建立队列、加载模型、分发事件、融合结果和生成输出。

`reference/` 保存验证材料，例如 test7 的成功运行摘要、源工程依赖记录、校验文件和已验证命令。迁移后可以用这些文件判断结果是否接近原机器。

`scripts/` 保存脚本。`check_env.sh` 用于检查 Python 包、CUDA、模型文件和 Ollama；`install_jetson_env.sh` 用于安装基础依赖；`setup_ollama_gemma4.sh` 用于准备语言模型；`run_dataset_replay_test.sh` 用于 replay 测试。

`slam_core/` 保存运行必须的 SLAM 核心代码、第三方代码、模型权重和可视化工具。迁移包内的在线程序通过 `ONLION_SLAM_ROOT` 指向这个目录。

## 3. 为什么必须有输入边界

在线 SLAM 最容易出错的地方是“把离线数据处理习惯带进在线系统”。离线处理时，代码可以提前读取所有图片和轨迹，按文件名排序，然后慢慢处理。在线系统不能这样，因为真实机器人没有未来帧。

本项目使用 `DatasetReplaySource` 模拟真实传感器边界。它的职责是把数据集转换成按时间排序的事件流，并把每个事件需要的资源按需放入 `output/replay_cache`。后续模块消费的是 replay cache 中的运行时资源，而不是原始数据集目录。

这个边界的意义有三点：

1. 防止后续算法偷看未来。对象线、拓扑线、后端线只能看到当前事件包给出的资源。
2. 保证时间顺序。事件按纳秒时间戳排序，pose、RGB、depth、LiDAR 需要匹配同一时刻或最近时刻。
3. 模拟真实部署。未来接真实相机和雷达时，只需要替换输入层，后面的 YOLO/SAM、TopoSLAM、NetworkX 后端不用知道数据来自文件还是设备。

如果后续算法直接读取 `/home/zyf/Desktop/dataset_test7/` 这样的原始数据集，就不是在线系统。它会绕过时间同步，可能拿错深度或拿错位姿，导致 3D box 位置错乱。之前物体位置全乱，本质上就是这类问题：图片、深度和 pose 的时间关系没有被严格维护。

## 4. 运行入口

在线算法的主入口是：

```bash
python -m online_slam_runtime run-online ...
```

迁移包提供的封装脚本是：

```bash
/home/zyf/imu/onlion/online_slam/scripts/run_online_gpu_resident.sh
```

这个脚本会做几件事：

1. 计算包根目录和 `ONLION_SLAM_ROOT`。
2. 设置 `PYTHONPATH`，让 Python 能找到 `online_slam_runtime`、`semantic_topomap`、`nav_tools`、`object3d_engine`、`OpenPlaceRecognition` 和 cuVSLAM Python binding。
3. 设置 `CUDA_VISIBLE_DEVICES=${GPU_ID}`。注意脚本内部参数仍然使用 `cuda:0`，因为被 `CUDA_VISIBLE_DEVICES` 映射后，进程只看到指定 GPU。
4. 设置默认参数：`SEMANTIC_FRAME_HZ=1.0`、`QUEUE_SIZE=64`、`TOPOLOGY_MIN_WAYPOINTS=5`。
5. 开启拓扑语义层级：`--enable-topology-hierarchy` 与 `--async-topology-hierarchy`。
6. 指定 YOLO、SAM、OPR 模型路径。
7. 指定最终 RRD 输出路径。

典型运行命令是：

```bash
cd /home/zyf/imu/onlion
DATASET=/path/to/dataset \
PREPARED_DIR=/path/to/prepared \
CUVSLAM_DIR=/path/to/cuvslam \
GPU_ID=0 \
SEMANTIC_FRAME_HZ=1.0 \
./online_slam/scripts/run_online_gpu_resident.sh
```

如果只想短测：

```bash
MAX_FRAMES=80 DATASET=/path/to/dataset PREPARED_DIR=/path/to/prepared CUVSLAM_DIR=/path/to/cuvslam \
  ./online_slam/scripts/run_online_gpu_resident.sh
```

如果要跳过真实时间等待，可以设置：

```bash
NO_SLEEP=1
```

但完整在线逻辑验证时，不建议长期依赖 `NO_SLEEP=1`，因为它不能反映真实传感器节奏。

## 5. 主程序的启动顺序

`parallel_runtime.py` 的 `run_online(args)` 是主函数。它先解析命令行参数，然后构建 `DatasetReplaySource`。注意这里虽然会得到一个事件列表，但事件列表的意义是 replay 调度表，不是把所有资源全部交给后端。真正图片、深度和雷达资源会在传感器 producer 发出语义帧时按需 materialize。

启动顺序如下：

1. 解析 `--dataset`、`--output`、`--prepared-dir`、`--cuvslam-dir` 等路径。
2. 建立 `output_dir` 和 `output_dir/replay_cache`。
3. 根据 `--semantic-frame-hz` 推导 `semantic_frame_stride`。当前默认源数据按 2Hz 理解，目标 1Hz 时 stride 为 2。
4. 构造 `OnlineRuntimeConfig`，其中保存设备、模型路径、阈值、OPR 配置、cuVSLAM 路径等。
5. 建立 multiprocessing context，使用 `spawn` 启动进程，避免 GPU 模型在 fork 后出现 CUDA 状态问题。
6. 建立 `Manager().dict()` 作为 pose cache 和 topology cache 的跨进程共享存储。
7. 建立四个服务进程：后端、pose、toposlam、object。
8. 等待四个服务进程全部 ready。这个阶段会加载模型，例如 YOLO、SAM、OPR。
9. 如果服务进程都 ready，才启动 sensor replay 进程。
10. sensor replay 按时间顺序发事件。
11. 各 worker 处理事件并把 packet 发给后端。
12. 后端融合、维护图、写中间 JSON。
13. 所有事件结束后，后端做最终后处理和最终导出。
14. 主进程写 `online_run_summary.json`。

这个顺序很关键。模型在 sensor replay 开始前加载，是为了避免第一批真实传感器事件到来时才加载模型，导致长时间阻塞和队列堆积。

## 6. 在线系统的并行结构

系统实际有五个运行角色，但通常讲“四线并行”时把传感器 replay 视为输入层。

输入层：

```text
line0_sensor_replay
```

四条处理线：

```text
line1_cuvslam_pose
line2_yolo_sam_object
line3_toposlam
line4_graph_backend
```

每条线是一个独立进程。代码中有 `PoseWorker`、`ObjectWorker`、`TopoWorker`、`OnlineGraphBackend` 这些类，它们本身继承自 `threading.Thread`，但在多进程版本里会被放到独立进程中调用 `worker.run()`。所以当前运行形态不是单进程多线程，而是多进程为主；后端内部还有一个异步线程用于拓扑语义层级的 LLM caption cache warmup。

队列关系如下：

```text
DatasetReplaySource
        |
        v
SensorProducer
  |        |          |             |
  v        v          v             v
pose_q  object_q    topo_q      backend_q(sensor_frame)
  |        |          |             |
  v        v          v             |
Pose    Object     Topo             |
Worker  Worker     Worker           |
  |        |          |             |
  +--------+----------+-------------+
                  |
                  v
           Graph Backend
```

pose worker 会把 pose 写入共享 pose cache。object worker 和 topo worker 会按时间戳取最近 pose。topo worker 会把 topology 写入 topology cache，object worker 在构建 Object3D payload 时会读取对应 topology，给对象观测绑定当前拓扑节点标签。

后端不是收到一个 packet 就立即写入最终图。后端会按 `sequence_index` 暂存 packet，只有同一个语义帧同时具备 `sensor`、`objects`、`topo` 三部分时，才调用 `_fuse_one()` 融合。

## 7. 时间频率设计

当前语义主线默认 1Hz。原因不是理论上 2Hz 做不到，而是在线系统要在 Jetson 或其他边缘设备上稳定运行。YOLO、SAM、Object3D、OPR、NetworkX、LLM 语义层级都消耗计算资源。若强行 2Hz，某些帧可能排队过久，最终表现为延迟、丢帧或同步错误。

当前策略是：

1. cuVSLAM 位姿线可以高频处理 ZED/SVO/视频帧。
2. 对象线每 1 秒处理一次前视 RGB 和 depth。
3. TopoSLAM 线每 1 秒处理一次前后 RGB 和 LiDAR。
4. 后端每收到一个完整语义帧就融合一次。

在数据集 replay 中，源语义帧假设为 2Hz，`--semantic-frame-hz 1.0` 会转换成 stride 2，也就是每两帧取一帧。`online_run_summary.json` 中会记录：

```json
"semantic_frame_policy": {
  "source_frame_hz_assumption": 2.0,
  "target_hz": 1.0,
  "effective_hz": 1.0,
  "stride": 2,
  "high_rate_pose_stream": true
}
```

真实传感器接入时，原则相同：pose buffer 高频更新，语义处理按固定周期取最近一组完整传感器数据。

## 8. 数据集 replay 的真实在线边界

`online_slam_runtime/replay.py` 中的 `DatasetReplaySource` 负责数据集 replay。它读取数据集的 `sync/alignment.csv`、`sync/timeline.json`、`zed/zed_svo_index.csv`，并结合 `prepared_dir` 与 `cuvslam_dir` 生成事件。

它会产生两类核心事件：

1. `cuvslam_frame`
2. `sensor_frame`

`cuvslam_frame` 是高频位姿输入事件。它对应 ZED/SVO 中的帧，给 pose 线使用。事件中包含 `zed_image_timestamp_ns`、`jetson_timestamp_ns`、`recorded_frame_index`、`zed_frame_id` 等信息。若使用 `pose-mode=svo`，pose worker 可以按这些索引顺序驱动 cuVSLAM。

`sensor_frame` 是完整语义帧事件。它包含前视 RGB、后视 RGB、depth、LiDAR、同步信息和帧 ID。对象线和拓扑线只处理被语义 stride 选中的 `sensor_frame`。

资源字段一般形如：

```json
"assets": {
  "front_rgb": {"path": "...", "exists": true, "timestamp_ns": ...},
  "rear_rgb": {"path": "...", "exists": true, "timestamp_ns": ...},
  "depth": {"path": "...", "exists": true, "timestamp_ns": ...},
  "lidar_scan": {"path": "...", "exists": true, "timestamp_ns": ...}
}
```

当 `materialize_assets_on_demand=True` 时，事件一开始不把资源全部复制到 replay cache。只有 sensor producer 真正发出语义帧时，才通过 `_materialize_event_assets(event)` 把该帧需要的图片、深度、雷达复制到运行时 cache。这样后续算法看到的是在线过程中产生的运行时资源，不是原始数据集全量目录。

这也是 `output/replay_cache` 的正确含义：它不是给所有算法随便查的数据湖，而是传感器输入层在运行过程中保存出来的必要资源。后续算法只能消费事件包中的资源路径。

## 9. replay cache 中通常有什么

一次运行的 `output/replay_cache` 可能包含：

```text
replay_cache/
├── front_cam/
├── back_cam/
├── depth/
├── lidar/
├── pose_track.csv
├── track.csv
└── cuvslam/
    ├── trajectory.csv
    ├── final_landmarks.ply
    ├── replay_snapshots.json
    └── summary.json
```

`front_cam/`、`back_cam/`、`depth/`、`lidar/` 是 sensor producer 在运行过程中按语义帧保存的资源。

`pose_track.csv` 是 pose 线使用的运行时轨迹表。若 replay 使用已有 prepared track，它从 prepared track 复制得到。

`track.csv` 是给语义帧使用的运行时 track。它会追加 `sequence_index` 和 `semantic_frame_index`，使最终 RRD 和 QA 能对应在线语义帧。

`cuvslam/trajectory.csv` 是 cuVSLAM 轨迹。若使用已有 `CUVSLAM_DIR`，replay 层会复制必要文件到 cache；若使用 `pose-mode=svo`，pose worker 会在结束时写出运行时生成的 trajectory 和 landmarks。

`cuvslam/final_landmarks.ply` 是点云地图，用于最终 RRD 可视化。

`cuvslam/replay_snapshots.json` 是点云或轨迹快照摘要。

后端最终生成 RRD 时使用 `replay_cache` 作为 dataset root，避免回头读取原始数据集。

## 10. Pose 线：cuVSLAM 位姿维护

Pose 线由 `PoseWorker` 驱动，provider 由 `_make_pose_provider()` 创建。当前支持三种 pose mode：

```text
track
trajectory
svo
```

`track` 模式使用 prepared `track.csv` 中的位姿。它根据事件时间戳找最近行，输出 position、rotation、pose_source、match_dt_ns 等字段。这个模式适合 replay 验证，因为离线 cuVSLAM 已经提前跑过。

`trajectory` 模式使用 `cuvslam_dir/trajectory.csv`。它适合已有 cuVSLAM 轨迹与点云文件的情况。

`svo` 模式直接打开 ZED SVO/SVO2 并运行 cuVSLAM。它用 `SvoCuVslamPoseProvider`，通过 ZED SDK 抓图，通过 cuVSLAM tracker 输出 pose。结束时会写：

```text
cuvslam/trajectory.csv
cuvslam/final_landmarks.ply
cuvslam/replay_snapshots.json
cuvslam/summary.json
```

Pose packet 的核心字段是：

```json
{
  "packet_type": "pose_packet",
  "source_line": "cuvslam_pose",
  "sequence_index": 0,
  "timestamp_ns": 0,
  "pose": {
    "position": [x, y, z],
    "rotation": [qw, qx, qy, qz],
    "pose_source": "...",
    "pose_match_timestamp_ns": 0,
    "match_dt_ns": 0
  }
}
```

Pose 线会把每个 pose 写入 `PoseCache`。`PoseCache` 按 sequence index 存，也按 timestamp 存，并保留 latest pose。对象线和拓扑线优先按时间戳取最近 pose。这个设计是为了解决高频 pose 和低频语义帧不同步的问题。

位姿线的第一性原理是：pose 不是后端每帧都必须消费的完整数据流，而是一种当前状态服务。后端只需要语义帧附近的 pose，cuVSLAM 自己维护高频状态和点云即可。

## 11. Pose 与物体位置的关系

Object3D 的全局位置由图像检测、深度、相机内参和当前 pose 共同决定。前视 RGB 给出物体在图像中的 2D 区域；depth 给出这些像素的深度；pose 把相机坐标下的点变换到世界坐标。

如果 pose 时间戳错了，物体位置一定会错。错误方式通常有三种：

1. 使用未来 pose：物体被投到机器人之后才到达的位置。
2. 使用过去 pose：物体被投到机器人之前所在的位置。
3. 使用错误帧索引：图片和深度可能对应另一个时刻，3D box 会整体漂移。

因此，在线系统中 `ObjectWorker` 不直接读轨迹文件，而是通过 `_wait_for_nearest_pose()` 从 pose cache 取当前 sensor event 最近的 pose。它会等 pose 线追上目标时间戳，避免对象线过早运行。

## 12. Object 线：YOLO、SAM 与 Object3D

Object 线由 `ObjectWorker` 和 `RealObjectObservationProvider` 实现。它的输入是一个 `sensor_frame` 事件、最近 pose 和当前 topology。

处理流程是：

1. 从事件中取 `front_rgb`。
2. 从事件中取 `depth`。
3. 从 pose cache 取最近 pose。
4. 从 topology cache 取当前 topology。
5. 用 YOLO 检测前视图像中的 2D 目标。
6. 用 SAM 对检测框生成 mask。
7. 用 depth 和 mask 提取目标点云。
8. 根据 pose 把点云变换到世界坐标。
9. 计算 3D bbox、中心点、尺寸、支持点数量等。
10. 输出 object observations。

Object provider 初始化时会加载 YOLO 权重和 SAM checkpoint。若设备为 CUDA，会把 YOLO 移到指定 GPU。SAM 由 `FrameSemanticPayloadBuilder` 内部创建。初始化结束后会执行 warmup：用 dummy 图跑一次 YOLO 和 SAM，目的是把模型常驻到 GPU，并提前触发 CUDA kernel 初始化。

YOLO 权重默认是：

```text
slam_core/models/yolo/best.pt
```

SAM 权重默认是：

```text
slam_core/models/sam/sam_vit_b_01ec64.pth
```

Object observation 的核心字段包括：

```json
{
  "class_name": "chair",
  "bbox": {"x1": 0, "y1": 0, "x2": 0, "y2": 0},
  "confidence": 0.8,
  "global_position": [x, y, z],
  "bbox_3d_center": [x, y, z],
  "bbox_3d_extent": [dx, dy, dz],
  "bbox_3d_corners": [[...]],
  "support_point_count": 0,
  "mask_area": 0,
  "object3d_track_id": "...",
  "source_image_path": "..."
}
```

对象线不直接写最终图。它只把当前帧的观测 packet 发给后端。后端会进一步做稳定对象维护、过滤和图更新。

## 13. Object3D 为什么需要真实深度

如果只有 RGB，YOLO 和 SAM 只能告诉我们“图像中哪里有物体”，不能可靠告诉我们“物体在世界坐标哪里”。真实 depth 是 Object3D 计算 3D box 的基础。

Depth 的作用是：

1. 给 mask 内像素提供相机坐标深度。
2. 从 2D mask 还原局部点云。
3. 估计物体中心和尺寸。
4. 结合 pose 变换到全局坐标。
5. 支持多帧物体关联和稳定过滤。

如果 test7 根目录缺少 depth，但 prepared/extracted 目录有 depth，`DatasetReplaySource._depth_path()` 会优先尝试 dataset depth，再尝试 prepared 旁边的 `extracted/front_depth`。这就是之前 test7 能跑通的原因：并不是原始根目录一定完整，而是 replay 输入层找到了运行所需深度。

真实部署时不应该依赖这种补救逻辑。真实设备必须提供前视 depth，或者提供能同步到前视 RGB 的深度来源。

## 14. Object 状态管理与过滤

在线对象观测不能一帧出现就直接写成稳定对象，因为 YOLO/SAM 可能误检，深度也可能局部噪声。后端用 `OnlineObjectStateManager` 维护对象轨迹。

它做几件事：

1. 按 `object3d_track_id` 收集多帧 observations。
2. 统计每个 track 的出现帧、最长连续出现次数、类别投票、中心位置、bbox 尺寸。
3. 用 `min_consecutive_frames` 过滤只出现一帧的临时对象。默认值是 2。
4. 用 provider 导出的 tracking summary 作为基础，如果没有则用在线状态自己总结。
5. 结束时执行 disappearance filter，判断某些对象是否在回访可见时消失。
6. 生成 `object3d_tracking_summary.json`。
7. 在构建 nav graph 前，用稳定对象过滤当前帧 detections。

这个过滤步骤很重要。前端 Object3D 输出的是 raw observations，后端图里应该放稳定对象。否则语义地图会被一帧误检污染，QA 也会把不存在的对象当成事实。

`object3d_tracking_summary.json` 主要包含：

```json
{
  "object_source": "online_object3d_state_manager",
  "processed_frames": 0,
  "raw_object_count": 0,
  "object_count": 0,
  "objects": [],
  "removed_objects": [],
  "postprocess": {
    "min_consecutive_frames": 2,
    "disappearance_filter_enabled": true
  }
}
```

`objects` 是最终保留对象。`removed_objects` 是被连续帧规则、重叠规则、运动规则或消失规则移除的对象。保留这些移除记录的意义是可追溯：后续如果用户问为什么少了某个检测，可以在 summary 中找到原因。

## 15. TopoSLAM 线：拓扑节点与途径点来源

TopoSLAM 线由 `TopoWorker` 和 `DescriptorTopoProvider` 实现。它的目标不是检测物体，而是判断机器人当前处于哪个拓扑区域，并维护 topology node 的切换。

输入是：

1. 前视 RGB。
2. 后视 RGB。
3. LiDAR 点云。
4. 最近 pose。

处理流程是：

1. 读取当前 sensor event 的 front image、rear image、lidar scan。
2. 用 OPR 模型提取多模态 place descriptor。
3. 把 descriptor 和当前估计位置送入 `Topomap` 与 `CurrentNode`。
4. 判断当前是否仍在已有节点，是否离开当前节点，是否需要创建新节点。
5. 输出 `class_node`，例如 `node_3`。

OPR 模型配置默认是：

```text
slam_core/models/opr/multi-image_lidar_late-fusion.yaml
```

OPR 权重默认是：

```text
slam_core/models/opr/multi-image_lidar_late-fusion_itlp-finetune.pth
```

Topo packet 的核心字段包括：

```json
{
  "packet_type": "topo_packet",
  "source_line": "toposlam",
  "sequence_index": 0,
  "timestamp_ns": 0,
  "topology": {
    "class_node": "node_3",
    "topology_source": "descriptor_toposlam",
    "topology_state": "online",
    "transition": "stay",
    "topomap_node_count": 0,
    "current_feature_count": 0
  }
}
```

TopoSLAM 的第一性原理是：拓扑节点不是单帧图片描述，它是机器人路径上连续观测形成的区域状态。单帧可以贡献 descriptor，但稳定节点需要多个 waypoint 支撑。

## 16. waypoint 的意义

waypoint 是机器人轨迹上的保留点。不是每个语义帧都一定写成 waypoint。后端会根据距离、转向和拓扑变化采样 waypoint。

waypoint 的作用是：

1. 记录机器人走过的位置。
2. 连接相邻位置，形成可导航路径。
3. 作为对象观测的挂载点。
4. 作为 topology node 的子节点。
5. 给 HTML/RRD 可视化提供轨迹。
6. 给 QA 提供“某物在哪个路径点附近、属于哪个拓扑区域”的依据。

如果每帧都保留 waypoint，图会过密，视觉证据和 QA 索引会变大。如果保留太少，拓扑节点和路径结构会缺失。因此使用 `OnlineWaypointSampler` 做采样。

采样规则默认是：

```text
min_distance_m = 0.8
min_yaw_deg = 25.0
keep_topology_change = True
```

也就是说，满足下面任一条件就保留：

1. 第一帧。
2. 与上一个保留 waypoint 距离超过 0.8m。
3. 与上一个保留 waypoint 朝向变化超过 25 度。
4. 当前拓扑节点发生变化。

采样摘要会写入 `nav_graph_stats.json` 的 `waypoint_sampling` 字段，包含保留数量、移除数量、触发原因统计和保留帧索引。

## 17. topology 节点生命周期

拓扑节点有三个生命周期状态：

```text
tentative
stable
archived
```

`tentative` 表示这个拓扑节点还没有足够 waypoint 支撑，只是暂时出现。比如机器人短暂经过某个区域，TopoSLAM 产生一个 node，但只有 1 到 2 个 waypoint，这种节点可能不稳定。

`stable` 表示该拓扑节点的 waypoint 数达到阈值。当前在线运行默认阈值是 5，也就是 `--topology-min-waypoints 5`。

`archived` 表示最终剪枝时发现该拓扑节点 waypoint 数低于阈值，因此从最终 topology 层删除或归档。

关键规则是：删除 topology 时不删除 waypoint。之前出现过“拓扑过滤把 waypoint 也删了”的问题，后来修正为只删除或归档拓扑节点，保留 waypoint 轨迹。原因很简单：waypoint 是机器人真实走过的路径点，即使某个 topology 不稳定，路径历史也仍然是真的，不能因为上层分组不稳定就删除底层轨迹。

最终 topology pruning 记录会出现在 `nav_graph_stats.json`：

```json
"topology_pruning": {
  "enabled": true,
  "min_waypoints": 5,
  "archived_topology_ids": [],
  "removed_topology_count": 0,
  "removed_waypoint_count": 0,
  "removed_object_count": 0
}
```

这里 `removed_waypoint_count` 应该保持为 0，表示 topology 剪枝没有破坏轨迹。

## 18. 后端融合的基本逻辑

后端由 `OnlineGraphBackend` 实现。它从 backend queue 接收 packet。每个 packet 都带 `sequence_index`。后端按 `sequence_index` 建立 pending 表：

```text
pending[sequence_index]["sensor"]
pending[sequence_index]["objects"]
pending[sequence_index]["topo"]
```

当三者都存在时，后端调用 `_fuse_one(sequence_index, entry)`。融合顺序是：

1. 用 sensor、object packet、topo packet 构造统一 payload。
2. 记录 object visual candidates。
3. 记录 QA frame event。
4. 更新 object state。
5. 把 raw payload 保存到 `raw_payloads`。
6. 判断是否保留 waypoint。
7. 如果保留，用当前 object tracking snapshot 过滤 detections。
8. 把过滤后的 payload append 到 nav graph。
9. 保存 waypoint 图片证据。
10. 必要时触发异步拓扑语义层级 warmup。
11. 每隔 `flush_every` 写一次 live JSON 输出。

后端融合出的 payload 是连接前后端的统一数据结构。核心字段包括：

```json
{
  "timestamp": "...",
  "position": [x, y, z],
  "rotation": [qw, qx, qy, qz],
  "camera_view": {
    "frame": "front_camera_optical",
    "hfov_deg": 91.0,
    "vfov_deg": 65.0
  },
  "image_path": "...",
  "rear_image_path": "...",
  "depth_path": "...",
  "lidar_path": "...",
  "depth_source": "runtime_depth",
  "detections": [],
  "class_node": "node_3",
  "slam": {},
  "online": {}
}
```

这个 payload 既能被 NetworkX importer 使用，也能被 QA recorder 使用，还能被 visual evidence store 使用。

## 19. NetworkX 图的结构

在线后端使用 NetworkX 作为语义地图的存储媒介。图里主要有四类节点：

```text
topology
waypoint
object
semantic_region
```

`topology` 节点表示拓扑区域，例如 `topology:node_3`。它来自 TopoSLAM 的 `class_node`，包含 centroid、waypoint_count、lifecycle_state、stable_min_waypoints、语义 caption、所属 semantic region 等信息。

`waypoint` 节点表示机器人轨迹上的保留点，例如 `waypoint:42`。它包含 position、rotation、timestamp、image_path、topology_id、observation_count、sequence_index 等信息。

`object` 节点表示稳定物体，例如 `object:18`。它包含 class_name、object3d_track_id、global_position、bbox_3d_center、bbox_3d_extent、waypoint_count、visual evidence 等信息。

`semantic_region` 节点表示 LLM/聚类得到的上层语义区域，例如 `semantic_region:L2:1` 或 `semantic_region:L3:1`。L2 通常是局部功能区域，L3 是整体根区域。

主要边类型包括：

```text
topology -> waypoint
waypoint -> waypoint
waypoint -> object
semantic_region -> topology
semantic_region -> semantic_region
```

`topology -> waypoint` 表示一个 waypoint 属于某个拓扑节点。

`waypoint -> waypoint` 表示轨迹时间顺序。

`waypoint -> object` 表示这个 waypoint 观测到了某个稳定对象。

`semantic_region -> topology` 表示二级语义区域包含哪些 topology。

`semantic_region -> semantic_region` 表示根区域包含哪些二级区域。

NetworkX 原始图会写成：

```text
semantic_map/nav_graph.pkl
```

给人和 QA 使用的 JSON 摘要会写成：

```text
semantic_map/nav_graph_contents.json
```

图统计会写成：

```text
semantic_map/nav_graph_stats.json
```

## 20. 为什么用 NetworkX

在线地图需要同时表达拓扑、轨迹、对象和语义区域。这不是单纯点云，也不是单纯检测列表。NetworkX 的好处是：

1. 节点和边都能存属性。
2. 可以自然表达层级关系和观测关系。
3. 可以在内存中增量更新。
4. 可以导出 pickle 保留完整图。
5. 可以导出 JSON 给 HTML、RRD、QA 使用。
6. 后续如果要做路径搜索或对象导航，可以直接在图上操作。

它不是为最高性能图数据库设计的，但当前规模下足够。test7 参考结果是 198 个 waypoint、24 个 object、15 个 topology、4 个 semantic region，这种规模 NetworkX 完全可控。

## 21. live 输出与 final 输出

在线系统中间过程会写 live 输出，但不会中间生成 RRD 或 HTML。

中间 live 输出包括：

```text
semantic_map/nav_graph_contents.json
semantic_map/nav_graph_stats.json
semantic_map/object3d_tracking_summary.json
semantic_map/qa_dsg/live_dsg.json
semantic_map/qa_dsg/mapping_events.jsonl
semantic_map/visual_evidence/
```

这些文件用于观察运行状态、调试和为最终导出积累必要资源。

最终输出包括：

```text
semantic_map/nav_graph_visualization_3d.html
semantic_map/object3d_global_map.html
semantic_map/qa_dsg/final_dsg.json
semantic_map/qa_dsg/summary.json
rerun/semantic_topomap_replay.rrd
rerun/semantic_topomap_replay.summary.json
online_run_summary.json
```

为什么 RRD/HTML 只在最后生成？因为它们是重产物，包含完整轨迹、对象、拓扑、语义层级和点云。中间每几帧生成一次会浪费大量时间，也会干扰实时处理。中间只需要保存图片证据、图状态和事件记录，最后统一渲染即可。

## 22. VisualEvidenceStore 的作用

QA 和拓扑语义描述不能只依赖文字字段。用户问“这个多媒体设备是什么样子的”时，系统必须能找到该物体对应的图片或 crop，再调用模型描述。因此在线系统保存视觉证据。

`VisualEvidenceStore` 管理三类视觉证据：

1. object images。
2. waypoint images。
3. topology images。

目录结构通常是：

```text
semantic_map/visual_evidence/
├── candidates/
│   ├── object_candidates.jsonl
│   └── waypoint_images.jsonl
├── objects/
├── topologies/
├── waypoints/
└── indexes/
    └── visual_index.json
```

对象候选记录包括 object track id、frame index、source image、2D bbox、depth、mask area、support point count、3D bbox center 等。最终对象稳定后，系统会从候选中挑选若干张最有代表性的图片，写入对象的 `images` 字段。

waypoint 图片记录当前 waypoint 对应的前视图像、拓扑 ID、位姿、可见对象等信息。

topology 图片从 waypoint 图片中选择代表视角，比如中心视角、入口视角、出口视角、转弯视角、含对象上下文视角。LLM 给 topology 做短描述时使用这些图片，而不是只看 topology id。

`visual_index.json` 是 QA 和调试使用的总索引。它把 object、waypoint、topology 与图片路径连接起来。

## 23. 拓扑语义描述的设计

TopoSLAM 给出的 `node_3` 只是几何和位置意义上的拓扑节点，不是自然语言语义。QA 需要知道这个节点大概是什么区域，例如会议区、走廊、办公区、休息区。于是项目加入 `llm_topology_hierarchy.py`。

拓扑语义描述不是每个 waypoint 调一次模型，而是对稳定 topology 选择少量代表图片，一次生成一个简短场景描述。当前 prompt 版本是：

```text
multi_image_scene_description_v8
```

设计原则是：

1. 输入多张代表图，不让模型只根据单张局部图过拟合。
2. 输出简短描述，控制在约 50 字左右，避免冗长。
3. 只描述可见稳定信息，不编造楼层、房间编号等不可见细节。
4. 避免 prompt 示例太具体，否则模型会照着例子输出。
5. caption 缓存，避免同一个 topology 重复调用模型。

拓扑 caption 的输出会写入 topology 节点属性，也会参与上层 semantic region 聚类。

## 24. LLM 调用次数控制

语言模型是在线系统中最容易卡住的部分。Ollama 如果挂载到拥挤 GPU，或者一次调用太多图片，就会拖慢后端。当前项目采用几个控制策略：

1. 只对稳定 topology 生成描述。
2. 每个 topology 最多使用 `topology_hierarchy_max_images` 张图片，默认 5。
3. 使用 stable topology caption cache。
4. 异步 hierarchy 只做 caption cache warmup，不做最终命名。
5. 最终 naming 只在结束时做一次。
6. `topology_hierarchy_every_n_fused` 默认 60，也就是融合 60 个语义帧才尝试一次异步 warmup。

test7 参考结果中最终 topology 是 15 个，但真正 Ollama caption 调用只有少量，因为 stable cache 命中。参考 summary 中 final caption 有：

```text
caption_count = 15
stable_cache_hits = 12
ollama_caption_count = 3
```

这说明大部分 topology 的 caption 已经在异步阶段或缓存中准备好，最终阶段只补少量缺口。总 LLM 调用约 16 次，比直接对每个阶段重复调用明显更少。

## 25. 异步拓扑层级的意义

后端中有异步拓扑层级线程，名字类似：

```text
line4_async_llm_topology_hierarchy
```

它不是最终结果的唯一来源。它的主要作用是 caption cache warmup。运行过程中，如果已经有一些稳定 topology，后端可以复制当前 graph 和 nav contents，异步调用 LLM 给这些 topology 生成 caption。这样主融合线程不被 LLM 阻塞。

结束时，后端会检查异步结果的 topology signature 是否和当前最终 topology 一致。如果一致，可以作为有效结果；如果不一致，说明异步阶段的 topology 数量或 waypoint 数和最终不同，系统会记录 warning，并在最终阶段重新 attach hierarchy。

这就是 summary 里可能出现的 warning：

```text
async_topology_hierarchy_stale_result_ignored
```

这个 warning 不一定表示失败。它表示异步结果是旧快照，不能直接作为最终层级。但旧快照生成过的 caption 仍然可以通过 cache 被最终阶段复用。

## 26. 语义区域聚类

拓扑 caption 生成后，系统会把 topology 聚成上层语义区域。聚类依据包括：

1. topology 的 VLM caption。
2. topology 的代表图片特征。
3. topology 的二维空间位置。
4. topology 之间的邻接关系。

聚类输出 L2 semantic region。最后再创建一个 L3 root region 表示整体场景。层级是：

```text
L3 root scene
  -> L2 semantic regions
      -> L1 topology nodes
          -> waypoints
              -> objects
```

L2 区域命名由 region naming prompt 完成，版本是：

```text
evidence_region_naming_v4
```

如果 LLM 不可用，系统会用 fallback region name，例如“室内公共区域”“室内走廊区域”。如果开启最终 naming，模型会输出更符合场景的名称，例如“多功能公共休息区”“公共走廊通道”“办公工作区”。

语义区域写入 NetworkX 后，`nav_graph_contents.json` 会出现 `semantic_regions`，QA DSG 也会包含这些区域节点和边。

## 27. QA DSG 的目标

QA DSG 是给问答智能体使用的结构化语义图。它不是可视化文件，而是问答检索和推理的数据基础。

QA 需要回答的问题包括：

1. 场景里有哪些对象？
2. 某类对象在哪里？
3. 某个拓扑节点是什么区域？
4. 某个区域包含哪些对象？
5. 从整体场景到具体物体的层级关系是什么？
6. 某个物体有什么图片证据？
7. 某个 waypoint 附近看到了什么？

`semantic_topomap/qa_dsg.py` 负责从 `nav_graph_contents.json`、`object3d_tracking_summary.json` 和 `mapping_events.jsonl` 构建 QA DSG。

最终输出目录是：

```text
semantic_map/qa_dsg/
├── final_dsg.json
├── live_dsg.json
├── mapping_events.jsonl
├── frames/
├── indexes/
│   ├── object_text_index.json
│   └── region_text_index.json
└── summary.json
```

`mapping_events.jsonl` 是每个在线帧的处理事件。`live_dsg.json` 是运行中轻量快照。`final_dsg.json` 是最终问答图。`object_text_index.json` 和 `region_text_index.json` 是文字检索索引。

## 28. QA DSG 的节点类型

QA DSG 通常包含：

```text
agent
waypoint
object
topology
semantic_region
```

`agent` 表示机器人或相机轨迹主体。

`waypoint` 表示路径点，包含位姿、时间戳、图像路径、深度路径、雷达路径和可见对象。

`object` 表示稳定物体，包含类别、位置、尺寸、图片证据、所属 topology 和观测 waypoint。

`topology` 表示拓扑节点，包含节点描述、代表图片、包含的 waypoint、对象统计和所属 semantic region。

`semantic_region` 表示上层语义区域，包含区域名、区域摘要、子 topology 或子 region。

QA DSG 的边用于回答“属于、包含、相邻、观察到”等关系。边数通常会比节点数大很多，因为 waypoint 之间有时序边，waypoint 到 object 有观测边，semantic region 到 topology 有包含边。

## 29. QA 智能体如何使用工具

问答智能体不应该完全靠规则硬编码，也不能完全把所有 JSON 丢给语言模型。合理方式是“工具检索 + 语言模型组织答案”。

工具可以分为几类：

1. 对象检索工具：按类别、名称、属性、位置查 object。
2. 区域检索工具：查 topology 和 semantic region。
3. 邻近关系工具：查某个 waypoint、topology 或对象附近有什么。
4. 视觉证据工具：根据 object id 或 topology id 找图片。
5. 图片描述工具：当用户问“这个东西什么样”时，读取该对象图片并调用视觉语言模型描述。
6. 路径和层级工具：从对象追溯到 waypoint、topology、semantic region。

语言模型知道工具用途，是因为 system prompt 或 registry 会描述每个工具的输入输出和适用场景。模型先判断问题意图，再选择工具。例如用户问“多媒体设备是什么样子的”，仅靠 `media` 类别名无法回答外观，智能体应该调用视觉证据工具找到 object image，再用 VLM 生成外观描述。

QA DSG 的价值就是让这些工具有稳定数据可查。

## 30. HTML 可视化

最终 HTML 有两个主要文件：

```text
semantic_map/nav_graph_visualization_3d.html
semantic_map/object3d_global_map.html
```

`nav_graph_visualization_3d.html` 展示拓扑、waypoint、对象和语义区域。它使用真实 x/y 坐标，waypoint 形成路径，topology 提升到单独显示层，semantic region 显示在更高层。点击或 hover 可以看节点信息。

`object3d_global_map.html` 展示 Object3D 跟踪结果，包括对象类别、全局位置、生命周期和观测信息。

HTML 不是在线过程中持续生成，而是最终由 `FinalExporter.export_html()` 调用 `nav_graph_export_utils` 一次性生成。这样不会拖慢实时主循环。

## 31. RRD 可视化

RRD 文件是 Rerun 可视化输出：

```text
rerun/semantic_topomap_replay.rrd
```

它用于查看完整轨迹、点云、语义图和层级。生成 RRD 需要以下输入：

1. `semantic_map/nav_graph_contents.json`
2. `semantic_map/object3d_tracking_summary.json`
3. `semantic_map/nav_graph_stats.json`
4. `replay_cache/cuvslam/trajectory.csv`
5. `replay_cache/cuvslam/final_landmarks.ply`
6. waypoint 图片或 runtime track。

当前代码优先使用在线运行过程中保存的 waypoint 图片和 replay cache，而不是直接回头读原始离线 `track.csv`。这符合在线边界。

`FinalExporter.export_rerun()` 会调用：

```text
slam_core/semantic_topomap/visualization/export_rerun_legacy.py
```

生成结果后，还会写：

```text
rerun/semantic_topomap_replay.summary.json
```

如果 RRD 没生成，通常是缺少 trajectory、final_landmarks、nav graph contents 或 tracking summary。应先检查 `nav_graph_stats.json` 的 `rerun` 字段，它会列出 missing inputs。

## 32. 输出目录完整结构

一次完整运行后，输出目录大致如下：

```text
outputs/online_run_xxx/
├── online_run_summary.json
├── online_runtime_events.jsonl
├── replay_cache/
│   ├── front_cam/
│   ├── back_cam/
│   ├── depth/
│   ├── lidar/
│   ├── pose_track.csv
│   ├── track.csv
│   └── cuvslam/
├── rerun/
│   ├── semantic_topomap_replay.rrd
│   └── semantic_topomap_replay.summary.json
└── semantic_map/
    ├── nav_graph.pkl
    ├── nav_graph_contents.json
    ├── nav_graph_stats.json
    ├── object3d_tracking_summary.json
    ├── nav_graph_visualization_3d.html
    ├── object3d_global_map.html
    ├── visual_evidence/
    ├── qa_dsg/
    ├── object3d_runtime/
    └── async_topology_hierarchy/
```

`online_run_summary.json` 是最先看的文件。它记录运行模式、输入边界、语义帧频率、provider 配置、进程启动状态、处理统计、最终输出路径和 worker errors。

`online_runtime_events.jsonl` 是事件日志。开启 `--event-log` 时生成。它记录各线输入输出 packet，可用于定位哪一帧卡住或缺失。

`semantic_map/nav_graph_stats.json` 是图和最终导出的核心统计。

`semantic_map/qa_dsg/final_dsg.json` 是 QA 最终结构。

`semantic_map/visual_evidence/indexes/visual_index.json` 是视觉证据总索引。

## 33. online_run_summary.json 应该怎么看

成功运行时，重点看：

```json
"runtime": {
  "produced_sensor_frames": 293,
  "pose_packets": 9066,
  "object_packets": 293,
  "topo_packets": 293,
  "fused_payloads": 293,
  "kept_waypoints": 198,
  "skipped_waypoints": 95,
  "incomplete_frames": 0,
  "worker_errors": []
}
```

`produced_sensor_frames` 是 sensor producer 发给语义处理的帧数。

`pose_packets` 可以远大于语义帧数，因为 pose 线高频。

`object_packets` 应等于语义帧数。

`topo_packets` 应等于语义帧数。

`fused_payloads` 应等于语义帧数。

`incomplete_frames` 应为 0。如果不为 0，说明有些帧缺 object 或 topo packet。

`worker_errors` 必须为空。若不为空，主程序返回码通常不是 0。

再看：

```json
"input_boundary": {
  "downstream_uses_original_dataset": false
}
```

这个字段必须是 false，表示后续算法没有直接使用原始数据集。

还要看：

```json
"process_startup": {
  "pending": []
}
```

如果 pending 不为空，说明某个模型或进程没启动成功，sensor replay 不应该继续。

## 34. test7 参考结果

迁移包中有参考摘要：

```text
reference/latest_test7_summary.json
```

原机器 test7 全量验证结果如下：

```text
语义帧：293/293
pose packets：9066
object packets：293
topo packets：293
fused payloads：293
kept waypoints：198
skipped waypoints：95
incomplete frames：0
worker errors：空
topology nodes：15
waypoint nodes：198
object nodes：24
semantic region nodes：4
raw observations：78
RRD：成功生成
HTML：成功生成
QA DSG：成功生成
总耗时：约 386 到 388 秒
LLM 调用：约 16 次
```

这个结果不是每台设备都必须完全一样。GPU、Ollama、PyTorch、随机性、模型版本、驱动版本都可能造成小差异。但结构性指标应接近：语义帧不能缺，worker errors 应为空，最终 HTML/RRD/QA 应生成，object/topology 数量不应离谱。

## 35. 关键命令行参数

`--dataset`：输入数据集目录。数据集必须包含同步表、前后 RGB、depth、LiDAR 或 prepared 数据。

`--output`：输出目录。

`--prepared-dir`：prepared 数据目录，通常包含 front_cam、back_cam、depth、lidar、track.csv。

`--cuvslam-dir`：已有 cuVSLAM 输出目录，包含 trajectory.csv、final_landmarks.ply 等。

`--pose-mode`：pose 来源。可选 `track`、`trajectory`、`svo`。

`--semantic-frame-hz`：语义处理频率，默认 1.0。

`--semantic-frame-stride`：直接指定语义帧采样 stride。默认 0，表示根据 hz 推导。

`--queue-size`：进程队列大小，默认 64。

`--process-startup-timeout-s`：等待模型加载和 worker ready 的超时时间，默认 300 秒。

`--object-min-consecutive-frames`：稳定对象最少连续观测帧，默认 2。

`--device`：默认设备。

`--yolo-device`：YOLO 使用设备。

`--sam-device`：SAM 使用设备。

`--topology-min-waypoints`：稳定 topology 最少 waypoint 数，当前默认 5。

`--waypoint-min-distance-m`：waypoint 采样最小距离，默认 0.8。

`--waypoint-min-yaw-deg`：waypoint 采样最小转向角，默认 25。

`--enable-topology-hierarchy`：开启 LLM 拓扑语义层级。

`--async-topology-hierarchy`：开启异步 caption cache warmup。

`--topology-hierarchy-every-n-fused`：每融合多少帧触发异步层级，默认 60。

`--topology-hierarchy-model`：Ollama 模型名，默认 `gemma4:12b`。

`--topology-hierarchy-ollama-host`：Ollama 地址。

`--topology-hierarchy-timeout-s`：LLM 调用超时。

`--topology-hierarchy-max-images`：每个 topology 最多使用图片数，默认 5。

`--rerun-output`：最终 RRD 输出路径。

`--event-log`：写详细事件日志。

## 36. GPU 与模型常驻

在线运行不应该每帧重新加载模型。当前系统在服务进程启动阶段加载模型，并等待 ready 后再启动 sensor producer。

Object 进程加载：

```text
YOLO best.pt
SAM sam_vit_b_01ec64.pth
Object3D builder
```

Topo 进程加载：

```text
OPR config
OPR weights
PlaceRecognitionPipeline
CurrentNode
Topomap
```

Pose 进程根据 mode 加载：

```text
track csv reader
trajectory csv reader
或 ZED/cuVSLAM runtime
```

Graph backend 加载：

```text
NetworkX nav graph tools
VisualEvidenceStore
QaDsgRecorder
FinalExporter
```

Ollama 是外部服务，不在 Python 进程内加载。Python 通过 HTTP 请求调用 Ollama。要控制 Ollama 使用哪张 GPU，需要在 Ollama 服务环境里设置 `CUDA_VISIBLE_DEVICES` 或单独启动指定端口的 Ollama 实例。仅设置在线 Python 进程的 `CUDA_VISIBLE_DEVICES` 不一定影响已经运行的 Ollama systemd 服务。

检查 Ollama 是否挂到正确 GPU，可以用：

```bash
ollama ps
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | grep llama-server
```

如果 `ollama ps` 有模型，但 `llama-server` 在拥挤 GPU 上，LLM 阶段会慢甚至卡住。解决方式是把 Ollama 固定到空闲 GPU，或用另一个端口启动独立 Ollama 实例，并设置 `TOPOLOGY_HIERARCHY_OLLAMA_HOST` 指向该端口。

## 37. Jetson 迁移原则

Jetson 迁移不是简单复制 Python 文件。需要同时满足硬件、驱动、CUDA、PyTorch、ZED SDK、cuVSLAM、Ollama、模型权重和 Python 依赖。

迁移原则：

1. 包目录放到 Jetson，例如 `/home/jetson/onlion`。
2. 使用包内 `slam_core`，不要依赖原机器路径。
3. 安装与 JetPack 匹配的 PyTorch，不要直接用普通 x86 wheel。
4. 替换 cuVSLAM Python binding。包内保留的 `.so` 是 x86_64 参考，Jetson/aarch64 不能直接使用。
5. 检查 ZED SDK 和 `pyzed.sl`。
6. 检查 `cuvslam` import。
7. 检查 `ultralytics`、`segment_anything`、`networkx`、`plotly`、`rerun` 等包。
8. 检查模型权重文件存在。
9. 先跑 dataset replay，再接真实传感器。
10. 先用 `SEMANTIC_FRAME_HZ=1.0`，不要一开始追求高频。

环境检查：

```bash
cd /home/jetson/onlion
./scripts/check_env.sh
```

如果只跑已有轨迹 replay，可以暂时用 `--pose-mode track` 或 `--pose-mode trajectory`，不必马上启用 SVO cuVSLAM。但真实在线部署最终需要 Jetson 可用的 cuVSLAM。

## 38. Jetson 上的 cuVSLAM 问题

迁移包里有：

```text
slam_core/runtime/python/cuvslam/pycuvslam.cpython-310-x86_64-linux-gnu.so
slam_core/runtime/python/cuvslam/libcuvslam.so
```

这些文件来自原 x86_64 环境，不能保证在 Jetson 上运行。Jetson 是 aarch64 架构，Python extension 的 ABI 和系统库都不同。

Jetson 上需要：

1. 安装 Jetson 对应的 ZED SDK。
2. 安装或编译 aarch64 的 cuVSLAM Python binding。
3. 确认：

```bash
python - <<'PY'
import pyzed.sl as sl
import cuvslam
print("zed/cuvslam ok")
PY
```

如果这一步失败，`pose-mode=svo` 不能运行。可以先用已有轨迹 `pose-mode=track` 验证对象线、拓扑线和后端。

## 39. 真实传感器接入方式

真实传感器接入时，不应该让 object worker 或 topo worker 自己打开相机、雷达或数据集。应该替换或扩展输入层，让它产生同样结构的事件包。

真实输入层需要维护：

1. ZED/SVO/视频连续帧流。
2. 前视 RGB。
3. 前视 depth。
4. 后视 RGB。
5. LiDAR scan。
6. 纳秒级时间戳。
7. 相机内参和外参。
8. frame id 或 sensor sequence id。

然后按时间生成：

```text
cuvslam_frame event
sensor_frame event
```

pose 线高频消费 cuVSLAM frame，object 和 topo 线按 1Hz 消费 sensor frame。只要事件结构稳定，后端无需知道数据来自数据集还是真实设备。

真实传感器下应特别注意：

1. 时间戳必须来自同一时间基准或可转换。
2. depth 必须和 front RGB 对齐。
3. LiDAR 必须和前后相机在时间上足够接近。
4. pose cache 查询必须按 timestamp，而不是随便取 latest。
5. 队列满时要有丢帧策略或背压策略，不能让延迟无限增长。

## 40. 数据集格式要求

数据集 replay 支持两类来源。

第一类是原始同步数据集，通常包含：

```text
dataset/
├── sync/
│   ├── alignment.csv
│   └── timeline.json
├── zed/
│   ├── zed.svo2
│   └── zed_svo_index.csv
├── depth/
├── front_cam/
├── back_cam/
└── lidar/
```

第二类是 prepared 数据，通常通过 `PREPARED_DIR` 指定，包含：

```text
prepared/
├── track.csv
├── front_cam/
├── back_cam/
├── depth/
└── lidar/
```

`track.csv` 应包含时间戳、pose、frame id、前后相机时间、LiDAR 时间等字段。prepared 模式下，`DatasetReplaySource` 会优先使用 prepared rows 构造 `sensor_frame`。

对 test7 这类数据，如果根目录 depth 不完整，但 prepared/extracted depth 完整，仍然可以通过 prepared/extracted 路径跑通。迁移到新设备时应把完整运行所需的数据源整理清楚，避免只复制了 RGB 而漏掉 depth 或 LiDAR。

## 41. 常见失败：物体位置乱

物体位置乱通常不是 YOLO 类别问题，而是几何同步问题。排查顺序：

1. 检查 `online_run_summary.json` 中 `input_boundary.downstream_uses_original_dataset` 是否为 false。
2. 检查 `runtime.object_packets` 是否等于 `produced_sensor_frames`。
3. 检查 object packet 中 pose 的 `match_dt_ns` 是否过大。
4. 检查 `depth_path` 是否存在且与 `front_rgb` 对齐。
5. 检查 `front_recorded_frame_index`、`zed_frame_id`、`slam_frame_id` 是否一致。
6. 检查 `replay_cache/track.csv` 是否按语义帧追加了正确 sequence。
7. 检查 Object3D 输出的 `global_position_method`。
8. 检查 RRD 使用的是 replay cache 还是原始 dataset。

只要图片、深度和 pose 中任意一个错位，3D box 就会整体错位。不能靠后处理修正这种错误，必须回到输入边界和时间同步。

## 42. 常见失败：拓扑节点过少

拓扑节点过少可能有几种原因：

1. `topology-min-waypoints` 阈值过高。
2. waypoint 采样太稀疏。
3. TopoSLAM descriptor 阈值太宽，把不同区域合并了。
4. 前后图像或 LiDAR 输入缺失。
5. OPR 模型没加载到正确设备或运行失败。

当前阈值默认是 5。这个值是折中：低于 5 时容易保留不稳定碎片节点，高于 5 时可能删掉短区域。之前从 6 改到 3，再改到 5，目的是在 test3/test7 之间取得更稳的平衡。

重要的是，拓扑剪枝不应删除 waypoint。如果发现 waypoint 数量明显少，应检查 waypoint sampling；如果只是 topology 数少，应检查 topology pruning。

## 43. 常见失败：LLM 卡住

LLM 卡住通常有以下原因：

1. Ollama 模型挂在拥挤 GPU。
2. Ollama 端口不对。
3. 模型没有常驻，需要首次加载很久。
4. 每个 topology 图片太多。
5. timeout 太短或太长都不合适。
6. 异步层级和最终层级重复调用过多。

排查：

```bash
ollama ps
nvidia-smi
```

看 `llama-server` 的 GPU 和显存占用。若模型没加载，先手动拉起：

```bash
OLLAMA_HOST=http://127.0.0.1:11434 ollama run gemma4:12b
```

生产运行建议让 Ollama 常驻，并把 `OLLAMA_KEEP_ALIVE` 或服务配置设成较长时间。在线命令中设置：

```bash
TOPOLOGY_HIERARCHY_MODEL=gemma4:12b
OLLAMA_HOST=http://127.0.0.1:11434
```

如果只验证前端和后端几何，可以临时不加 `--enable-topology-hierarchy`。但最终带 QA 和语义区域的完整结果需要开启。

## 44. 常见失败：RRD 没生成

RRD 没生成先看：

```text
semantic_map/nav_graph_stats.json
```

里面的 `rerun` 字段会说明：

```json
{
  "enabled": true,
  "ok": false,
  "reason": "missing_required_inputs",
  "missing": []
}
```

常见缺失：

1. `semantic_map/nav_graph_contents.json`
2. `semantic_map/object3d_tracking_summary.json`
3. `semantic_map/nav_graph_stats.json`
4. `replay_cache/cuvslam/trajectory.csv`
5. `replay_cache/cuvslam/final_landmarks.ply`
6. waypoint 图片或 runtime track。

当前设计中，RRD 最终只生成一次。如果中间没有 RRD 是正常的。不要把“中间没有 RRD”误判为失败。

## 45. 常见失败：QA 回答空洞

QA 回答空洞通常不是语言模型本身问题，而是 DSG 缺信息。排查：

1. `semantic_map/qa_dsg/final_dsg.json` 是否存在。
2. `qa_dsg/summary.json` 的 counts 是否正常。
3. `object_text_index.json` 是否包含对象。
4. `region_text_index.json` 是否包含区域。
5. `visual_index.json` 是否包含对象图片和拓扑图片。
6. object 节点是否有 `images` 字段。
7. topology 是否有 caption 或 semantic region。

如果用户问物体外观，而 QA 只回答类别和位置，说明工具链没有读取视觉证据并调用 VLM。正确逻辑是：对象检索找到 object id，再用 visual evidence 找图，再由视觉语言模型描述图片。

## 46. 迁移包里的模型文件

运行默认模型路径位于：

```text
slam_core/models/
├── yolo/best.pt
├── sam/sam_vit_b_01ec64.pth
├── opr/multi-image_lidar_late-fusion.yaml
├── opr/multi-image_lidar_late-fusion_itlp-finetune.pth
└── depth/depth_anything_v2_metric_vkitti_vits.pth
```

`best.pt` 是 YOLO 检测权重。

`sam_vit_b_01ec64.pth` 是 SAM mask 权重。

`multi-image_lidar_late-fusion.yaml` 是 OPR 多模态模型配置。

`multi-image_lidar_late-fusion_itlp-finetune.pth` 是 OPR 权重。

`depth_anything_v2_metric_vkitti_vits.pth` 是深度模型权重备份。当前 Object3D 主流程优先使用真实 depth，不应把 monocular depth 当作真实深度替代，除非明确做降级方案。

迁移时必须检查这些文件是否完整。`reference/checksums.sha256` 可用于校验。

## 47. 与离线版的主要区别

离线版通常是：

```text
先跑 cuVSLAM
先导出所有图像和深度
先跑 Object3D
先跑 TopoSLAM
再统一构建 nav graph
再统一生成 QA、HTML、RRD
```

在线版是：

```text
传感器事件按时间到来
pose 线高频更新
object 线按 1Hz 处理当前帧
topo 线按 1Hz 处理当前帧
后端收到完整包就融合
对象状态和拓扑状态实时维护
最终统一导出重产物
```

功能上，在线版已经迁移了关键后处理：

1. Object3D 稳定跟踪摘要。
2. 连续帧过滤。
3. 消失过滤。
4. waypoint 采样。
5. topology 生命周期和剪枝。
6. topology 删除不删除 waypoint。
7. visual evidence 保存。
8. LLM topology caption。
9. semantic region 聚类和命名。
10. QA DSG。
11. HTML。
12. RRD。

仍需注意的是：真实硬件接入时，输入层要换成真实传感器。当前 dataset replay 是模拟真实在线边界，不是最终设备驱动。

## 48. 为什么后端要先完整收包再处理

用户之前提出一个关键理解：前端三条线可以各自运行，但后端是否可以等一个完整包再处理？答案是可以，而且这是当前更合理的做法。

完整包指同一个 `sequence_index` 的：

```text
sensor frame
object packet
topology packet
```

pose 不一定作为单独完整包等齐，因为 pose 是状态服务，object/topo packet 中已经带了它们使用的 pose。后端真正需要的是对象结果和拓扑结果都属于同一语义帧。

这种设计的好处：

1. 后端不会用 A 帧对象配 B 帧拓扑。
2. 后端融合逻辑更清晰。
3. NetworkX 更新是事件驱动，而不是定时扫目录。
4. 可以统计 incomplete frames。
5. 易于调试。

如果未来要更严格，可以让 object packet 和 topo packet 都显式记录 pose timestamp 和 sensor timestamp，后端检查差值超过阈值就拒绝融合。

## 49. 为什么 cuVSLAM 不需要把所有高频 pose 发给后端

cuVSLAM 的核心职责是维护自身位姿和点云。高频 pose 对轨迹和定位有意义，但后端语义图不需要每个高频 pose 都变成节点。

后端只关心：

1. 语义帧对应的 pose。
2. 最终可视化需要的完整 trajectory。
3. 最终 RRD 需要的 pointcloud。

因此，pose 线可以高频处理并写 trajectory，但后端只融合低频语义帧。这样既保留了高频定位，又不会让语义图膨胀。

## 50. 当前项目最重要的不变量

下面这些不变量不能破坏：

1. 后续算法不能直接读原始数据集。
2. 语义帧必须按时间顺序处理。
3. Object3D 的 RGB、depth、pose 必须对应同一时间附近。
4. TopoSLAM 的前后 RGB、LiDAR、pose 必须对应同一时间附近。
5. 后端只融合完整语义帧。
6. Object raw observations 必须经过稳定过滤再进入最终图。
7. waypoint 采样不能过密，也不能因 topology pruning 被删除。
8. topology pruning 只归档或删除不稳定拓扑，不删除真实轨迹。
9. LLM 只增强语义，不应改变几何事实。
10. HTML/RRD 最终一次性生成。
11. `online_run_summary.json` 必须能解释一次运行的所有关键结果。
12. Jetson 迁移必须替换架构相关的 cuVSLAM binding。

如果后续修改违反这些不变量，短期可能看起来跑得更快，但结果会不可信。

## 51. 推荐的验证流程

迁移到新设备后，按下面顺序验证：

1. 检查文件完整性：

```bash
cd /home/jetson/onlion
find . -maxdepth 2 -type f | head
```

2. 检查 Python 环境：

```bash
./scripts/check_env.sh
```

3. 检查 Ollama：

```bash
ollama ps
```

4. 短帧 replay：

```bash
MAX_FRAMES=20 DATASET=/path/to/dataset PREPARED_DIR=/path/to/prepared CUVSLAM_DIR=/path/to/cuvslam \
  ./online_slam/scripts/run_online_gpu_resident.sh
```

5. 看 `online_run_summary.json`：

```text
worker_errors 是否为空
incomplete_frames 是否为 0
object_packets 是否等于 produced_sensor_frames
topo_packets 是否等于 produced_sensor_frames
```

6. 中等帧 replay：

```bash
MAX_FRAMES=80 ...
```

7. 全量 replay：

```bash
DATASET=/path/to/dataset PREPARED_DIR=/path/to/prepared CUVSLAM_DIR=/path/to/cuvslam \
  ./online_slam/scripts/run_online_gpu_resident.sh
```

8. 检查最终产物：

```text
semantic_map/nav_graph_visualization_3d.html
semantic_map/object3d_global_map.html
semantic_map/qa_dsg/final_dsg.json
rerun/semantic_topomap_replay.rrd
```

9. 对比 `reference/latest_test7_summary.json`。

## 52. 新设备上应该优先调哪些参数

如果 Jetson 性能不足，优先调这些：

```bash
SEMANTIC_FRAME_HZ=0.5
TOPOLOGY_HIERARCHY_MAX_IMAGES=3
QUEUE_SIZE=32
```

如果拓扑碎片太多：

```bash
TOPOLOGY_MIN_WAYPOINTS=5
```

如果拓扑过少：

```bash
TOPOLOGY_MIN_WAYPOINTS=3
```

如果 waypoint 太密：

```bash
--waypoint-min-distance-m 1.0
--waypoint-min-yaw-deg 30
```

如果 waypoint 太稀：

```bash
--waypoint-min-distance-m 0.5
--waypoint-min-yaw-deg 15
```

如果 LLM 太慢：

```bash
TOPOLOGY_HIERARCHY_MAX_IMAGES=3
--topology-hierarchy-every-n-fused 120
```

如果只是前端性能测试，可以关闭 topology hierarchy。但最终语义 QA 结果需要开启。

## 53. 代码路径索引

主入口：

```text
online_slam/online_slam_runtime/parallel_runtime.py
```

数据 replay：

```text
online_slam/online_slam_runtime/replay.py
```

后端通用工具：

```text
online_slam/online_slam_runtime/backend/common.py
```

NetworkX 后端封装：

```text
online_slam/online_slam_runtime/backend/nav_graph_builder.py
```

对象状态管理：

```text
online_slam/online_slam_runtime/backend/object_state.py
```

waypoint 采样：

```text
online_slam/online_slam_runtime/backend/waypoint_sampler.py
```

最终导出：

```text
online_slam/online_slam_runtime/backend/final_exporter.py
```

LLM 拓扑层级：

```text
slam_core/semantic_topomap/llm_topology_hierarchy.py
```

QA DSG：

```text
slam_core/semantic_topomap/qa_dsg.py
```

视觉证据：

```text
slam_core/semantic_topomap/visual_evidence.py
```

NetworkX 图构建：

```text
slam_core/third_party/nav_tools/build_nav_graph_nx.py
```

HTML 导出：

```text
slam_core/third_party/nav_tools/nav_graph_export_utils.py
```

Rerun 导出：

```text
slam_core/semantic_topomap/visualization/export_rerun_legacy.py
```

Object3D 引擎：

```text
slam_core/third_party/object3d_engine/
```

OPR：

```text
slam_core/third_party/OpenPlaceRecognition/
```

## 54. 从一帧数据到最终 QA 的完整链路

下面用一帧语义帧说明完整链路。

第一步，sensor producer 到达某个时间戳，判断这个 frame 是否满足语义 stride。如果不满足，只给 pose 线或直接跳过语义处理。如果满足，就把 front RGB、rear RGB、depth、LiDAR materialize 到 replay cache。

第二步，sensor producer 发出同一个 `sensor_frame` 到 object queue、topo queue 和 backend queue。

第三步，pose 线不断处理 cuVSLAM frame，把 pose 写入 pose cache。对于这个 sensor frame，object 线会等待最近 pose 可用。

第四步，topo 线读取前后 RGB 和 LiDAR，提取 OPR descriptor，更新 CurrentNode/Topomap，得到 `class_node`，例如 `node_7`，并写入 topology cache。

第五步，object 线读取前视 RGB 和 depth，等待最近 pose 和当前 topology，跑 YOLO/SAM/Object3D，得到 raw detections。

第六步，后端收到 sensor、object、topo 三个 packet，构造统一 payload。

第七步，后端把 detections 记录到 visual evidence candidates，把 frame event 记录到 QA mapping events。

第八步，后端更新 object state。此时对象还只是候选轨迹，不一定进入最终图。

第九步，后端根据距离、朝向、拓扑变化判断是否保留 waypoint。如果不保留，只保存 raw payload 和 QA/live 信息。

第十步，如果保留 waypoint，后端用当前稳定对象过滤 detections，把过滤后的 payload append 到 NetworkX graph。

第十一步，NetworkX importer 创建或更新 topology node、waypoint node、object node 和边。

第十二步，后端保存 waypoint 图片证据。

第十三步，运行过程中每隔若干帧刷新 live JSON，但不生成 RRD/HTML。

第十四步，所有帧结束后，后端应用最终对象过滤、重建最终 nav graph、执行 topology pruning、attach visual evidence。

第十五步，后端对稳定 topology 生成或读取 LLM caption，聚类成 semantic regions，并写回 NetworkX。

第十六步，后端导出 HTML、QA DSG、RRD 和 summary。

这一链路中，任何一步的数据时间错位都会影响后续所有结果。因此输入边界和 timestamp 是系统正确性的根。

## 55. 开发时不建议做的事

不要让 ObjectWorker 自己遍历数据集目录。

不要让 TopoWorker 预先读取全部 prepared descriptor。

不要让后端扫描原始图片目录补数据。

不要在每个中间帧生成 RRD。

不要把 topology pruning 写成删除 waypoint。

不要把 LLM caption 当作几何真值。

不要在主进程里加载所有 GPU 模型再 fork。

不要把 `CUDA_VISIBLE_DEVICES` 当作已经控制 Ollama 的证据；Ollama 可能是 systemd 服务，环境不同。

不要只看终端是否退出，要看 `worker_errors`、`incomplete_frames`、最终产物是否完整。

## 56. 后续扩展方向

如果要接真实传感器，应优先扩展输入层，而不是改后端。可以新增 `RealSensorSource`，让它输出和 `DatasetReplaySource` 一样的 event schema。

如果要提升频率，应先测每条线耗时。对象线通常最重，TopoSLAM 次之，LLM 属于后端异步重任务。可以考虑：

1. YOLO/SAM TensorRT 化。
2. OPR TensorRT 或固定 GPU。
3. SAM 换轻量模型。
4. Object3D 点云裁剪加速。
5. LLM 更换更小模型。
6. 队列丢弃过期语义帧，保留最新帧。

如果要提升 QA 外观回答能力，应加强 object visual evidence 和 VLM 工具，而不是让文本检索硬猜外观。

如果要提升区域聚类准确度，应优化 topology caption、代表图选择、邻接权重和空间距离权重，而不是单纯改 LLM 输出格式。

如果要部署长期运行，需要增加图的周期性 checkpoint、异常恢复、磁盘容量控制和日志轮转。

## 57. Sensor event 字段细节

在线系统中最基础的数据单位是 sensor event。后端和 worker 不应该根据文件夹结构猜数据，而应该读取 event 中明确给出的字段。一个合格的 `sensor_frame` 至少要能回答四个问题：这是什么时刻的数据、它对应哪些传感器资源、它和 SLAM/相机帧 ID 的关系是什么、它是否来自在线输入边界。

核心字段如下：

```json
{
  "event_type": "sensor_frame",
  "source": "prepared_track_replay",
  "runtime_cache": ".../replay_cache",
  "sync_id": 0,
  "sequence_index": 0,
  "timestamp_ns": 0,
  "timestamp_s": 0.0,
  "timestamp_domain": "prepared_track_jetson",
  "jetson_timestamp_ns": 0,
  "zed_image_timestamp_ns": 0,
  "frame_ids": {
    "front_frame_id": 0,
    "front_recorded_frame_index": 0,
    "zed_frame_id": 0,
    "slam_frame_id": 0
  },
  "assets": {},
  "sync": {},
  "lidar": {},
  "runtime_track_row": {}
}
```

`event_type` 决定事件会发给哪些 worker。`cuvslam_frame` 只给 pose 线；`sensor_frame` 会给 object、topo 和 backend。

`sequence_index` 是语义帧或 replay 行的顺序索引。后端用它作为融合 key。object packet、topo packet 和 sensor packet 必须使用同一个 sequence index。

`timestamp_ns` 是在线同步最重要的字段。pose cache 以 timestamp 取最近 pose，不应该只依赖 sequence index。

`frame_ids` 用于跨系统对齐。比如 `front_recorded_frame_index` 可对应 SVO 中的 recorded frame；`slam_frame_id` 可对应 cuVSLAM trajectory。

`assets` 中每个资源都应包含 path、relative_path、exists、timestamp_ns、materialized 等字段。`path` 指向 replay cache 中的运行时文件，而不是原始数据集文件。

`sync` 保存同步误差和匹配时间，例如 `slam_match_dt_ns`。排查错位时先看这里。

`runtime_track_row` 用于把在线语义帧追加进运行时 track，使最终 RRD 和 QA 能知道语义帧对应的轨迹行。

`cuvslam_frame` 则更关注 ZED/SVO：

```json
{
  "event_type": "cuvslam_frame",
  "sequence_index": 0,
  "timestamp_ns": 0,
  "zed_image_timestamp_ns": 0,
  "frame_ids": {
    "zed_frame_id": 0,
    "recorded_frame_index": 0
  },
  "cuvslam": {
    "input_kind": "zed_svo2_frame",
    "open_once": true,
    "frame_lookup": "recorded_frame_index"
  }
}
```

这个事件给 pose 线使用。它不需要带 front/depth/lidar，因为对象和拓扑不消费高频 cuVSLAM 帧。

## 58. Object packet 字段细节

Object packet 是对象线输出给后端的结果。它必须携带当前帧的对象观测，还要携带对象线使用的 pose。后端不再重新推断这个 pose，因为 object 3D 位置已经由该 pose 参与计算。

结构如下：

```json
{
  "packet_type": "object_packet",
  "source_line": "yolo_sam_object",
  "sequence_index": 0,
  "timestamp_ns": 0,
  "observations": [],
  "object_mode": "real",
  "pose": {},
  "elapsed_ms": 0.0
}
```

`observations` 是对象观测列表。每个 observation 应包含类别、2D bbox、置信度、全局位置、3D bbox、mask 面积、支持点数量和 track id。

`object_mode` 当前为 `real`，表示实际跑 YOLO/SAM/Object3D，而不是 mock 或规则生成。

`pose` 是对象线取到的最近位姿。排查物体错位时，必须比较这个 pose 的 `pose_match_timestamp_ns` 与 sensor event 的 `timestamp_ns`。

`elapsed_ms` 用于性能分析。若 object 线耗时长期超过语义周期，例如 1Hz 下超过 1000ms，队列会积压。此时应降低频率、优化模型或换 GPU。

对象线结束时还可能发送：

```json
{
  "packet_type": "object_tracking_summary",
  "source_line": "yolo_sam_object",
  "tracking_summary": {}
}
```

这个 summary 来自 Object3D builder 的导出逻辑，包含 overlap filter、motion filter 等离线版已有后处理。后端会优先使用它作为 base tracking summary，再叠加在线 disappearance filter。

## 59. Topology packet 字段细节

Topology packet 是拓扑线输出给后端的结果。它描述当前语义帧属于哪个 TopoSLAM 节点，以及这个节点是怎样产生的。

结构如下：

```json
{
  "packet_type": "topo_packet",
  "source_line": "toposlam",
  "sequence_index": 0,
  "timestamp_ns": 0,
  "topology": {
    "class_node": "node_3",
    "topology_source": "descriptor_toposlam",
    "topology_state": "online",
    "transition": "stay",
    "topomap_node_count": 4,
    "current_feature_count": 12,
    "descriptor_mode": "online_single_frame",
    "descriptor_elapsed_ms": 0.0,
    "descriptor_cache_hit": false
  },
  "topology_mode": "descriptor",
  "pose": {},
  "elapsed_ms": 0.0
}
```

`class_node` 是后续 NetworkX topology id 的来源。`node_3` 会变成 `topology:node_3`。

`transition` 用于解释拓扑状态变化。常见值包括 `init`、`create_node`、`stay`、`load_history`、`new_node_after_leave`、`new_node_after_far`。

`descriptor_elapsed_ms` 是 OPR 描述子计算耗时。若该值过高，说明拓扑线是瓶颈。

`topomap_node_count` 和 `current_feature_count` 可用于判断是否过度创建节点或一直停留在同一节点。

拓扑线输出的是“当前帧拓扑判断”，不是最终稳定拓扑。最终稳定性要等后端根据 waypoint 数做生命周期判断。

## 60. Backend packet 与融合状态

后端收到四类主要 packet：

```text
sensor_frame
pose_packet
object_packet
topo_packet
```

`pose_packet` 不参与三件套融合条件，但会被记录并用于调试。真正触发 `_fuse_one()` 的条件是：

```text
pending[sequence_index] 同时存在 sensor、objects、topo
```

后端还接收：

```text
source_done
runtime_stop
object_tracking_summary
```

`source_done` 用于判断某条线是否结束。后端不会只因为一个 worker 结束就立即 finalize，它会等待语义帧 packet 收齐，或者到达 final drain timeout。

`runtime_stop` 用于启动失败或外部停止时终止后端。

`object_tracking_summary` 是对象线最终 tracking summary。

后端有三个计数特别关键：

```text
received_sensor_frames
received_object_packets
received_topo_packets
```

它们应该等于 `expected_semantic_frames`。如果 object 或 topo 少于 sensor，说明某条线中途报错或卡住。后端最终会把未融合的 pending 帧计入 `incomplete_frames`。

## 61. nav_graph_contents.json 字段说明

`nav_graph_contents.json` 是 NetworkX 图的可读 JSON 导出。它比 `nav_graph.pkl` 更适合人看，也更适合 QA 和 HTML 使用。

主要字段一般包括：

```json
{
  "schema_version": "nx-hierarchy-1",
  "graph_path": ".../nav_graph.pkl",
  "stats": {},
  "topologies": [],
  "waypoints": [],
  "objects": [],
  "semantic_regions": [],
  "waypoint_sequence": [],
  "edges": {}
}
```

`stats` 记录节点数量、边数量、对象数量、语义层级摘要等。

`topologies` 中每个元素表示一个 topology 节点。重点字段是：

```text
topology_id
topology_key
centroid
waypoint_count
waypoint_ids
lifecycle_state
stable_min_waypoints
semantic_region_path
topology_vlm_caption
representative_images
object_names
```

`waypoints` 中每个元素表示一个 waypoint。重点字段是：

```text
waypoint_id
sequence_index
timestamp
position
rotation
topology_id
topology_key
image_path
rear_image_path
depth_path
lidar_path
observation_count
object_ids
```

`objects` 中每个元素表示稳定物体。重点字段是：

```text
object_id
class_name
global_position
bbox_3d_center
bbox_3d_extent
waypoint_ids
topology_ids
images
object3d_lifecycle_state
```

`semantic_regions` 中每个元素表示语义区域。重点字段是：

```text
semantic_region_id
semantic_level
region_name
region_summary
centroid
topology_ids
child_ids
waypoint_count
object_count
object_names
```

`waypoint_sequence` 是按时间排序的 waypoint id 列表。HTML 和 RRD 用它画轨迹。

`edges` 保存导出的边摘要，例如 temporal edges、waypoint-object edges、semantic region edges。

## 62. object3d_tracking_summary.json 字段说明

`object3d_tracking_summary.json` 是对象后处理的权威结果。最终图里的对象应该与它保持一致。

主要字段如下：

```json
{
  "object_source": "online_object3d_state_manager",
  "processed_frames": 293,
  "raw_object_count": 64,
  "object_count": 35,
  "objects": [],
  "removed_objects": [],
  "camera_positions": [],
  "postprocess": {}
}
```

`raw_object_count` 是前端对象观测数量，不等于最终对象数量。

`object_count` 是稳定对象数量。

`objects` 是保留下来的稳定对象。每个对象通常包含：

```text
object_id
class_name
class_name_counts
observation_count
first_frame_index
last_frame_index
longest_consecutive_frame_run
global_position
bbox_3d_center
bbox_3d_extent
waypoint_ids
topology_ids
images
disappearance_decision
```

`removed_objects` 记录被过滤对象。常见 removal reason：

```text
below_min_consecutive_frames
missing_after_revisit_visibility_check
overlap_filter
motion_filter
```

`postprocess` 是最重要的可解释字段。它告诉你启用了哪些过滤、阈值是多少、移除了多少对象。QA 或调试不应该只看最终 objects，也要看 removed_objects 和 postprocess。

## 63. final_dsg.json 字段说明

`final_dsg.json` 是 QA 使用的最终图。它一般包括：

```json
{
  "schema_version": "semantic_topomap_dsg_v1",
  "graph_kind": "qa_ready_semantic_topomap",
  "metadata": {},
  "nodes": [],
  "edges": [],
  "indexes": {},
  "source_files": {},
  "counts": {}
}
```

`metadata` 描述生成时间、来源、是否使用 track csv、visual index 路径等。

`nodes` 是 QA 节点列表。节点会有 `node_id`、`node_type`、`label`、`text`、`position` 和类型相关字段。

`edges` 是 QA 关系列表。它把 agent、waypoint、topology、object、semantic region 连接起来。

`indexes` 保存便于检索的索引，例如对象名到 object ids、区域名到 region ids、topology 到 object ids。

`source_files` 记录 DSG 从哪些文件生成：

```text
nav_graph_contents
object3d_tracking_summary
track_csv
mapping_events
visual_index
```

`counts` 是 QA 图规模统计。成功 test7 中大致是：

```text
agents: 1
waypoints: 198
objects: 24
topologies: 15
semantic_regions: 4
edges: 750
```

如果 QA 效果不好，先看 final DSG 是否缺节点，再看工具是否检索到了正确节点，最后才看语言模型回答。

## 64. event log 的调试方法

开启 `--event-log` 后会生成：

```text
online_runtime_events.jsonl
```

它是逐行 JSON。每一行记录一个事件或 packet。调试时常用命令：

```bash
rg '"worker_error"' online_runtime_events.jsonl
rg '"incomplete_frame"' online_runtime_events.jsonl
rg '"line":"graph_backend"' online_runtime_events.jsonl
rg '"sequence_index":123' online_runtime_events.jsonl
```

如果某一帧没融合，按 sequence index 查：

1. 是否有 sensor replay packet。
2. 是否有 object packet。
3. 是否有 topo packet。
4. object packet 是否报错。
5. topo packet 是否报错。
6. 后端是否记录 incomplete。

如果 object 线慢，看 `elapsed_ms`。如果 topo 线慢，看 `descriptor_elapsed_ms`。如果 LLM 慢，看 `nav_graph_stats.json` 中的 `llm_topology_hierarchy.timing`。

event log 不适合长期生产全量保存，因为文件会较大。调试时开启，稳定运行时可以关闭。

## 65. 进程、队列与退出逻辑

当前运行使用 multiprocessing `spawn`。这样每个进程独立初始化 CUDA 和模型，避免 fork 后 CUDA 上下文混乱。

队列包括：

```text
pose_queue
object_queue
topo_queue
backend_queue
ready_queue
```

`ready_queue` 用于启动阶段。只有 graph backend、pose、topo、object 都 ready 后，sensor worker 才会启动。如果某个 worker 没 ready，主进程会发送停止信号并写 startup pending。

`pose_queue` 接收高频 cuVSLAM frame 和语义 sensor frame。

`object_queue` 只接收语义 sensor frame。

`topo_queue` 只接收语义 sensor frame。

`backend_queue` 接收 sensor packet、pose packet、object packet、topo packet 和 done 信号。

退出逻辑是：

1. sensor producer 发完事件后给 pose/object/topo queue 发送 `None`。
2. pose/object/topo worker 收到 `None` 后结束，并向 backend 发送 `source_done`。
3. object worker 结束前尝试导出 tracking summary。
4. backend 等待语义 packet 收齐或超时。
5. backend finalize outputs。
6. 主进程 join workers，写 summary。

如果 worker 没按时退出，主进程会 terminate 并记录 warning 或 error。正常运行中 `worker_shutdown_warnings` 应为空。

## 66. 性能预算怎么看

在线系统是否能稳定运行，不只看总耗时，还要看每条线是否跟得上语义周期。

1Hz 语义帧意味着 object 线和 topo 线平均每帧最好低于 1000ms。如果某条线偶尔超过 1000ms 但队列能吸收，短时间可以接受；如果持续超过，就会积压。

对象线耗时主要来自：

```text
YOLO 推理
SAM mask
depth 点云提取
Object3D 关联和融合
```

拓扑线耗时主要来自：

```text
前后图像 transform
LiDAR transform
OPR descriptor
Topomap 查询和更新
```

后端耗时主要来自：

```text
NetworkX append
object state snapshot/filter
visual evidence 图片保存
QA event 写入
最终 object disappearance filter
最终 topology hierarchy
最终 HTML/RRD export
```

LLM 不应阻塞主融合线程太久。异步 warmup 的意义就是把部分 caption 生成挪到后台，并用 cache 降低最终调用次数。

总耗时和真实时间的关系要分开看。如果 `NO_SLEEP=1`，系统会尽可能快地处理数据；如果按真实时间 sleep，总耗时至少接近数据集本身时长。test7 约 293 个 1Hz 语义帧，但还有高频 pose 和 LLM，因此总耗时约 386 秒是合理的。

## 67. 当前设计从之前问题中保留的修正

这个迁移包不是一开始就长成现在这样，它吸收了几个关键修正。

第一，数据必须按真实时间流动。早期如果让后续模块直接读 prepared dataset，会破坏在线假设，导致图片、深度、pose 顺序错乱。现在只有 replay/input layer 接触数据集，后续只消费 event。

第二，语义主线从激进 2Hz 改为保守 1Hz。这样 YOLO/SAM/OPR/后端在普通 GPU 或 Jetson 上更稳定。

第三，模型在 worker 初始化阶段加载并 warmup。sensor replay 等 worker ready 后才开始，避免第一帧卡死。

第四，后端改为完整包融合。同一 sequence 的 sensor、object、topo 到齐后才写图。

第五，Object3D 过滤迁移到在线后端。raw observations 不直接进入最终图，而是经过连续帧、离线导出 summary、disappearance filter 和 nav graph filter。

第六，topology 阈值当前默认 5。低于阈值的 topology 会被 archived，但 waypoint 不删除。

第七，中间不生成 RRD/HTML。过程只保存最终可视化所需资源，结束时一次性导出。

第八，QA DSG 增加在线字段、图片索引和 mapping events，避免问答只看到静态类别。

第九，LLM 调用减少。异步层级只暖 caption cache，最终命名一次，stable cache 减少重复 caption。

第十，Ollama GPU 成为显式部署问题。Python 进程 GPU 和 Ollama 服务 GPU 要分别检查。

这些修正背后共同原则是：在线系统要先保证时间、几何和状态正确，再考虑语义增强和可视化。

## 68. 迁移交付清单

把这个项目交给新设备时，最少要交付以下内容：

```text
onlion/
├── online_slam/
├── slam_core/
├── models/
├── configs/
├── scripts/
├── docs/
├── reference/
├── README.md
└── ONLION_PROJECT_FULL_EXPLANATION.md
```

必须确认：

1. `slam_core/models/yolo/best.pt` 存在。
2. `slam_core/models/sam/sam_vit_b_01ec64.pth` 存在。
3. `slam_core/models/opr/*.yaml` 和 `*.pth` 存在。
4. `slam_core/third_party/OpenPlaceRecognition` 存在。
5. `slam_core/third_party/object3d_engine` 存在。
6. `slam_core/third_party/nav_tools` 存在。
7. `online_slam/online_slam_runtime/parallel_runtime.py` 存在。
8. `scripts/check_env.sh` 可运行。
9. `scripts/setup_ollama_gemma4.sh` 可运行。
10. `reference/latest_test7_summary.json` 存在，用于结果对比。

Jetson 额外确认：

1. Python 版本建议 3.10。
2. PyTorch 与 JetPack 匹配。
3. CUDA 可用。
4. ZED SDK 可用。
5. cuVSLAM aarch64 binding 已替换。
6. Ollama 可用，模型已拉取。
7. GPU/内存足够承载 YOLO、SAM、OPR 和 LLM。

数据确认：

1. front RGB 完整。
2. rear RGB 完整。
3. depth 完整。
4. LiDAR 完整。
5. track 或 trajectory 完整。
6. 时间戳字段完整。
7. 数据频率与 `SEMANTIC_FRAME_HZ` 设置匹配。

运行后确认：

1. `online_run_summary.json` 存在。
2. `worker_errors` 为空。
3. `incomplete_frames` 为 0。
4. `fused_payloads` 等于 `produced_sensor_frames`。
5. `nav_graph_contents.json` 存在。
6. `object3d_tracking_summary.json` 存在。
7. `final_dsg.json` 存在。
8. `nav_graph_visualization_3d.html` 存在。
9. `object3d_global_map.html` 存在。
10. `semantic_topomap_replay.rrd` 存在。

## 69. 最终总结

Onlion 在线 SLAM 项目可以理解为一套“按真实时间流动的语义建图系统”。输入层负责把真实传感器或数据集 replay 转成时间有序事件；pose 线高频维护位姿和点云；object 线用前视 RGB、真实深度、YOLO、SAM 和 pose 生成 3D 物体观测；topo 线用前后 RGB、LiDAR、pose 和 OPR/TopoSLAM 生成拓扑节点；后端等完整语义帧到齐后维护 NetworkX 图，执行对象过滤、waypoint 采样、拓扑生命周期、视觉证据保存、LLM 语义层级、QA DSG、HTML 和 RRD 最终导出。

这个项目的正确性不在于某一个模型，而在于数据边界、时间同步、状态维护和最终可追溯输出。迁移到 Jetson 时，先保证环境和模型可用，再保证输入事件按真实时间产生，最后再检查语义图和 QA 结果。只要守住这些不变量，离线算法的核心能力就能以在线形式稳定运行。
