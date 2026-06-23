# 在线 SLAM 四线并行运行实现说明

## 当前实现位置

代码已经放在 `/home/zyf/online_slam`：

- `online_slam_runtime/parallel_runtime.py`：四线并行运行核心。
- `online_slam_runtime/replay.py`：新增 `run-online` 命令入口。

该实现不直接改 `/home/zyf/Public/slam` 的算法文件，只复用其中已有的 NetworkX 图构建、视觉证据索引和 QA DSG 导出逻辑。

## 四条并行线

1. **传感器回放线 `sensor_replay`**
   - 从数据集 `sync/alignment.csv` 按帧读取前视 RGB、后视 RGB、深度、雷达等输入。
   - 同一帧会同时分发给位姿线、物体线、拓扑线，并把原始传感器包发给后端。

2. **cuVSLAM 位姿线 `cuvslam_pose`**
   - 支持 `track`、`trajectory`、`synthetic` 三种模式。
   - `track` 读取 prepared 数据目录里的 `track.csv`，用于复用已有 cuVSLAM 对齐结果。
   - `trajectory` 读取 cuVSLAM replay 输出目录里的 `trajectory.csv`，优先用 `front_recorded_frame_index + 1` 匹配 cuVSLAM `frame_id`，避免 Jetson replay 时间戳和 ZED 图像时间戳混用；summary 会记录 `final_landmarks.ply`、`replay_snapshots.json` 等点云建图产物路径。
   - `svo` 直接打开数据集里的 `zed/zed.svo2`，在线调用 `tracker.track(...)` 生成位姿，同时在运行结束时写出 `trajectory.csv`、`final_landmarks.ply`、`replay_snapshots.json`。
   - `synthetic` 只用于框架测试，会生成直线路径。

3. **YOLO/SAM/3D Box 物体线 `yolo_sam_object`**
   - 支持 `light`、`real`、`nav-contents` 三种模式。
   - `light` 用轻量观测验证并行链路。
   - `real` 调用现有 SLAM 中的 YOLO -> SAM -> depth point cloud -> Object3D 单帧链路，输出真实 3D box、`object3d_track_id`、点云采样和 metadata。
   - `nav-contents` 从已有 `nav_graph_contents.json` 回放真实离线结构，用来验证真实数据结构是否能被在线后端消费。

4. **TopoSLAM 拓扑线 `toposlam`**
   - 支持 `light`、`descriptor`、`nav-contents` 三种模式。
   - `light` 用路线窗口生成在线拓扑节点，例如 `node_0`、`node_1`。
   - `descriptor` 复用现有 SLAM 的 OPR descriptor + `CurrentNode/Topomap` 状态机，在线维护 topo node。
   - `nav-contents` 从已有 `nav_graph_contents.json` 回放 topo 标签。

5. **图维护与 QA 后端 `graph_backend_semantic_qa`**
   - 后端等待同一个 `sequence_index` 的传感器包、位姿包、物体包、拓扑包全部到齐。
   - 到齐后融合为标准 payload，写入 NetworkX 导航语义图。
   - 同步维护视觉证据索引、mapping events，并导出 QA 使用的 `final_dsg.json`。
   - 可用 `--enable-topology-hierarchy` 调用 gemma4/Ollama 生成 topo 描述、语义区域和三层层级，再重新导出 `final_dsg.json`。

## 数据调用关系

每一帧以 `sequence_index` 作为同步键：

```text
sensor_replay
  ├── pose_queue   -> cuvslam_pose   -> backend_queue
  ├── topo_queue   -> toposlam       -> topology_cache -> backend_queue
  ├── object_queue -> yolo_sam_object -> backend_queue
  └── sensor_frame ------------------> backend_queue

cuvslam_pose 同时写 pose_cache
yolo_sam_object 在 real 模式下会读取 pose_cache 和 topology_cache
toposlam 在 descriptor 模式下维护自己的 CurrentNode/Topomap 状态

graph_backend 按 sequence_index 等待四类数据齐全后再融合
```

后端不会只拿一部分数据生成地图。如果结束时仍有未配齐的帧，会记录为 `incomplete_frames`，命令返回非零退出码。

## 输出内容

运行后会生成：

- `online_run_summary.json`：本次运行统计。
- `online_runtime_events.jsonl`：可选事件日志，记录四线之间每个 packet。
- `semantic_map/nav_graph.pkl`：NetworkX 图。
- `semantic_map/nav_graph_contents.json`：图内容 JSON。
- `semantic_map/nav_graph_stats.json`：图统计。
- `semantic_map/visual_evidence/indexes/visual_index.json`：图片证据索引。
- `semantic_map/qa_dsg/final_dsg.json`：QA 核心结构。
- `semantic_map/qa_dsg/live_dsg.json`：运行中的 QA 结构快照。

## 运行命令

小样本测试用于检查四线同步。因为默认会删除少于 6 个 waypoint 的 topo，12 帧短样本的最终 QA DSG 可能为空，这是规则导致的正常结果：

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime run-online \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --output /home/zyf/online_slam/outputs/four_line_smoke \
  --max-frames 12 \
  --no-sleep \
  --event-log \
  --flush-every 4
```

全量测试用于检查最终图和 QA DSG：

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime run-online \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --output /home/zyf/online_slam/outputs/four_line_full \
  --no-sleep
```

真实物体线单帧测试：

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime run-online \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --output /home/zyf/online_slam/outputs/real_object_one_frame \
  --max-frames 1 \
  --no-sleep \
  --object-mode real \
  --topology-mode light \
  --topology-min-waypoints 0 \
  --device cuda:0 \
  --yolo-device cuda:0 \
  --sam-device cuda:0
```

真实物体线 + descriptor 拓扑线组合测试：

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime run-online \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --output /home/zyf/online_slam/outputs/real_object_descriptor_topo_two_frames \
  --max-frames 2 \
  --no-sleep \
  --object-mode real \
  --topology-mode descriptor \
  --topology-min-waypoints 0 \
  --prepared-dir /home/zyf/Public/slam/outputs/llm_scene_description_full_test3/prepared \
  --device cuda:0 \
  --yolo-device cuda:0 \
  --sam-device cuda:0
```

已有真实离线结构回放测试：

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime run-online \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --output /home/zyf/online_slam/outputs/regression_nav_contents \
  --max-frames 24 \
  --no-sleep \
  --object-mode nav-contents \
  --topology-mode nav-contents \
  --nav-contents /home/zyf/Public/slam/outputs/llm_scene_description_full_test3/semantic_map/nav_graph_contents.json \
  --topology-min-waypoints 0
```

cuVSLAM 轨迹模式测试：

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime run-online \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --output /home/zyf/online_slam/outputs/pose_trajectory_smoke \
  --max-frames 12 \
  --no-sleep \
  --pose-mode trajectory \
  --cuvslam-dir /home/zyf/Public/slam/outputs/llm_scene_description_full_test3/cuvslam \
  --topology-min-waypoints 0
```

cuVSLAM SVO2 直接运行测试需要先加载原 SLAM 的 ZED/cuVSLAM 动态库环境：

```bash
cd /home/zyf/online_slam
source /home/zyf/Public/slam/scripts/env.sh
python -m online_slam_runtime run-online \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --output /home/zyf/online_slam/outputs/pose_svo_one_frame \
  --max-frames 1 \
  --no-sleep \
  --pose-mode svo \
  --object-mode light \
  --topology-mode light \
  --topology-min-waypoints 0 \
  --cuvslam-dir /home/zyf/online_slam/outputs/pose_svo_one_frame/cuvslam \
  --cuvslam-snapshot-stride 1 \
  --cuvslam-max-snapshot-points 200
```

启用 topo 语义区域和三层层级测试：

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime run-online \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --output /home/zyf/online_slam/outputs/hierarchy_nav_contents \
  --max-frames 24 \
  --no-sleep \
  --object-mode nav-contents \
  --topology-mode nav-contents \
  --nav-contents /home/zyf/Public/slam/outputs/llm_scene_description_full_test3/semantic_map/nav_graph_contents.json \
  --topology-min-waypoints 0 \
  --enable-topology-hierarchy \
  --topology-hierarchy-model gemma4:12b \
  --topology-hierarchy-max-images 3
```

## 当前验证结果

已用 `dataset_test3` 跑过 12 帧冒烟测试：

- 传感器帧：12
- 位姿包：12
- 物体包：12
- 拓扑包：12
- 融合 payload：12
- 未完整帧：0
- worker 错误：0

说明四线并行、跨线程队列、按帧同步、NetworkX 图写入、视觉索引和 QA DSG 导出链路已经跑通。

也用默认参数跑过一次 241 帧全量测试：

- 传感器帧：241
- 位姿包：241
- 物体包：241
- 拓扑包：241
- 融合 payload：241
- 保留 waypoint：60
- 未完整帧：0
- QA DSG：57 个 waypoint、56 个 object、4 个 topology、446 条 edge
- 总耗时：约 6.35 秒

默认 `topology_min_waypoints=6` 会删除 waypoint 过少的拓扑节点；轻量拓扑窗口默认设为 48，避免在线抽样后所有 demo 拓扑节点都低于 6 个 waypoint。

真实模式验证：

- `pose-mode=svo`：1 帧测试通过，位姿线直接打开 `zed.svo2` 调用 cuVSLAM，输出 1 条 trajectory、310 个 final landmarks、1 个 snapshot。
- `pose-mode=trajectory`：12 帧测试通过，位姿线读取 cuVSLAM `trajectory.csv`，按 recorded frame index 匹配到 cuVSLAM frame id，summary 记录点云/快照文件路径。
- `object-mode=real, topology-mode=light`：1 帧测试通过，YOLO/SAM/Object3D 真实链路生成 3 条 raw observation，最终 2 个 object。
- `object-mode=light, topology-mode=descriptor`：4 帧测试通过，OPR descriptor + `CurrentNode/Topomap` 拓扑线可以在线产出 topo label。
- `object-mode=real, topology-mode=descriptor`：2 帧组合测试通过，四线全部产包并融合，`incomplete_frames=0`。
- `object-mode=nav-contents, topology-mode=nav-contents`：24 帧真实离线结构回放通过，最终 22 个 waypoint、2 个 object、2 个 topology。
- `--enable-topology-hierarchy`：24 帧真实离线结构回放测试通过，gemma4 生成 2 个 semantic region，QA DSG 中 `semantic_regions=2`，总耗时约 39.41 秒。

真实 descriptor 拓扑线目前会在启动时预先为 prepared dataset 计算 descriptor；如果 MinkowskiEngine 是 CPU-only，会自动退到 CPU，这一点和原 SLAM 代码一致。

## 后续替换点

当前四线并行骨架和真实 Provider 模式已经跑通。后续接真正在线传感器时，建议继续保持 Provider 协议不变：

- `PoseProvider` 替换为真实 cuVSLAM 在线输出。
- 当前 `svo` 模式已经能直接运行 SVO2/cuVSLAM；后续接真实相机流时，需要把 SVO `grab()` 换成实时 ZED 帧输入。
- `RealObjectObservationProvider` 已经能跑 YOLO + SAM + Object3D；后续可把模型初始化和帧输入换成真实相机流。
- `DescriptorTopoProvider` 已经能跑 OPR descriptor + TopoSLAM 状态机；后续需要把 descriptor 从预计算改成逐帧增量计算。

这样后端 NetworkX 存储、视觉证据、区域维护和 QA JSON 生成可以继续复用。
