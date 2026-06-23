# 在线 SLAM 简略改造方案

## 目标

把当前离线 SLAM 流程改成在线运行形式：传感器持续输入，系统持续更新 NetworkX 语义拓扑图，并周期性输出可用于 QA 的 `live_dsg.json`，结束时输出完整 `final_dsg.json`。

## 核心改法

### 1. 保留现有 payload 作为统一接口

当前 `build_map_legacy.py` 中每帧最终都会生成一个 payload，里面包含：

- 位姿；
- 图像路径；
- topo node 标签；
- YOLO/SAM/object3d 生成的物体检测；
- 3D box、track id、深度和置信度。

在线化不重新设计中间格式，而是继续使用这个 payload。前三个前端模块都只负责产生信息，最后统一汇成 payload。

### 2. 新增在线后端 `OnlineGraphBackend`

新建：

```text
semantic_topomap/online/graph_backend.py
```

这个后端负责唯一写入 NetworkX，内部复用现有：

- `InMemoryNavGraphBuilder`
- `build_nav_graph_nx.append_payload()`
- `VisualEvidenceStore`
- `QaDsgRecorder`

避免多个线程同时写图导致 object、waypoint、topo 关系混乱。

### 3. cuVSLAM 改成在线位姿服务

把现在的：

```text
semantic_topomap/cuvslam/export_cuvslam_pointcloud_replay.py
```

从“离线跑完后写 trajectory.csv”改成“持续输出 pose packet”。

输出内容包括：

- frame id；
- timestamp；
- camera pose；
- tracking status；
- 点云 chunk 路径。

NetworkX 里只存点云文件索引，不直接保存大点云。

### 4. YOLO/SAM/object3d 改成在线观测服务

短期继续复用：

```text
FrameSemanticPayloadBuilder.build()
```

它已经能完成：

- YOLO 检测；
- SAM mask；
- depth 投影；
- object3d_engine 生成 3D box 和 track id。

后续再把它拆成独立 worker。第一版先保持现有逻辑，减少改动风险。

### 5. TopoSLAM 改成单帧 descriptor 推理

当前 topo 判断依赖提前算好的全量 descriptor。在线化要改成每来一帧就根据：

- front RGB；
- back RGB；
- lidar；

实时计算当前 descriptor，然后继续使用：

- `Topomap.locate_node()`
- `CurrentNode.leaving_current()`

得到当前帧属于哪个 `class_node`。

### 6. waypoint sampling 改成在线判断

当前 waypoint sampling 是结束后对所有 payload 一次性筛选。

在线化后改成每帧判断：

- 距离是否超过阈值；
- yaw 是否变化足够；
- topo node 是否变化；
- 是否第一帧或关键帧。

只有满足条件才写入 NetworkX waypoint。

### 7. topo 小节点不再事后删除

当前 topo waypoint 少于 6 个时，最终直接删除。

在线化后改成状态管理：

```text
tentative -> stable -> archived
```

- 少于 6 个 waypoint：`tentative`
- 达到 6 个 waypoint：`stable`
- 长时间不足 6 个：合并或归档

只有 stable topo 进入 QA 主图。

### 8. LLM 语义描述异步执行

LLM/VLM 不阻塞主流程。

当 topo node 稳定后，把任务放进队列：

```text
describe_topology
name_region
refresh_region_hierarchy
describe_object_when_asked
```

Gemma4 在后台生成 topo 中文描述、区域名称和区域摘要。

### 9. QA JSON 改成周期性输出

在线运行时输出三类文件：

```text
mapping_events.jsonl
live_dsg.json
final_dsg.json
```

- `mapping_events.jsonl`：记录完整建图事件；
- `live_dsg.json`：每隔几秒刷新一次，供 QA 使用；
- `final_dsg.json`：结束时导出完整结构。

## 推荐实施顺序

1. 先新建 `semantic_topomap/online/`，不要破坏当前离线流程。
2. 先做 `OnlineGraphBackend`，用数据集模拟实时输入。
3. 把 waypoint sampling 改成在线判断。
4. 把 `VisualEvidenceStore` 接入在线图更新。
5. 加入周期性 `live_dsg.json` 导出。
6. 再拆 cuVSLAM 在线 pose 输出。
7. 再拆 TopoSLAM 单帧 descriptor。
8. 最后把 LLM topo 描述和区域维护改成异步任务队列。

## 最小第一版

第一版建议不要直接改真传感器输入，而是用现有数据集按时间顺序模拟实时播放：

```text
dataset frame -> process_frame -> payload -> OnlineGraphBackend -> live_dsg.json
```

这样可以先验证在线图维护和 QA JSON 是否正确，再逐步替换成真正的视频和传感器流。
