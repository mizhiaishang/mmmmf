# 基于现有 SLAM 代码的在线化改造方案

## 1. 先说明：现有代码真实流程是什么

这份方案不是从抽象 SLAM 系统出发，而是基于当前项目 `/home/zyf/Public/slam` 的实际代码结构整理。

当前完整入口在 `semantic_topomap/cli.py` 的 `cmd_run()` 中。它按顺序执行：

1. `cmd_check()`  
   检查数据集结构。

2. `cmd_export_svo2()`  
   调用 `semantic_topomap/dataset/zed_svo2_exporter.py`，从 ZED SVO2 导出前视 RGB 和 depth。

3. `cmd_run_cuvslam()`  
   调用 `semantic_topomap/cuvslam/export_cuvslam_pointcloud_replay.py`，离线回放 SVO2，生成 `trajectory.csv`、点云快照和 cuVSLAM summary。

4. `cmd_prepare()`  
   调用 `semantic_topomap/dataset/sync_builder.py` 的 `build_track_from_svo_index()`，把 cuVSLAM 轨迹、前视 RGB、depth、后视 RGB、lidar 按时间戳对齐，生成 `prepared/track.csv`。

5. `cmd_build_map()`  
   调用 `semantic_topomap/build_map_legacy.py`。这是目前语义拓扑建图的核心。

6. `cmd_export_rerun()`  
   调用 `semantic_topomap/visualization/export_rerun_legacy.py`，导出 `.rrd` 回放。

所以当前不是在线系统，而是典型的“先生成中间文件，再批处理建图，再统一导出”的结构。

## 2. 当前核心建图代码的真实内部结构

核心类是 `semantic_topomap/build_map_legacy.py` 里的 `SemanticTopomapFusionPipeline`。

它初始化时创建了这些关键对象：

- `Topomap()`：来自 `semantic_topomap/topomap.py`，维护 topo 节点的 FAISS 特征索引和 NetworkX topo 结构。
- `CurrentNode()`：来自 `semantic_topomap/current_node.py`，维护当前正在形成的 topo node。
- `FrameSemanticPayloadBuilder`：负责 YOLO + SAM + depth + object3d_engine，生成每帧 payload。
- `InMemoryNavGraphBuilder`：负责把 payload 写入 NetworkX 图。
- `VisualEvidenceStore`：负责保存 object、waypoint、topology 图片索引。
- `QaDsgRecorder`：负责在线事件 `mapping_events.jsonl` 和轻量 `live_dsg.json`。

但是注意：虽然名字里有 `InMemory` 和 `QaDsgRecorder`，当前主流程仍然是离线批处理。

当前 `run()` 的真实顺序是：

1. 对所有帧调用 `process_frame()`。
2. 每帧生成 payload，并记录 object candidate 和 QA frame event。
3. 所有帧结束后，才做 object3d tracking summary。
4. 再做消失过滤、稳定物体过滤。
5. 再做 waypoint sampling。
6. 再把筛选后的 payload 写入 NetworkX。
7. 再生成 waypoint/topology 图片索引。
8. 再剪掉 waypoint 数小于 6 的 topo。
9. 再调用 VLM 生成 topo 中文描述。
10. 再聚类生成 L2/L3 semantic region。
11. 最后导出 `final_dsg.json`、HTML、Rerun。

也就是说，当前“在线化”的最大难点不是加线程，而是把这些批处理后处理逻辑拆成增量状态机。

## 3. 当前每帧 payload 是怎么来的

`SemanticTopomapFusionPipeline.process_frame()` 做了以下事情：

1. 从 `track.csv` 读取当前帧的时间戳、pose、front image、lidar。
2. 读取前视 RGB。
3. 读取 lidar。
4. 调用 YOLO：

```python
yolo_results = self.model(test_img, device=self.yolo_device)
result = yolo_results[0]
```

5. 读取 recorded depth，或者使用 DepthAnything + LiDAR fallback。
6. 从 OPR 数据集取当前帧 descriptor：

```python
query_descriptor = self.descriptors[frame_idx].astype("float32")
```

7. 用 `Topomap.locate_node()` 和 `CurrentNode` 判断当前帧属于哪个 topo node。
8. 最后调用 `FrameSemanticPayloadBuilder.build()`。

`FrameSemanticPayloadBuilder.build()` 内部会继续调用：

- `UltralyticsResultAdapter`：把 YOLO 输出转成 object3d_engine detection。
- `SamMaskProvider`：用 SAM 生成 mask。
- `CodeMadePayloadAdapter.build_frame()`：构建 object3d_engine 的 `FrameData`。
- `object3d_engine.process_frame()`：生成 3D observation、3D box、track id。

最终 payload 的核心字段是：

```python
{
    "timestamp": "...",
    "position": [x, y, z],
    "rotation": [qw, qx, qy, qz],
    "image_path": "...",
    "depth_source": "...",
    "class_node": "node_5",
    "detections": [
        {
            "class_name": "...",
            "bbox": {...},
            "confidence": 0.8,
            "global_position": [...],
            "depth": ...,
            "bbox_3d_center": [...],
            "bbox_3d_extent": [...],
            "bbox_3d_corners": [...],
            "object3d_track_id": "...",
            "support_point_count": ...,
            "mask_area": ...,
            "global_position_method": "yolo_sam_depth_pointcloud"
        }
    ]
}
```

这个 payload 是当前系统最重要的中间接口。在线化时不要推翻它，应该把它作为前三路前端汇合后的标准帧级消息。

## 4. 当前 NetworkX 是怎么存的

NetworkX 图的核心实现不在 `semantic_topomap` 里，而在：

```text
third_party/nav_tools/build_nav_graph_nx.py
```

当前 `InMemoryNavGraphBuilder.append_frame()` 最终调用的是：

```python
build_nav_graph_nx.append_payload(...)
```

`append_payload()` 的逻辑是：

1. 根据 payload 里的 `class_node` 得到 topology key。
2. `get_or_create_topology()` 创建或复用 topo node。
3. `add_waypoint_node()` 创建 waypoint node。
4. `link_waypoints()` 创建相邻 waypoint 的 temporal edge。
5. 遍历 detections：
   - 优先用 `object3d_track_id` 合并 object；
   - 如果没有 track id，则按同 topology、同 class、空间距离合并；
   - 创建或更新 object node；
   - 创建 waypoint-object 边；
   - 把原始 observation 存到 waypoint 节点里。

当前 NetworkX 节点类型是：

```text
topology
waypoint
object
semantic_region
```

核心边类型是：

```text
contains_waypoint
temporal
mounts_object
contains_topology_semantic
contains_semantic_region
```

这部分逻辑已经很适合作为在线图后端复用。在线化时应该保留 `append_payload()` 作为写图核心，而不是重新发明图结构。

## 5. 当前 visual evidence 是怎么维护的

图片索引在 `semantic_topomap/visual_evidence.py` 的 `VisualEvidenceStore` 中。

它现在做三类事情：

1. `record_object_candidates(frame_index, payload)`  
   每帧记录稳定物体候选图片，写入：

```text
visual_evidence/candidates/object_candidates.jsonl
```

2. `finalize_objects(tracking_summary)`  
   在最终 object3d tracking summary 出来后，为稳定 object 选择代表图，包括：

- `object_shape_view`
- `object_context_view`
- `median_confirmed_view`
- `first_confirmed_view`
- `last_confirmed_view`

3. `record_waypoint_image(...)` 与 `_build_topology_images(...)`  
   为 waypoint 保存图片，再从 topo 内 waypoint 图片中选择：

- `entry_view`
- `exit_view`
- `center_view`
- `object_context_view`
- `turning_view`

这个逻辑符合我们之前定的“不要评分，按角色选图”的原则。在线化时应该继续复用，只需要把 `finalize_objects()` 从“结束后一次性调用”改成“稳定物体出现后增量调用”。

## 6. 当前 LLM topo 描述和区域聚类是怎么做的

LLM 拓扑层级在：

```text
semantic_topomap/llm_topology_hierarchy.py
```

主入口是：

```python
attach_llm_topology_hierarchy(...)
```

它的流程是：

1. `build_topology_cards()` 从 `nav_graph_contents.json` 中取 topo、waypoint、object、图片索引。
2. `describe_topologies()` 逐个 topo 调用 `describe_one_topology()`。
3. `describe_one_topology()` 把 topo 的代表图传给 Ollama/Gemma4，生成：

```python
{
    "place_type": "...",
    "visual_summary_zh": "...",
    "main_objects": [...],
    "spatial_function": "...",
    "scene_keywords": [...],
    "uncertainty": "..."
}
```

4. `cluster_topologies()` 根据 topo 文本、图片特征、位置和邻接关系聚成 L2。
5. `name_regions_with_llm()` 给 L2 和 L3 命名。
6. `attach_regions_to_graph()` 把 L2/L3 semantic region 写回 NetworkX。

这部分当前完全是结束后批处理。在线化时建议拆成两个异步阶段：

- topo 稳定后，单独跑 `describe_one_topology()`；
- 每隔一段时间或 topo 数变化明显时，再跑 L2/L3 区域重聚类。

## 7. 当前 QA JSON 是怎么来的

QA 相关在：

```text
semantic_topomap/qa_dsg.py
```

里面有两套逻辑。

第一套是在线事件：

- `QaDsgRecorder.record_frame()`
- `build_live_dsg_from_events()`

它现在每帧写：

```text
qa_dsg/mapping_events.jsonl
qa_dsg/frames/frame_xxxxxx.json
qa_dsg/live_dsg.json
```

但是这个 live DSG 是基于原始 frame event 的轻量版本，不等于最终 QA 图。

第二套是最终 QA 导出：

- `export_qa_dsg_from_paths()`
- `build_qa_dsg()`

它依赖：

```text
nav_graph_contents.json
object3d_tracking_summary.json
prepared/track.csv
mapping_events.jsonl
```

最终输出：

```text
qa_dsg/final_dsg.json
qa_dsg/live_dsg.json
qa_dsg/indexes/object_text_index.json
qa_dsg/indexes/region_text_index.json
```

在线化时，不能只用 `QaDsgRecorder` 当前 live 版本，因为它还没有经过稳定物体过滤、topo 图片、VLM 描述和 semantic region。更合理的是：保留事件流，同时新增一个从当前 NetworkX 快照直接生成 QA DSG 的增量导出器。

## 8. 对你提出的四路并行结构的修正

你提出的四路是：

1. 视频输入 + cuVSLAM，维护自身信息和点云；
2. 前视 RGB + YOLO/SAM，获取 3D box；
3. 前后 RGB + 雷达进入 TopoSLAM，获得 node 和 waypoint；
4. 3D box 维护、node 语义提取、区域维护、QA JSON 生成。

这个方向是对的，但结合现有代码，建议稍微修正边界：

前三路是“观测生产者”，第四路是唯一“图写入者”。也就是说，A/B/C 不应该直接写 NetworkX，而是把消息发给第四路，由第四路统一调用 `append_payload()` 或专门的增量函数写图。

原因是当前 NetworkX 写入依赖：

- `previous_waypoint`
- topology spatial index
- waypoint spatial index
- object spatial index
- graph counters
- object3d_track_id 合并
- topology object summary refresh

如果多个线程直接写图，很容易造成 waypoint 顺序、object 合并和 topo 统计不一致。

## 9. 推荐在线系统模块设计

### 9.1 OnlineCuvslamService

基于现有：

```text
semantic_topomap/cuvslam/export_cuvslam_pointcloud_replay.py
```

现在它离线回放 SVO2 并写 `trajectory.csv`。在线化要把 while 循环封装成服务，持续输出：

```python
PosePacket = {
    "frame_id": int,
    "timestamp_ns": int,
    "position": [x, y, z],
    "rotation": [qw, qx, qy, qz],
    "tracking_status": "tracked",
    "pose_source": "cuvslam",
    "pointcloud_chunk_ref": "pointcloud/chunk_000123.ply",
}
```

点云不要直接放进 NetworkX，只保存 chunk 路径和轻量统计。

### 9.2 OnlineObjectObservationService

基于现有：

```text
FrameSemanticPayloadBuilder
object3d_engine.process_frame()
UltralyticsResultAdapter
SamMaskProvider
```

这一部分应该继续用当前 YOLO + SAM + depth + object3d_engine 链路。

但建议拆成两层：

1. 前端检测层：只做 YOLO/SAM 和单帧 observation。
2. 后端稳定层：维护 object3d track、稳定物体、消失过滤。

短期为了最小改动，可以先保留 `FrameSemanticPayloadBuilder.build()`，让它继续输出完整 payload。后续再把 `_estimate_object3d_observations()` 拆成可独立运行的在线 worker。

### 9.3 OnlineTopoSlamService

基于现有：

```text
Topomap
CurrentNode
OPR PlaceRecognitionPipeline
ITLPCampus descriptor 输入
```

现在最大离线依赖是：

```python
self.descriptors = np.concatenate(descriptors, axis=0)
query_descriptor = self.descriptors[frame_idx]
self.db_dataset[frame_idx]
```

也就是说，当前 topo 判断不是在线算一帧 descriptor，而是先对整个 prepared dataset 建 descriptor。

在线化必须把 `setup()` 里的 batch descriptor 构建改成单帧 descriptor 推理：

```python
descriptor = opr_model({
    "front_cam": current_front,
    "back_cam": current_back,
    "lidar": current_lidar,
})["final_descriptor"]
```

然后复用当前 `Topomap.locate_node()` 和 `CurrentNode.leaving_current()` 逻辑，输出：

```python
TopoPacket = {
    "frame_id": int,
    "timestamp_ns": int,
    "class_node": "node_5",
    "topology_state": "tentative|stable",
    "descriptor": "...可选外部路径...",
    "place_feature_ref": "features/frame_000123.npy"
}
```

### 9.4 OnlineGraphBackend

这是在线系统的核心新模块。

它接收：

- `PosePacket`
- `ObjectObservationPacket` 或完整 payload
- `TopoPacket`
- image/depth/lidar refs

然后组装成当前 `append_payload()` 能接受的标准 payload。

建议新建：

```text
semantic_topomap/online/graph_backend.py
```

核心类：

```python
class OnlineGraphBackend:
    def __init__(self, cfg): ...
    def ingest_payload(self, frame_idx: int, payload: dict) -> dict: ...
    def flush_live_outputs(self) -> None: ...
    def finalize(self) -> dict: ...
```

`ingest_payload()` 内部优先复用：

```python
self.nav_builder.append_frame(payload, frame_idx)
self.visual_evidence.record_object_candidates(frame_idx, payload)
self.visual_evidence.record_waypoint_image(...)
self.qa_dsg_recorder.record_frame(frame_idx, payload)
```

但注意：当前 `append_frame()` 会每个 payload 都创建 waypoint。在线版本应该先加入 waypoint sampling 判断，再决定是否调用 `append_frame()`。

## 10. 在线化后的推荐数据流

```text
传感器输入
  |
  |-- A. cuVSLAM worker
  |      输出 PosePacket + pointcloud chunk
  |
  |-- B. YOLO/SAM/object observation worker
  |      输出 detection/mask/3D observation
  |
  |-- C. TopoSLAM worker
  |      输出 class_node/topo 状态/place descriptor
  |
  v
FrameSynchronizer
  |
  v
标准 payload
  |
  v
OnlineGraphBackend
  |
  |-- NetworkX graph: nav_graph.pkl / 内存 graph
  |-- visual_evidence/
  |-- mapping_events.jsonl
  |-- live_dsg.json
  |-- final_dsg.json
```

关键是 `FrameSynchronizer`。它取同一时间窗口内的 pose、front RGB、back RGB、lidar、depth、detection、topo label，组成当前系统已经认识的 payload 格式。

## 11. 在线版本中 NetworkX 应该怎么维护

继续使用当前 `build_nav_graph_nx.new_nav_graph()` 创建图。

继续使用当前节点：

```text
topology
waypoint
object
semantic_region
```

继续使用当前边：

```text
contains_waypoint
temporal
mounts_object
contains_topology_semantic
contains_semantic_region
```

但需要增加几个状态字段：

### topology node 增加

```python
{
    "online_state": "tentative|stable|archived",
    "waypoint_count": int,
    "last_caption_frame": int,
    "caption_status": "pending|running|done|failed",
}
```

### object node 增加

```python
{
    "online_state": "observed|stable|suspected_missing|removed",
    "last_stability_update_frame": int,
    "visual_description_status": "none|pending|done",
}
```

### graph.graph 增加

```python
{
    "online": {
        "last_frame_id": int,
        "last_live_export_time": "...",
        "last_region_update_frame": int,
        "producer_status": {...}
    }
}
```

这些字段不会破坏现有导出逻辑，但能支持在线状态管理。

## 12. 必须从批处理改成增量的部分

### 12.1 `track.csv` 依赖

当前 `process_frame()` 强依赖 `track_csv`。在线化时应把：

```python
position_get(self.track_csv, frame_idx)
```

替换为 `PosePacket`。

### 12.2 OPR descriptor 批量构建

当前 `setup()` 一次性对整个 `ITLPCampus` 建 descriptors。在线化要改成单帧 descriptor。

这是 TopoSLAM 在线化的第一关键点。

### 12.3 object3d 后处理

当前稳定物体是在所有帧结束后才通过：

```python
export_tracking_summary()
_apply_object3d_disappearance_filter()
_filter_payloads_for_nav_graph()
```

在线化要改成周期性状态更新。

建议：

- 每帧继续 `object3d_engine.process_frame()`；
- 每 N 帧导出一次 object3d state；
- 对满足连续观测数的 object 标记为 stable；
- 对疑似消失的 object 标记 suspected_missing；
- 不立刻硬删除，等连续 revisit miss 后再 archived/remove。

### 12.4 waypoint sampling

当前 `_sample_waypoint_payloads()` 需要完整 payload 列表。在线化应改成：

```python
should_keep_waypoint(last_kept_payload, current_payload)
```

规则继续沿用当前配置：

- `waypoint_min_distance_m`
- `waypoint_min_yaw_deg`
- `waypoint_keep_topology_change`

### 12.5 topology pruning

当前结束后直接删除 waypoint 少于 6 的 topo。

在线化不建议一开始就写入 QA 主图。建议：

- topo waypoint 数小于 6：`tentative`
- 达到 6：`stable`
- 长时间没有增长且仍小于 6：合并到邻近 stable topo 或 archived

这样不会在在线 QA 中出现无意义的小 topo。

### 12.6 LLM topo caption

当前 `attach_llm_topology_hierarchy()` 是全量阻塞。

在线化应拆成任务队列：

```text
topology_stable -> enqueue describe_one_topology
caption_done -> update topology node
periodic -> cluster_topologies + name_regions_with_llm
```

LLM 调用必须异步，不能阻塞 SLAM 主循环。

### 12.7 final QA DSG

当前 `export_qa_dsg_from_paths()` 依赖文件路径。在线化建议新增：

```python
export_qa_dsg_from_graph_snapshot(
    graph,
    visual_index,
    tracking_summary,
    output_dir,
)
```

短期可以继续定期写 `nav_graph_contents.json`，再调用现有 `export_qa_dsg_from_paths()`，这样改动最小。

## 13. 建议的最小可行在线版本

第一版不要一次重写全部算法。建议分三阶段。

### 阶段一：伪在线

目标：不改算法，只改执行方式。

做法：

- 仍然从数据集读帧；
- 每帧调用现有 `process_frame()`；
- 但不再等全部结束才写 `live_dsg.json`；
- 每隔 N 帧写一次：
  - `mapping_events.jsonl`
  - `live_dsg.json`
  - 当前 `nav_graph.pkl`
  - 当前 `nav_graph_contents.json`

这一阶段主要验证在线存储结构。

### 阶段二：半在线

目标：把后处理拆成周期更新。

做法：

- `OnlineGraphBackend` 每帧接收 payload；
- 在线 waypoint sampling；
- stable object 周期更新；
- stable topo 周期更新；
- LLM topo caption 异步；
- QA DSG 每 5-10 秒刷新。

这一阶段仍可使用 prepared 数据集模拟实时输入。

### 阶段三：真在线

目标：替换 `track.csv` 和离线 prepared 依赖。

做法：

- cuVSLAM 直接输出 pose；
- 前视 RGB 直接进入 YOLO/SAM；
- 前后 RGB + lidar 直接进入 OPR descriptor；
- FrameSynchronizer 按时间戳组帧；
- GraphBackend 只消费实时 packet。

这是最终形态。

## 14. 四个并行部分的最终落地方式

### 并行部分 A：cuVSLAM

代码基础：

```text
semantic_topomap/cuvslam/export_cuvslam_pointcloud_replay.py
```

要改：

- 把文件输出型循环改成可 yield 的 `OnlineCuvslamService`；
- 输出 pose packet；
- 点云按 chunk 写外部文件；
- NetworkX 只保存 `pointcloud_ref`。

### 并行部分 B：YOLO/SAM/object3d observation

代码基础：

```text
FrameSemanticPayloadBuilder
third_party/object3d_engine
```

要改：

- 保留 `FrameSemanticPayloadBuilder.build()` 作为短期接口；
- 后续拆出 `OnlineObjectObservationWorker`；
- 输出 detection + mask + 3D observation；
- 图片 candidate 立即进入 `VisualEvidenceStore.record_object_candidates()`。

### 并行部分 C：TopoSLAM

代码基础：

```text
Topomap
CurrentNode
OPR PlaceRecognitionPipeline
```

要改：

- 把 descriptor 从全量预计算改成单帧计算；
- 继续用 `Topomap.locate_node()`；
- 继续用 `CurrentNode.leaving_current()`；
- 输出 `class_node`，作为 payload 的 topology key。

### 并行部分 D：OnlineGraphBackend

代码基础：

```text
InMemoryNavGraphBuilder
build_nav_graph_nx.append_payload
VisualEvidenceStore
QaDsgRecorder
llm_topology_hierarchy
qa_dsg
```

要改：

- 统一接收前三路消息；
- 组装标准 payload；
- 在线 waypoint sampling；
- 调用 `append_payload()` 写 NetworkX；
- 周期导出 live graph 和 live DSG；
- topo 稳定后异步调用 VLM；
- 周期维护 L2/L3 semantic region；
- 结束时导出 final DSG。

## 15. 我建议优先尝试的改进

### 改进 1：先新增 online 模块，不直接改 legacy 主流程

建议新建：

```text
semantic_topomap/online/
```

包含：

```text
messages.py
synchronizer.py
graph_backend.py
workers/cuvslam_worker.py
workers/object_worker.py
workers/toposlam_worker.py
exporters.py
```

这样不会破坏当前已经能跑通的离线流程。

### 改进 2：把标准 payload 固定为唯一融合接口

不要让每个 worker 都写图。所有 worker 最终都汇成当前 `FrameSemanticPayloadBuilder` 输出的 payload 格式。

这能最大限度复用：

- `append_payload()`
- `VisualEvidenceStore`
- `QaDsgRecorder`
- `export_qa_dsg_from_paths()`
- 现有 HTML/Rerun 导出器

### 改进 3：把 LLM 全部异步化

LLM/VLM 不属于实时前端。建议用队列：

```text
SemanticJobQueue
  - describe_topology
  - describe_object
  - refresh_region_hierarchy
  - export_live_dsg
```

主图只写状态：

```python
"caption_status": "pending"
```

等任务完成后再更新节点。

### 改进 4：live DSG 和 final DSG 分层

在线运行中应该有三类文件：

```text
mapping_events.jsonl      # 全量事件流，可回放
live_dsg.json             # 当前稳定快照，供 QA 使用
final_dsg.json            # 结束时完整图
```

`live_dsg.json` 不需要每帧完整重写，可以 3-10 秒刷新一次。

### 改进 5：NetworkX 只保存轻量结构

不要把图片、mask、点云直接塞进 graph。Graph 里只放：

- node id；
- pose；
- bbox；
- class；
- track id；
- image id；
- 外部文件路径；
- 少量统计字段。

大文件全部放：

```text
visual_evidence/
pointcloud_chunks/
masks/
features/
```

## 16. 最推荐的第一步代码改造

第一步建议只做一个“在线后端壳”，不动 cuVSLAM 和 OPR 的底层算法：

1. 新建 `semantic_topomap/online/graph_backend.py`。
2. 把 `InMemoryNavGraphBuilder`、`VisualEvidenceStore`、`QaDsgRecorder` 包进去。
3. 从 prepared 数据集逐帧模拟实时输入。
4. 每帧生成 payload 后，立即做：

```python
backend.ingest_payload(frame_idx, payload)
```

5. 每隔 N 秒导出：

```text
nav_graph.pkl
nav_graph_contents.json
qa_dsg/live_dsg.json
visual_evidence/indexes/visual_index.json
```

6. 结束后仍调用现有 final 流程，保证结果和离线版本一致。

这个阶段最小、风险最低，也最容易比较“在线壳”和当前离线结果是否一致。

## 17. 结论

基于当前代码，在线化不应该重写所有算法。最合理的路径是：

```text
保留 payload 格式
保留 build_nav_graph_nx.append_payload()
保留 VisualEvidenceStore
保留 QaDsgRecorder
保留 llm_topology_hierarchy 的核心函数
新增在线 worker、同步器和 OnlineGraphBackend
```

真正需要重构的是三个离线依赖：

1. `track.csv` 变成 cuVSLAM pose packet；
2. OPR 全量 descriptor 变成单帧 descriptor；
3. 全局后处理变成周期性增量状态更新。

这样改动符合第一性原理：实时前端只产生观测，后端统一维护图结构，LLM 异步做语义增强，QA JSON 从稳定图快照中生成。

## 18. 当前已落地的数据集实时回放入口

已在本目录新增独立回放器：

```text
online_slam_runtime/replay.py
scripts/replay_dataset_test3.sh
DATASET_REALTIME_REPLAY.md
```

它面向 `/home/zyf/Desktop/dataset_test3`，读取 `sync/timeline.json` 和 `sync/alignment.csv`，按原始录制时间重新发送数据。

两种主要模式：

```text
frame  模式：每 0.5 秒发送一个 sensor_frame，同步包含 front RGB、rear RGB、depth、LiDAR。
stream 模式：拆成 front_rgb、rear_rgb、depth、lidar_scan 独立事件，并按各自真实采集时间排序发送。
cuvslam 模式：按 zed_svo_index.csv 发送 3600 个 cuvslam_frame，专门喂 SVO2/cuVSLAM。
all   模式：同时发送 cuvslam_frame 和 2Hz sensor_frame，用来模拟完整在线输入。
```

验证命令：

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime summary --dataset /home/zyf/Desktop/dataset_test3 --mode frame
python -m online_slam_runtime replay --dataset /home/zyf/Desktop/dataset_test3 --mode frame --speed 1.0
python -m online_slam_runtime replay --dataset /home/zyf/Desktop/dataset_test3 --mode cuvslam --speed 1.0
```

当前输出是 JSONL 消息，默认只传文件路径引用，便于后端在线读取；也支持 `--tcp`、`--udp`、`--http`、`--jsonl` 和 `--inline-media`。下一步把 `Publisher` 换成真实 `FrameSynchronizer` / `OnlineGraphBackend` 的输入队列，就可以把这个数据集当成实时传感器源接入后端。

注意：cuVSLAM 不使用 2Hz 的 `sensor_frame`。它应当消费 `cuvslam_frame`，从 `zed/zed.svo2` 中按 `recorded_frame_index` 读取连续 ZED 帧并输出 pose；后端同步帧再用 `zed_image_timestamp_ns` 或最近邻策略拿到对应 pose。
