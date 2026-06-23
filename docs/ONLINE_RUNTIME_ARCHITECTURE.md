# 在线算法运行逻辑

在线系统分为四条并行线：

1. `cuvslam_pose_process`
   - 高频读取 ZED/SVO/视频流。
   - 维护自身位姿、轨迹和点云。
   - 后端只需要语义帧附近的 pose，不需要消费所有高频 pose。

2. `object3d_process`
   - 默认 1Hz 读取前视 RGB 和真实 depth。
   - 使用最近 pose。
   - 执行 YOLO -> SAM -> depth point cloud -> 3D box。
   - 输出每帧 raw object observations。

3. `toposlam_process`
   - 默认 1Hz 读取前后 RGB、LiDAR 和最近 pose。
   - 使用 OPR/TopoSLAM 逻辑得到 topology node 与 waypoint。
   - 输出当前拓扑节点状态。

4. `graph_backend`
   - 接收完整语义帧包。
   - 实时维护 NetworkX 图、object 过滤、waypoint 采样、topology 生命周期。
   - 稳定 topology 异步生成短语义描述。
   - 最终统一生成 semantic hierarchy、QA DSG、HTML 和 RRD。

## 关键策略

- 语义主线默认 1Hz，避免 Jetson 上 YOLO/SAM/OPR 同时过载。
- topo caption 使用稳定节点缓存，同一个 topo 尽量只调用一次 VLM。
- 中间不生成 RRD，过程只保存必要视觉证据，最终统一生成 HTML/RRD。
- topology 过滤默认 `min_waypoints=5`，删除 topology 时不删除 waypoint。
