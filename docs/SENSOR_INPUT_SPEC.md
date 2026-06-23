# 传感器输入约定

真实在线部署时，只有传感器接入层可以直接读取设备或数据集。后续算法只消费事件包，不直接读原始数据集。

## 时间同步

- 所有输入必须带纳秒级时间戳。
- `cuvslam_pose_process` 高频运行并维护 pose buffer。
- `object3d_process` 和 `toposlam_process` 默认每 1 秒取一组完整语义帧。
- 语义帧使用最近时间戳 pose；如果 pose 延迟，应该等待短时间而不是用错误顺序的数据。

## 必需输入

- ZED/SVO/视频连续帧：给 cuVSLAM。
- 前视 RGB：给 YOLO/SAM 和 TopoSLAM。
- 前视 depth：给 3D box。
- 后视 RGB：给 TopoSLAM。
- LiDAR：给 TopoSLAM/OPR descriptor。
- 相机内参和外参：3D box 和投影必需。

## 语义帧事件应包含

- `sequence_index`
- `timestamp_ns`
- `front_rgb`
- `front_depth`
- `rear_rgb`
- `lidar`
- `pose` 或可通过 pose buffer 查到的 pose timestamp
- `camera_intrinsics`

## 输出包

- `PosePacket`：位姿、四元数、轨迹状态。
- `ObjectPacket`：2D detection、mask、3D bbox、类别和观测位置。
- `TopologyPacket`：topology id、waypoint、descriptor/匹配状态。
- `BackendPacket`：完整融合后的图更新事件。
