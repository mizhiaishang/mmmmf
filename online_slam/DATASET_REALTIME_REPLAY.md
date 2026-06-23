# Dataset Realtime Replay

这个目录里的回放器用于把 `/home/zyf/Desktop/dataset_test3` 按录制时间重新播放成在线数据流。

默认行为是读取：

- `sync/timeline.json`
- `sync/alignment.csv`
- `zed/zed.svo2`
- `zed/zed_svo_index.csv`
- `front_camera/rgb/*.png`
- `rear_camera/rgb/*.png`
- `depth/*.png`
- `lidar/scans/*.bin`

## 查看时间轴

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime summary \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --mode frame
```

## 实时回放同步帧

`frame` 模式每 0.5 秒发送一个融合后的同步帧，包含前视图、后视图、深度图、雷达 scan 的文件引用和同步元数据。

```bash
cd /home/zyf/online_slam
python -m online_slam_runtime replay \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --mode frame \
  --speed 1.0 \
  --jsonl outputs/dataset_test3_replay.jsonl
```

## cuVSLAM 输入回放

cuVSLAM 不应该吃 2Hz 的同步帧。它需要完整的 ZED/SVO2 连续帧流，所以这里提供 `cuvslam` 模式：按 `zed/zed_svo_index.csv` 的 3600 帧时间轴发送 `cuvslam_frame` 事件。事件里包含 `zed/zed.svo2` 路径、`recorded_frame_index`、`zed_frame_id` 和 `zed_image_timestamp_ns`。

```bash
python -m online_slam_runtime replay \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --mode cuvslam \
  --speed 1.0 \
  --tcp 127.0.0.1:9100
```

下游 cuVSLAM worker 应该打开一次 `svo.path`，然后按 `cuvslam.recorded_frame_index` 顺序取帧并用 `timestamp_ns` 作为 ZED 图像时间戳调用跟踪。cuVSLAM 输出 `PosePacket` 后，再由同步器按 `zed_image_timestamp_ns` 匹配到 2Hz 的后端同步帧。

## 全量在线模拟

`all` 模式会同时发送 30Hz 左右的 `cuvslam_frame` 和 2Hz 的 `sensor_frame`。这更接近真实系统：cuVSLAM 前端持续跑，后端按同步关键帧融合 RGB、depth、LiDAR 和最近 pose。

```bash
python -m online_slam_runtime replay \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --mode all \
  --speed 1.0
```

实际接系统时，更推荐开两个进程：一个 `--mode cuvslam` 喂 cuVSLAM worker，另一个 `--mode frame` 或 `--mode stream` 喂后端同步器。后端同步器需要缓存 pose，等 cuVSLAM worker 输出的 `PosePacket` 覆盖当前 `sensor_frame` 的 `zed_image_timestamp_ns` 附近时间，再进入图后端。

## 按传感器流回放

`stream` 模式把同一同步行拆成独立的 `front_rgb`、`rear_rgb`、`depth`、`lidar_scan` 事件，并按各自记录时间排序发送。

```bash
python -m online_slam_runtime replay \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --mode stream \
  --speed 1.0 \
  --tcp 127.0.0.1:9000
```

## 快速验证

不等待真实时间，直接生成前 8 个事件：

```bash
python -m online_slam_runtime replay \
  --dataset /home/zyf/Desktop/dataset_test3 \
  --mode stream \
  --no-sleep \
  --max-events 8 \
  --jsonl outputs/replay_smoke.jsonl
```

## 输出说明

每条消息都是一行 JSON。默认发送文件路径引用，字段里会带：

- `event_type`: `sensor_frame` 或 `sensor_stream`
- `cuvslam_frame`: ZED/SVO2 连续帧事件，专门喂 cuVSLAM worker
- `timestamp_ns`: 原始录制时间戳
- `recording_elapsed_s`: 相对第一条回放消息的录制时间
- `sync_id`: `alignment.csv` 的同步行号
- `assets` 或 `asset`: 对应传感器文件路径
- `sync`: 前后相机相对同步时间偏差
- `lidar`: 雷达 packet 起止、数量和时间范围

如需要把文件内容也塞进消息，可以加 `--inline-media`，但实际接在线 SLAM 后端时更推荐让后端按路径读取，避免 TCP/HTTP 消息过大。
