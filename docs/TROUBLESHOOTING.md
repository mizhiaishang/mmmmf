# 常见问题

## 1. `torch.cuda.is_available()` 是 false

Jetson 不能直接安装普通 x86 CUDA wheel。需要安装与 JetPack 版本匹配的 NVIDIA PyTorch wheel。

## 2. `pycuvslam.cpython-310-x86_64-linux-gnu.so` 不能加载

迁移包里保留的是当前机器的 cuVSLAM Python binding 参考文件。Jetson 上需要安装对应 Jetson/aarch64 的 cuVSLAM binding 或 ZED SDK 集成版本，然后保证 `runtime/python/cuvslam` 可 import。

## 3. OPR 退回 CPU

当前测试中 MinkowskiEngine 是 CPU-only。Jetson 上可以先接受 CPU OPR 跑通；如果性能不够，再单独编译 Jetson CUDA 版 MinkowskiEngine。

## 4. Ollama 占用错误 GPU 或速度慢

Jetson 通常只有一个 GPU，不需要指定多卡。先运行：

```bash
OLLAMA_HOST=http://127.0.0.1:11434 ollama ps
```

如果模型没有常驻，执行：

```bash
./scripts/setup_ollama_gemma4.sh
```

## 5. 运行输出没有 topology

检查：

- `--topology-min-waypoints` 是否过高，默认 5。
- TopoSLAM 是否正常输出 topology packet。
- 前后 RGB、LiDAR 和 pose 时间戳是否对齐。

## 6. 物体位置乱

优先检查时间顺序和 pose 匹配：

- RGB/depth/pose 是否来自同一时间附近。
- depth 是否与前视 RGB 对齐。
- 位姿四元数顺序是否为代码期望的 wxyz。
- 数据接入层是否一次性预读后打乱了真实时间顺序。

## 7. RRD 或 HTML 没生成

最终导出才生成 RRD/HTML。检查：

- `semantic_map/nav_graph_contents.json`
- `semantic_map/object3d_tracking_summary.json`
- `rerun/semantic_topomap_replay.summary.json`
