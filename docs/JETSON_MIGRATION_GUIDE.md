# Jetson 迁移文档

本文档说明如何把 `onlion` 在线 SLAM 迁移包部署到新的 Jetson 设备。

## 1. 包内容

迁移包根目录建议放在：

```bash
/home/jetson/onlion
```

主要目录：

- `online_slam/`：在线运行时代码。
- `slam_core/`：语义图、拓扑图、QA DSG、可视化和必要第三方代码。
- `slam_core/models/`：运行默认使用的模型权重。
- `scripts/`：安装、检查、Ollama 和测试脚本。
- `configs/`：默认配置和传感器输入约定。
- `reference/`：已验证结果和源 requirements。

本包是复制出来的迁移包，不依赖原机器的 `/home/zyf/Public/slam` 或 `/home/zyf/online_slam`。

## 2. Jetson 基础环境

建议：

- Ubuntu/JetPack：使用与设备匹配的稳定 JetPack。
- Python：3.10 优先。
- CUDA/cuDNN/TensorRT：随 JetPack 安装。
- ZED SDK/cuVSLAM：按 Jetson 架构安装。

先安装系统依赖：

```bash
cd /home/jetson/onlion
./scripts/install_jetson_env.sh
```

注意：Jetson 的 PyTorch 必须安装 NVIDIA 提供的 JetPack 匹配 wheel。不要直接用普通 `pip install torch torchvision` 作为最终环境。

推荐流程：

```bash
cd /home/jetson/onlion
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# 按 NVIDIA 官方 JetPack 文档安装 torch/torchvision 后：
SKIP_TORCH_CHECK=1 ./scripts/install_jetson_env.sh
```

## 3. cuVSLAM/ZED

当前包中保留了原机器的 cuVSLAM Python binding 作为结构参考，但其中 `.so` 是 x86_64，不保证能在 Jetson/aarch64 上直接使用。

Jetson 上需要：

1. 安装 ZED SDK。
2. 安装或编译 Jetson/aarch64 对应的 cuVSLAM Python binding。
3. 确保以下 import 可用：

```bash
python - <<'PY'
import pyzed.sl as sl
import cuvslam
print("zed/cuvslam ok")
PY
```

如果暂时只跑已有 `trajectory.csv` replay，可以用 `--pose-mode track` 或 `--pose-mode trajectory`，不必立即启用 SVO 实时 cuVSLAM。

## 4. Ollama 和 VLM

安装并加载 `gemma4:12b`：

```bash
cd /home/jetson/onlion
./scripts/setup_ollama_gemma4.sh
```

检查：

```bash
OLLAMA_HOST=http://127.0.0.1:11434 ollama ps
```

在线算法默认使用：

```bash
TOPOLOGY_HIERARCHY_MODEL=gemma4:12b
OLLAMA_HOST=http://127.0.0.1:11434
```

## 5. 环境检查

```bash
cd /home/jetson/onlion
source .venv/bin/activate
./scripts/check_env.sh
```

重点看：

- `torch cuda_available=True`
- `ultralytics` 可 import
- `segment_anything` 可 import
- `semantic_topomap.llm_topology_hierarchy` 可 import
- `build_nav_graph_nx` 可 import
- 模型文件都存在

## 6. 数据集 replay 验证

先用数据集跑通，再接真实传感器。

命令模板：

```bash
cd /home/jetson/onlion
source .venv/bin/activate

DATASET=/path/to/dataset_test7 \
PREPARED_DIR=/path/to/prepared \
CUVSLAM_DIR=/path/to/cuvslam \
GPU_ID=0 \
SEMANTIC_FRAME_HZ=1.0 \
./online_slam/scripts/run_online_gpu_resident.sh
```

如果只做短测试：

```bash
MAX_FRAMES=80 DATASET=/path/to/dataset_test7 PREPARED_DIR=/path/to/prepared CUVSLAM_DIR=/path/to/cuvslam \
  ./online_slam/scripts/run_online_gpu_resident.sh
```

输出会写到：

```text
outputs/online_run_YYYYMMDD_HHMMSS/
```

关键产物：

- `online_run_summary.json`
- `semantic_map/nav_graph_contents.json`
- `semantic_map/object3d_tracking_summary.json`
- `semantic_map/qa_dsg/final_dsg.json`
- `semantic_map/nav_graph_visualization_3d.html`
- `semantic_map/object3d_global_map.html`
- `rerun/semantic_topomap_replay.rrd`

## 7. 真实传感器接入

真实在线系统只允许传感器接入层读取设备；后续算法只消费事件包。

三条前端线：

1. cuVSLAM 高频线
   - 输入：连续 ZED/SVO/视频。
   - 输出：pose、trajectory、landmarks/pointcloud。

2. 物体线，默认 1Hz
   - 输入：前视 RGB、真实 depth、最近 pose。
   - 输出：YOLO/SAM/3D box object observations。

3. TopoSLAM 线，默认 1Hz
   - 输入：前后 RGB、LiDAR、最近 pose。
   - 输出：waypoint、topology node。

后端线：

- 收到完整语义帧包后实时更新 NetworkX。
- 维护 object 过滤、waypoint 采样、topology 生命周期。
- 稳定 topo 异步生成视觉语义描述。
- 最终统一生成 QA DSG、HTML、RRD。

传感器字段约定见：

```text
configs/sensor_topics.yaml
docs/SENSOR_INPUT_SPEC.md
```

## 8. 推荐 Jetson 参数

默认保守配置：

```bash
SEMANTIC_FRAME_HZ=1.0
QUEUE_SIZE=64
TOPOLOGY_MIN_WAYPOINTS=5
TOPOLOGY_HIERARCHY_MAX_IMAGES=5
TOPOLOGY_HIERARCHY_TIMEOUT_S=180
```

如果 Jetson 负载高：

- 降低 `SEMANTIC_FRAME_HZ` 到 `0.5`。
- 减少 `TOPOLOGY_HIERARCHY_MAX_IMAGES` 到 `3`。
- 暂时关闭 `--enable-topology-hierarchy` 做前端性能验证。

## 9. 已验证参考结果

参考文件：

```text
reference/latest_test7_summary.json
```

在原机器上 test7 全量结果：

- 语义帧：293/293
- waypoint：198
- object nodes：24
- topology nodes：15
- semantic regions：4
- worker_errors：空
- RRD/HTML/QA：成功生成
- 总耗时：约 388 秒
- LLM 调用：约 16 次

## 10. 常见问题

见：

```text
docs/TROUBLESHOOTING.md
```
