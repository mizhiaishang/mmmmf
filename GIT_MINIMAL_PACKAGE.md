# Git 精简推送说明

本仓库只推送 Onlion 在线 SLAM 的必要代码、配置、脚本和文档，不推送模型权重、运行输出、数据集、重复备份和大型第三方示例资源。

## 推送内容

保留内容包括：

1. `online_slam/online_slam_runtime/`：在线多进程运行时、replay 输入边界、后端融合与导出逻辑。
2. `online_slam/scripts/`：在线运行脚本。
3. `slam_core/semantic_topomap/`：语义拓扑图、QA DSG、视觉证据、LLM 层级、cuVSLAM replay 辅助源码。
4. `slam_core/third_party/nav_tools/`：NetworkX 语义图构建、导出和 HTML 可视化源码。
5. `slam_core/third_party/object3d_engine/`：YOLO/SAM/Object3D 运行所需源码。
6. `slam_core/third_party/OpenPlaceRecognition/src/opr/`：TopoSLAM/OPR descriptor 运行所需 Python 包源码。
7. `configs/`：传感器和 Jetson 配置。
8. `scripts/`：环境检查、安装、Ollama 和 replay 测试脚本。
9. `docs/`、`README.md`、`ONLION_PROJECT_FULL_EXPLANATION.md`：迁移与项目说明文档。
10. `reference/` 中的轻量文本和验证摘要。

## 不推送内容

不推送内容包括：

1. `models/` 和 `slam_core/models/` 下的 `.pt/.pth` 模型权重。
2. SAM、YOLO、OPR、Depth-Anything 等大模型文件。
3. `outputs/`、`replay_cache/`、`runs/`、`semantic_map/` 等运行结果。
4. 原始数据集和 prepared 数据。
5. OpenPlaceRecognition 的 notebooks、docs、examples、训练脚本、测试数据、第三方大工程和 build 产物。
6. x86_64 cuVSLAM `.so` 二进制文件。Jetson 迁移时必须重新安装或编译 aarch64 对应 binding。
7. Python 缓存、编译缓存、临时日志。

## 模型恢复方式

新设备拉取仓库后，需要手动放置模型：

```text
slam_core/models/yolo/best.pt
slam_core/models/sam/sam_vit_b_01ec64.pth
slam_core/models/opr/multi-image_lidar_late-fusion.yaml
slam_core/models/opr/multi-image_lidar_late-fusion_itlp-finetune.pth
```

如果只测试代码结构，可以先不放模型；如果要完整运行 YOLO/SAM/OPR，必须补齐这些文件。

## cuVSLAM 说明

仓库不推送原机器 x86_64 的 cuVSLAM `.so`。Jetson 上需要安装 ZED SDK，并准备 Jetson/aarch64 对应的 cuVSLAM Python binding。若暂时只跑轨迹 replay，可使用 `--pose-mode track` 或 `--pose-mode trajectory`。

## 精简原则

这个仓库用于迁移和维护算法代码，不作为模型仓库或数据集仓库。大文件应通过外部模型存储、GitHub Release、对象存储、内网文件服务器或设备部署脚本单独管理。
