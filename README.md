# Onlion Online SLAM Migration Package

这是在线 SLAM 算法迁移包，所有文件均为复制得到，原始工程没有被移动。

## 目录

- `online_slam/`：在线四线并行运行时代码。
- `slam_core/`：运行所需的 SLAM、拓扑图、QA DSG、可视化和第三方核心模块。
- `models/`：模型权重备份；运行默认使用 `slam_core/models/`。
- `configs/`：Jetson 默认配置和传感器输入约定。
- `scripts/`：环境检查、Jetson 安装、Ollama 初始化和 replay 测试脚本。
- `docs/`：完整迁移文档。
- `reference/`：已验证 test7 结果、源 requirements 和校验文件。

## 快速开始

```bash
cd /path/to/onlion
./scripts/check_env.sh
./scripts/setup_ollama_gemma4.sh
DATASET=/path/to/dataset PREPARED_DIR=/path/to/prepared CUVSLAM_DIR=/path/to/cuvslam \
  ./online_slam/scripts/run_online_gpu_resident.sh
```

详细步骤见 `docs/JETSON_MIGRATION_GUIDE.md`。
