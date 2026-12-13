# V4.0.01-Special-Snapshot___model.yvyan0
语言模型的快照，代表语言模型系列的开启(语言模型第0期)

## V4 本地助手和 TinyGPT

在 Windows 安装 Python 3.12（含 Tk 和 py 启动器）。双击 4_start.bat 可直接使用规则助手。默认只授权项目的 workspace，其他目录需手动授权，新建或修改文件时会请求确认。

### 本地模型

1. 双击 install_windows.bat 创建 .venv 并安装 CUDA 12.8 版 PyTorch，再运行 run_check.bat 检查设备。CPU 也可运行，速度较慢。
2. 运行 run_train.bat 用示例数据验证流程，或运行 run_train_full.bat 使用随附的中文指令数据训练 6000 步。数据来源见 [DATASET](data/DATASET.md)。两条路径都从随机权重开始，重复运行会从各自的 latest.pt 恢复到目标步数。
3. 打开 4_start.bat，右上角选择“模型 · 示例”或“模型 · 中文指令”。分别读取 checkpoints/tiny-chat 和 checkpoints/tiny-chat-full 下的 best.pt，缺失时使用 latest.pt。保留同目录的 tokenizer.json。模型只生成单轮文本，切换回“助手与文件”可使用文件工具。
4. 命令行聊天可运行 run_chat.bat（示例 latest）或 run_chat_full.bat（中文指令 best）。

采用 Model.1 的字符分词器和 8 层 TinyGPT。示例数据用于检查流程，聊天质量取决于训练结果。Model.3 的授权许可见 LICENSE.local_claw。

### Linux 开发

在项目根目录的 Python 虚拟环境中运行以下命令。图形界面还需 Tk 和桌面环境。

```sh
python -m pip install -e . pytest
python -m pytest
python -m tiny_chat train --data data/example_chat.jsonl --output checkpoints/tiny-chat --steps 2 --batch-size 1 --grad-accum 1
python -m tiny_chat chat --checkpoint checkpoints/tiny-chat/latest.pt
python -m local_claw
```
