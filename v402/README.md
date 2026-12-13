# Model.4 V4.0.02 可选微调包

把整个 `v402` 文件夹复制到原项目，与 `4_start.bat` 放在同一级。保留原来的 `checkpoints`、`src` 和 `data`。需要 V4.0.01 的 `src/windows_runtime.bat` 和原版中文指令数据。

1. 双击 `v402/train.bat`。程序只读 `checkpoints/tiny-chat-full` 中的 `best.pt` 和 `tokenizer.json`。缺少 best.pt 时使用 latest.pt。请先结束原版训练，再开始微调。
2. 看到“微调完成”后双击 `v402/chat.bat` 试用新版。用原来的 `run_chat_full.bat` 对比旧版。原版桌面聊天、授权文件夹、工具和训练入口照常使用。
3. 新文件在 `checkpoints/tiny-chat-v402`。每轮结束保存一次，重新运行从上次完整轮次继续，满三轮后直接退出。若更换基础模型或语料，请先把整个新版目录改名备份。

微调从原权重开始，沿用词表和模型结构，使用新的 AdamW 优化器，学习率为 0.00002。每轮混合 98 条教师问答和 98 条原训练样本，每批 4 条，共 3 轮、147 次更新。原语料的划分沿用原版默认随机种子 2026。

每轮比较 24 条教师验证题和 64 条原验证样本。初始 best.pt 是旧权重的副本。只有新题损失创下新低、且原验证样本损失相对初始值上升不超过 3% 时才更新 best.pt。latest.pt 保存最近一轮的模型和优化器。小样本检查无法保证所有旧能力都保留。

部分已知问题已进入教师语料。评估时请另选问题，例如“为什么傍晚的太阳看起来偏红？”“每袋有 7 个球，5 袋共有几个？”“这不是我想问的，你能换个角度说吗？”比较两版的准确性、相关性与重复程度。

Linux 下在项目根目录使用 `PYTHONPATH=src python v402/finetune.py` 和 `PYTHONPATH=src python -m tiny_chat chat --checkpoint checkpoints/tiny-chat-v402/best.pt --temperature 0.7 --top-k 30`。
