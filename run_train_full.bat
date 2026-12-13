@echo off
"%~dp0src\windows_runtime.bat" -m tiny_chat train --data data\alpaca_zh_50k.jsonl --output checkpoints\tiny-chat-full --steps 6000 --batch-size 4 --grad-accum 4 --block-size 384 --eval-interval 250 --save-interval 500 --eval-batches 20
