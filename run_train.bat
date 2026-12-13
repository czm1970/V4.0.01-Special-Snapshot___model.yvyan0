@echo off
"%~dp0src\windows_runtime.bat" -m tiny_chat train --data data\example_chat.jsonl --output checkpoints\tiny-chat
