# Full training dataset

The optional full-data workflow downloads `hfl/alpaca_zh_51k` from Hugging Face and converts at most 50,000 usable records into this project's chat JSONL format.

- Source: https://huggingface.co/datasets/hfl/alpaca_zh_51k
- Upstream file: `alpaca_data_51k.json`
- Upstream SHA-256: `de2853a6f56e361c840eb2675afcd15a8f54aece50afcc6975f61fbe67ad84ca`
- Dataset license: Apache-2.0
- Dataset card description: 51k Chinese instruction records collected from ChatGPT (gpt-3.5-turbo)

This snapshot includes 50,000 converted records in alpaca_zh_50k.jsonl. The conversion maps prompts and responses to system/user/assistant fields, cleans whitespace and filters duplicate or invalid rows. The original upstream JSON is omitted. See LICENSE-Apache-2.0.txt for the dataset license. Review the upstream dataset card and license before redistribution or other use. Generated data can contain factual mistakes, bias, unsafe text, or formatting noise; conversion does not certify its quality.
