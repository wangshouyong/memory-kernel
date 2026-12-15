# Contributing

## Issue scope / 反馈范围

The evaluation workbench is a lightweight integration app maintained separately.
Please leave workbench UI, usability and general app requests out of this tracker.
We welcome issues about the public memory packages, API, SDK, examples and documentation.
Use synthetic data and remove credentials, private messages and production logs.

评测中的工作台是为适配和验证记忆系统搭建的简易应用，未随本仓库发布。
请勿在这里提交工作台界面、使用体验或通用功能需求。欢迎反馈公开记忆组件、
API、SDK、示例和文档的问题。请使用合成数据，移除密钥、私人对话和生产日志。

Include a version, minimal reproduction and expected versus observed results.
For documentation, link the passage and explain the correction.

请附版本、最小复现步骤、预期和实际结果。文档问题请标明原文位置和建议修改。

## Development

Use Python 3.10 or newer. In a clean virtual environment install the public
packages and run these commands from the root of the source distribution.

```sh
python -m pip install '.[crypto]'
python -m unittest discover -s tests
python eval/min_loop_demo.py
```

Keep `memory_kernel` standard-library only. Changes to API or storage contracts
need versioning, compatibility tests, migration notes and rollback instructions.
Use synthetic fixtures and loopback services. Exclude real conversations, keys,
model weights, vector caches and machine-specific configuration from contributions.
