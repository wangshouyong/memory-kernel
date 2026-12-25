# Memory Kernel · 可追溯的长期记忆

[English](README.md) · [自托管指南](docs/SELF-HOST.md) · [评测报告](docs/EVAL-REPORT-2026-12-11.md)

[12 月 25 日 LoCoMo 与 LongMemEval-S 端到端全量评测 · 含分类结果与评分边界。](docs/BENCHMARK-E2E-20261225.md)


当 AI 说“我们约好了周一发布”，你可以找回原始记录，核对它引用的是哪一句话。系统支持签名账本、跨会话检索、候选补查、引用核验、去重与遗忘。快速示例完全在本机运行，无需模型账号。

> **工作台与 Issue 范围**　评测中的“工作台”是为适配和验证这套记忆系统搭建的简易应用，未随本仓库发布。仓库自带的 API 演示页用于试用记忆接口。请勿在这里提交工作台的界面、易用性或通用功能需求。如果发现漏召回、错引或记录丢失，欢迎用公开 API、SDK 或示例复现，并按[反馈指南](CONTRIBUTING.md)提交 Issue。

## [我们尝试了什么，什么失败了，为什么](research/README.zh-CN.md)

相邻对话补词在英文基准上找回 142 题的完整证据，同时丢掉 77 题。迁移到两组中文开发题后，一组持平，另一组退步。[研究导航](research/README.zh-CN.md)收录了这些对照、工程复盘和产品取舍。可用[复算程序](research/verify.py)重算区间，并在新账本上验证一条逐字正确却已过时的引用。

## 第一次运行

使用 Python 3.10 或更高版本。在解压目录中激活空白虚拟环境，执行以下命令。

```sh
python -m pip install ".[crypto]"
python examples/quickstart.py
python -m unittest discover -s tests
```

[快速示例](examples/quickstart.py)写入三条合成记录。第一次按原句检索时，排第一的是一条讨论颜色的记录。一次补查找回周一发布的原话。示例随后验证正确引文，将周一篡改为周五后再次验证，最后重开账本检查签名链。临时数据随示例退出清理。

## 从哪里接入

| 目的 | 接口 |
|---|---|
| 记录原话，核验签名链 | `memory_kernel.AnchorLedger` |
| 批量导入、去重和保留策略 | `planz_ingest`、`planz_dedup`、`planz_retention` |
| 检索、补查 | `planz_retrieval`、`planz_recall.supplement_recall` |
| 自托管 API、调用 SDK | `python -m planz_api serve`、`planz_api.sdk.PlanzClient` |
| 接入模型流量与加密槽存储 | `planz_slotstore`，需独立配置密钥和上游 |
| 对明确位置的结构化断言执法 | `memory_kernel.enforce` |

执法内核只依赖标准库。检索需要 NumPy，加密存储使用 `crypto` 扩展，稠密检索的推理依赖可用 `dense` 扩展安装。模型权重及匹配向量由部署方准备。

## 如何理解结果

引用 API 核验来源记录和逐字子串。调用方应拒绝空引文。结构化执法还能在提供相应策略和上下文时检查位置及场景约束。即使一句话确实存在，也要判断说话人、时间、适用范围和后续更正。初次检索与补查必须遵守相同的用户权限。严格模式可能仅为工具结果保存指针和摘要，需要逐字回放时请另行保管原件。

可用 `python eval/min_loop_demo.py` 验证核心流程。评测报告中的检索命中率不能直接用作最终回答准确率。发行包不含私有对话、生产配置、模型权重或封存评测集。

代码采用 [Apache-2.0](LICENSE)，文档采用 [CC-BY-4.0](LICENSE-DOCS.md)。分发依赖和模型前请核对[第三方声明](THIRD-PARTY-NOTICES.md)。
