# QualityRAG · 企业知识库 Agent 与自动化评测

[English](README.en.md) · [逐题记录](rag_results.csv) · [模型清单](models.json)

模型把停线 **30 分钟** 写成 **30 天** 时，系统如何处理？本项目保留检索结果、模型草稿、校验理由和最终答复，方便逐题追踪。

![问答回放](preview.png)

下载并解压仓库，双击 **RAG.html** 离线查看 48 道回归题。在「48 题评测」中筛选「未通过」，可复查 Q08-B 被错排到第二位的案例。

| 评测环节 | 保存的运行结果 |
| --- | --- |
| 条款检索 | 32 题中首位命中从融合后的 30 道提升到重排后的 31 道 |
| 生成校验 | 2 份直接采用，30 份回退原文 |
| 系统验收 | 47/48 通过，包含权限拦截、拒答、查数与回退 |

用 Python 3.11 运行 `python replay_metrics.py`，无需模型即可核对 CSV 和 JSON 并复算指标。

供应商数据来自微软公开样例。质量规程为自编演示材料，共 10 份规程和 2 份历史版本，解析为 36 条。日期决定可见条款版本，查数按问题里的年度取值。公开和采购角色可手动切换，仅供演示。请勿放入保密数据。

## 三分钟演示

1. 打开 RAG.html，选择「量具校准」。问“测量工具过期还能用吗”时，正确条款 Q07-A 从融合排序的第 4 名升到重排后的第 1 名。对照草稿和原文，说明为什么一个简单的“不能”会被退回。
2. 选择「8D 时限」。临时措施和完整报告有不同期限。确认最终引用的是 Q03-B，找出 24 小时和 5 个工作日各自对应什么。切到「越权访问」，查看工作流提前结束的位置。
3. 在「48 题评测」筛选未通过的记录。“检验数据手误谁来复核”误选了 Q07-B，目标为 Q08-B。逐句校验证明引用来自所选条款，却无法纠正选错条款的问题。
4. 启动本地服务后，试问“停线持续多久要通知质量经理？”和“2013年停工最多的供应商”。对照执行记录，前者查规程，后者直接取汇总值。

## 本地提问

Windows x64 安装 Python 3.11 或 3.12 后，双击 start.cmd。首次启动会创建独立环境、安装依赖并从 Hugging Face 下载约 1.69 GB 的权重和分词器。文件逐个校验 SHA-256，保存在 models 目录。无需 API 密钥。若下载中断，网络恢复后重新启动即可。若浏览器未打开，访问 http://127.0.0.1:8791/rag 。首次提问会加载模型，关闭服务按 Ctrl+C。

Linux x64 请在本目录执行下列命令。其他系统需要 Python 的 SQLite 支持扩展加载，且可安装 sqlite-vec 和 ONNX Runtime。

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python start.py
~~~

启动后访问 http://127.0.0.1:8791/docs 试用 POST /api/rag 。将 generate 设为 false 可只检索和引用。服务仅监听本机，模型在 CPU 上运行。已下载的权重可用环境变量 QUALITY_MODELS 指定目录。无法访问下载源时，可将另一台机器已校验的 models 文件夹复制到本目录，或设置可信的 HTTPS 地址 HF_ENDPOINT。权重未随源码打包。

## 如何实现

- workflow.py 用 LangGraph 编排 7 个节点。规则先判断权限和问题类型。查数用 engine.lookup 读取由 SQL 统计的年度汇总，缺少年份时追问。此路径不生成 SQL。
- 规程检索先按角色和日期筛选。BM25 和 BGE-M3 各召回至多 8 条。BGE-M3 将文本编码成 1,024 维归一化向量，sqlite-vec 计算余弦距离。RRF 将两路名次按 1/(10 + 名次) 累加。
- BGE-Reranker-v2-m3 对前 6 个问题与条款对打分。最高原始分低于 −4.4 时拒答。阈值参考 12 道开发题，未知问题样本很少，分数不能解读为置信概率。
- neural.py 用 ONNX Runtime 在本机逐词元生成 Qwen2.5-0.5B-Instruct 草稿。生成只用首条证据。先对照数字、单位和时限，再去除标点空白核对原文整句或全文。失败时返回原条款并记录原因。严格规则会挡掉合理改写，草稿采纳率与答案正确率含义不同。

## 如何复现评测

使用上一步的环境。Windows 可在命令提示符中运行 .venv\Scripts\activate.bat 再执行以下命令。后两条会重新生成评测文件和演示页，保留原记录时请先复制目录。

~~~bash
python fetch_models.py --verify
python -m unittest test_api test_replay test_rag -v
python benchmark.py
python render_demo.py
~~~

cases.psv 含 12 道开发题和 48 道自编回归题。开发题不计入下表。32 道有目标条款，其余 16 道测试拒答、权限和查数。

| 策略 | 首位命中 | 前三命中 |
| --- | ---: | ---: |
| BM25 | 29/32 | 29/32 |
| BGE-M3 | 30/32 | 32/32 |
| RRF 融合 | 30/32 | 31/32 |
| 融合后重排 | 31/32 | 32/32 |

本轮共生成 32 份草稿，直接采用 2 份，另外 30 份回退原文。还有 4 次权限拦截、8 次拒答、4 次查数。系统通过 47/48 道，判定要求条款编号或动作正确，且最终答复包含指定关键词。结果含回退，不能用作大模型独立准确率或企业实际效果。量化推理、耗时和生成文本可能随设备变化。

- rag_results.csv 可用 Excel 查看每道题的草稿、回退原因和最终答复。
- runlog.jsonl 保存开发题和回归题运行记录。rag_result.json 提供 48 道回归题明细与汇总。
- test_api.py 和 test_replay.py 覆盖 12 项离线测试，test_rag.py 覆盖 8 项新流程测试。旧版 /ask 的模拟测试与 /api/rag 的本地模型推理互相独立。
- 查数样例取自[微软供应商质量数据](https://learn.microsoft.com/en-us/power-bi/create-reports/sample-supplier-quality)。

## 模型来源

models.json 固定下载仓库、提交版本、文件长度和摘要。模型使用条件请参照各仓库说明。

[BGE-M3](https://huggingface.co/Xenova/bge-m3) · [BGE-Reranker-v2-m3](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX) · [Qwen2.5-0.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct)

