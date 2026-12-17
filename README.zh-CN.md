# VersaMath 多解数学推理基准

[English](README.md) · [数据集](data/data300.json) · [实验提示词](prompts/)

VersaMath 用于评估模型多次答对同一道数学题时，能够探索多少种不同的解题策略。数据包含 **300 道中文数学题、1,125 个参考解法**，涉及 8 个数学主题。每题有标准答案和 2 至 8 个参考解法，平均 3.75 个。

## 快速开始

建议在独立虚拟环境中使用 Python 3.9 至 3.12。以下命令都在仓库根目录运行。

```bash
python -m pip install -r requirements.txt
python -c "from pathlib import Path; p=Path('.env'); p.exists() or p.write_bytes(Path('.env.example').read_bytes())"
```

打开本地 `.env`，填写以下配置。也可以直接设置系统环境变量，已经设置的环境变量优先。请勿提交 `.env`。

| 配置项 | 用途 |
| --- | --- |
| `OPENAI_BASE_URL` | 兼容 OpenAI 接口的服务根地址，含服务要求的版本路径，例如 `/v1` |
| `OPENAI_API_KEY` | 该服务的 API 密钥 |
| `SOLVER_BASE_URL`、`SOLVER_API_KEY` | 可选。求解模型需要使用单独的服务时，同时配置这两项 |

默认服务需支持 `/chat/completions` 和批量 `/embeddings`。默认用 `DeepSeek-V3` 生成改写、提取关键步骤及生成摘要，用 `qwen3-embedding-8b` 编码文本。可通过 `--extractor` 和 `--encoder` 指定服务商实际提供的模型 ID。

**费用提示**　实验会把文本发给已配置的 API 服务。默认完整评测一个模型需要生成 2,400 份回答，另有标注和向量请求。建议先用一道题测试。

```bash
python run.py benchmark --model DeepSeek-V3 --limit 1 --samples 2 --repeats 1
```

程序直接从数据集生成所需的参考解表示。终端会显示输出目录和最终的 `summary.json` 路径。

## 实验方法

### 1. 表示方法有效性验证

```bash
python run.py validate
```

每道题按题目 ID 和 `--seed` 选出一个参考解作为锚点，默认种子为 42。标注模型在温度 0.3 下保持原解法的数学思路、关键推导和结论，只改写文字表达。对每种表示方法，如果锚点与改写解的相似度**严格高于**锚点与该题其余参考解的平均相似度，就记一次胜出。每题计一次，输出比较总数、胜出次数、胜率和两组平均相似度。

| 方法 | 计算方式 |
| --- | --- |
| `difflib` | 归一化空白后匹配字符序列 |
| `full_text` | 比较完整解答的文本向量 |
| `summary` | 将步骤描述合并为摘要，比较摘要向量 |
| `step` | 对较短步骤序列中的每一步，取它与较长序列中各步的最大相似度，再求均值 |
| `key` | 比较关键步骤原文片段的向量 |

四种向量方法使用同一个编码器和余弦相似度。生成步骤描述和抽取关键步骤的温度均为 0。

### 2. 温度参数校准

```bash
python run.py calibrate
python run.py calibrate --taus 0.02 0.025 0.03
```

默认比较 0.01、0.02、0.025、0.03、0.05、0.1、0.2 七个 τ。程序将余弦相似度除以 τ 后应用 softmax，得到策略概率分布。输出包括改写解落在原策略上的概率、排名前三的累计概率、原解和改写解分布的 L1 距离，以及改写对和参考解集的覆盖度与分散度。设置相同时，校准和表示验证使用同一组锚点与改写。

### 3. 模型主实验

```bash
python run.py benchmark --model DeepSeek-V3
python run.py benchmark --all-models
```

`--model` 接受服务端模型 ID。`--all-models` 对应的十个模型见 [benchmark.py](versamath/benchmark.py)。如果服务商使用其他名称，可用 `--model` 分别指定。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--samples` | 8 | 每题独立生成的回答数 |
| `--temperature` | 0.7 | 求解采样温度 |
| `--max-tokens` | 1024 | 单次生成长度上限，设为 0 可省略该参数 |
| `--tau` | 0.025 | 策略分配温度 |
| `--repeats` | 3 | 在同一批回答上独立抽取关键步骤并重复评分的次数 |

对 Qwen3-4B，默认发送 `enable_thinking=false`。如果服务端不接受此参数，可加 `--provider-thinking` 使用其默认设置。

求解模型只接收系统指令、题面和答题格式要求。程序抽取最终答案，匹配选择题和判断题答案，并用 SymPy 比较表达式、等式、集合和区间。无法抽取最终答案的回答计为错误。仅对最终答案正确的回答进行策略匹配。若抽取模型返回空片段列表，则使用清理后的解答文本并记录回退次数。

对有 `m` 个参考策略的题目，每份正确回答得到策略分布 `p`。令 `H` 表示以自然对数计算的 Shannon 熵。

- `Pass@k` 按 `1 − choose(n − c, k) / choose(n, k)` 逐题计算，再对所有题目求平均。`n` 为生成次数，`c` 为正确次数。
- `C = exp(H(mean(p)))` 表示合并回答后的有效策略数。`D = exp(mean(H(p)))` 表示单份回答的有效策略数的几何平均。
- 额外有效策略数为 `C − D`，探索增益为 `EG = (C − D) / (m − 1)`。两者仅在至少答对一次的题目上取均值。只有一次答对时贡献为 0，全部题目都未答对时均值为 `null`。
- 汇总记录每次评分的均值，以及各次 EG 的平均值和样本标准差。只评分一次时样本标准差为 `null`。比率乘以 100 即为百分数。十模型实验中，若至少五个模型有有效 EG，还会汇总 EG 最高的五个模型的平均额外有效策略数。

## 数据与补充图片

[`data/data300.json`](data/data300.json) 是 UTF-8 编码的 JSON 数组。题目之间通过 `id` 关联。每题内的参考解编号对应 `solutions` 中从 0 开始的位置。

| 字段 | 说明 |
| --- | --- |
| `id`、`raw_label` | 题目唯一标识和原始标签 |
| `question`、`answer` | 题面和标准答案字符串 |
| `question_type` | `objective` 236 题，`choice` 40 题，`judgement` 24 题 |
| `question_topic`、`subquestion` | 数学主题及是否为子题 |
| `solutions` | 有序参考解列表，含 `title`、`text` 和可选的 `solution_fig` |
| `question_fig` | 题面关联图片列表 |

**补充图片**

部分题面和参考解包含关联图片，供读者辅助理解。题目设计为仅凭文字描述即可求解。论文报告的所有实验均采用纯文本输入，未向被评测模型提供图片。

[图片目录](data/data_fig/) 含 105 张 PNG。标签 `图1-6-6` 对应 [figure1-6-6.png](data/data_fig/figure1-6-6.png)。本版修复了 29 道题、37 条参考解中的 54 处 LaTeX 命令。题目 ID、题面、标准答案和解法顺序均保持不变。

数据文件 SHA-256 为 `82472ad0fecfeaf0730fe13977d12fc0dcbae6293c40af032553098cce8702b4`。

## 运行结果

生成文件均在 `outputs/` 下，该目录已加入 Git 忽略列表。每次运行会写入配置清单 `manifest.json`、逐题结果和汇总 `summary.json`。模型主实验还会为每个模型生成独立目录。检查清单中的 `status` 是否为 `complete`。API 错误重试次数有限，若运行中断，可用同一命令再次运行并复用已成功的请求。

用 `--limit N` 只处理前 N 道题，用 `--workers N` 调整并行处理的题目数，默认 4。数据、提示词、代码或请求配置发生变化时，程序会重新计算受影响的内容。使用新的 `--run-id` 可重新采样。在线模型版本和输出存在变化，即便温度为 0，多次运行也可能产生差异。更多选项见 `python run.py benchmark --help`。

## 许可协议

| 内容 | 适用协议 |
| --- | --- |
| [run.py](run.py) 和 [versamath/](versamath/) 中的实验代码 | [MIT](LICENSE) |
| [VersaMath 数据集](data/data300.json)、[补充图片](data/data_fig/)、原创[提示词模板](prompts/)和中英文 README | [知识共享署名 4.0 国际版（CC BY 4.0）](LICENSE-DATA) |

分享数据集或其修改版时，请注明 VersaMath 贡献者，保留已有的署名及来源信息，附上 [CC BY 4.0 协议链接](https://creativecommons.org/licenses/by/4.0/)，并标明所作的修改。原始数据集的建议署名为“VersaMath，© 2026 VersaMath contributors，CC BY 4.0”。

上述许可仅涵盖贡献者拥有或获准授予的权利。题面、参考解和图片中涉及的第三方权利仍归相应权利人所有。再分发这些材料前，请核对其适用条款。
