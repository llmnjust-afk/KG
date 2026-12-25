# AfD 证据检索独立验证 · fallback_holdout_v1

这项实验验证上轮探索性结果（研究归档）提出的两个问题。固定 BM25 回退后，持续版检测器能否提高证据排序质量？固定持续版检测器后，改用 BGE 的收益能否抵消额外的计算成本？

## 首次启动

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -u scripts/run_afd_fallback_holdout.py prepare
```

在 CPU 上运行。程序先将方案、源文件与输入摘要写入 `data/afd/fallback_holdout_v1.plan.json`，随后扫描语料，计算两套检测结果和 A、C 的前十名，检查两份盲标 ZIP，封存至 `data/afd/fallback_holdout_v1/`。已有实验目录不会被替换。若准备中途退出且输出目录尚未生成，可用原命令继续，输入必须匹配已写入的方案。

**第一阶段结束后先停下来收表。** 仅将 `for_A.zip` 和 `for_B.zip` 分别交给两位独立标注者。各自判断相同的 200 场讨论，填写一张讨论表。这里的 A、B 是标注者代号，与实验分组无关。请勿分发 `coordinator/`、计划文件、模型结果或另一人的交表。收集真实评审记录，保留原始文件。

## 抽样和比较方案

- 使用同一份 AfD 原始语料。根据上一轮协调清单排除历史、练习、试标、旧正式集与两轮时间盲测共 1,058 个讨论 ID 和可取得的规范化标题。有 5 个历史 ID 无可用标题，只能按 ID 排除。核对剩余 145,796 个标题的四层规模。每层按种子 20261217 的独立哈希顺序抽 50 场，阅读顺序单独打乱。不根据模型是否返回时间筛选或补抽。
- 沿用原正式样本的四层划分。要求 4 至 45 条可用发言、至少 4 张有效票、跨度至多 365 天。4 至 9 票单列，至少 10 票按首尾各约三成票的符号分为两类转向和无明显转向。代理分层不代表人工结果。
- 按讨论 ID 数值升序运行原 CUSUM，种子 13，999 次置换，每侧至少 5 票，最小变化 0.35，阈值 0.10。持续版使用固定的 `cusum_m2_sustained` 和精确置换检验。两者均仅使用来源信息。返回时间时使用原完整 TERGRA。候选为本场所有可见发言，保留人工端点。原始排序设置和模型权重不变。
- A 为原 CUSUM + BM25，C 为持续版 + BM25，D 为持续版 + BGE。D 在持续版返回时间的讨论上原样复用 C 的排名。在持续版未返回且有人工参考区间的讨论上，使用固定 BGE-reranker-v2-m3 对全场候选重排。仅使用原条目查询和候选正文，序列上限 512，CPU 单线程，批量 8，离线推理。记录原版和持续版的检测与排序耗时。D 的排序耗时合并共用的 TERGRA 计时和 BGE 实测推理时间，模型加载单独记录。
- 两位标注者独立填写方向、区间、置信度和理由。方向、定位状态、端点或跨轮标志不同的交人工盲仲裁。仅置信度不同时保留双方值。冻结后仅同轮、方向明确且有可定位参考区间的讨论进入证据排序。包含所有未检测到时间的合格讨论。每场合并三组前十条发言，按发言 ID 去重，隐藏方法和次序后逐条评审。评分只接受实质评审信息齐全且人工确认为 `confirmed` 的完整集合。
- **主比较为 C−A 的 nDCG@10，次比较为 D−C。** 使用本轮三组共享评审池计算理想 DCG。理想 DCG 为零的场次仅排除该场 nDCG。报告实际有效样本量、直接证据精度和前后阶段同时覆盖率。按讨论宏平均，按原抽样层进行 10,000 次配对自助重采样，种子 13，报告双侧百分位 95% 区间。次比较用于解释，不据此作多重检验后的显著性声明。不同评审池之间不比较绝对分数。
- **本次设计假设**为 200 场固定人工预算，主比较有实际价值的目标提升暂取 0.025。上一轮逐讨论差值标准差为 0.08855，按双侧 5%、约 80% 把握度的正态近似，需要约 99 场有效讨论。实际可定位场数未知，不能保证达到目标。区间下界大于 0 且点估计至少 0.025 视为达到预设筛选标准，只有区间下界超过 0.025 才支持超过该幅度的结论。样本不足时报告不确定性，不按分数追加讨论。正式配置不会自动切换。

## 交表后按顺序运行

以下命令均在项目根目录执行。每一步先满足对应的人工依赖，不能一次性粘贴执行所有步骤。

1. 将本轮 `A_discussion_labels.csv`、`B_discussion_labels.csv` 原样放回 `data/afd/fallback_holdout_v1/`。验收并生成仲裁清单。

```bash
.venv/bin/python -B -u scripts/run_afd_fallback_holdout.py adjudicate
```

2. 有分歧时，参照 `adjudication_v1/review_cases.md`、指南和整场原文，填写 `adjudication_v1/discussion_adjudication.csv`，将核验版另存为同目录的 `discussion_adjudication_confirmed.csv`。没有分歧时跳过填表。冻结完成后再进入下一阶段。

```bash
.venv/bin/python -B -u scripts/run_afd_fallback_holdout.py freeze
```

3. 在可运行 CPU 推理的计算节点上使用已有神经环境。这个阶段可能耗时数小时。用本地模型缓存，不训练也不下载新模型。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-neural/bin/python -B -u scripts/run_afd_fallback_holdout.py rank
```

4. 只向证据评审者提供 `evidence/review/`。按指南填写该目录的 `review_pool_judged.csv`，全部完成人工核验后评分。报告写入 `data/afd/fallback_holdout_v1/pooled_eval/summary.md`。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -u scripts/run_afd_fallback_holdout.py score
```

可选检查包括抽样前的 `check` 和准备后的 `verify`。二者都不会重新抽样或向标注者显示模型输出。
