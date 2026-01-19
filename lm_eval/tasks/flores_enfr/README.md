# FLORES 英语-法语翻译评测

## 数据集

- **名称**: FLORES-200
- **来源**: facebook/flores (HuggingFace)
- **语言对**: 英语 (eng_Latn) ↔ 法语 (fra_Latn)
- **数据量**:
  - dev split: 997 条句子
  - devtest split: 1012 条句子（用于评测）

## 任务

### flores_en-fr
英语 → 法语翻译

**输入格式**:
```
English sentence: In Paris, six-time Grand Slam champion Sharapova was defeated.

  French sentence:
```

**期望输出**:
```
À Paris, Sharapova, sextuple championne du Grand Chelem, a été battue.
```

### flores_fr-en
法语 → 英语翻译

**输入格式**:
```
French sentence: À Paris, Sharapova, sextuple championne du Grand Chelem, a été battue.

  English sentence:
```

**期望输出**:
```
In Paris, six-time Grand Slam champion Sharapova was defeated.
```

### flores_enfr
任务组，包含上述两个双向翻译任务。

## 使用方法

### 快速测试

```bash
# 测试英语→法语（5个样本）
lm_eval --model hf \
    --model_args pretrained=gpt2 \
    --tasks flores_en-fr \
    --limit 5

# 测试法语→英语（5个样本）
lm_eval --model hf \
    --model_args pretrained=gpt2 \
    --tasks flores_fr-en \
    --limit 5
```

### 完整评测

```bash
# 评测单个方向
lm_eval --model hf \
    --model_args pretrained=your_model \
    --tasks flores_en-fr \
    --device cuda:0 \
    --batch_size 8

# 评测双向翻译
lm_eval --model hf \
    --model_args pretrained=your_model \
    --tasks flores_enfr \
    --device cuda:0 \
    --batch_size 8
```

### 使用 VLLM 后端（推荐，更快）

```bash
lm_eval --model vllm \
    --model_args pretrained=your_model,tensor_parallel_size=2 \
    --tasks flores_enfr \
    --batch_size auto
```

### Few-shot 评测

```bash
# 5-shot 评测
lm_eval --model hf \
    --model_args pretrained=your_model \
    --tasks flores_enfr \
    --num_fewshot 5 \
    --device cuda:0
```

## 评估指标

- **BLEU**: 机器翻译标准评估指标（0-100，越高越好）
- **TER** (Translation Error Rate): 翻译错误率（0-1，越低越好）
- **chrF**: 基于字符 n-gram 的 F-score（0-100，越高越好）

## 数据示例

FLORES 数据集中的一个样本：

```json
{
  "id": 0,
  "sentence_eng_Latn": "In Paris, six-time Grand Slam champion Sharapova was defeated.",
  "sentence_fra_Latn": "À Paris, Sharapova, sextuple championne du Grand Chelem, a été battue."
}
```

## 预期结果范围

对于通用语言模型（如 GPT-2, LLaMA-2-base）:
- BLEU: 5-25
- TER: 0.6-0.9
- chrF: 30-50

对于专用翻译模型（如 NLLB, mBART）:
- BLEU: 25-45
- TER: 0.4-0.6
- chrF: 50-70

## 参考

- **FLORES-200 论文**: [No Language Left Behind: Scaling Human-Centered Machine Translation](https://arxiv.org/abs/2207.04672)
- **HuggingFace 数据集**: https://huggingface.co/datasets/facebook/flores
- **任务生成脚本**: `/create_flores_enfr_task.py`（位于仓库根目录）

## 修改配置

如需修改生成参数或评估指标，请编辑 `_flores_common_yaml` 文件。

### 常见修改

**增加最大生成长度**（如果翻译被截断）:
```yaml
generation_kwargs:
  until: ["\n"]
  do_sample: false
  temperature: 0.0
  max_gen_toks: 512  # 默认是 256
```

**只使用 dev split**:
```yaml
test_split: dev  # 改为 dev (997 samples)
```

**添加更多指标**:
```yaml
metric_list:
  - metric: bleu
  - metric: ter
  - metric: chrf
  - metric: comet  # 需要额外安装
    aggregation: mean
    higher_is_better: true
```
