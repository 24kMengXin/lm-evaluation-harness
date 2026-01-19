#!/usr/bin/env python3
"""
创建 FLORES 英语-法语翻译评测任务

用法:
    python create_flores_enfr_task.py --output-dir lm_eval/tasks/flores_enfr

功能:
    1. 创建通用配置 (_flores_common_yaml)
    2. 生成英语→法语和法语→英语两个任务配置
    3. 创建任务组配置
    4. 生成 README 文档
"""

import argparse
import os
from pathlib import Path

import yaml


def create_common_yaml(output_dir: Path) -> None:
    """创建通用配置文件"""

    common_config = {
        "dataset_path": "facebook/flores",
        "dataset_name": "all",
        "output_type": "generate_until",
        "training_split": "dev",
        "validation_split": "dev",
        "test_split": "devtest",
        "fewshot_split": "dev",
        "target_delimiter": "",
        "generation_kwargs": {
            "until": ["\n"],
            "do_sample": False,
            "temperature": 0.0
        },
        "metric_list": [
            {
                "metric": "bleu",
                "aggregation": "bleu",
                "higher_is_better": True
            },
            {
                "metric": "ter",
                "aggregation": "ter",
                "higher_is_better": False
            },
            {
                "metric": "chrf",
                "aggregation": "chrf",
                "higher_is_better": True
            }
        ],
        "metadata": {
            "version": 1.0
        }
    }

    output_file = output_dir / "_flores_common_yaml"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# FLORES 英语-法语翻译任务通用配置\n")
        f.write("# 数据集: facebook/flores (FLORES-200)\n")
        f.write("# 包含 dev (997 samples) 和 devtest (1012 samples) splits\n\n")
        yaml.dump(common_config, f, sort_keys=False, allow_unicode=True)

    print(f"✓ 创建通用配置: {output_file}")


def create_task_yaml(
    output_dir: Path,
    src_lang: str,
    tgt_lang: str,
    src_code: str,
    tgt_code: str,
    task_prefix: str = "flores"
) -> None:
    """
    创建单个翻译任务配置

    Args:
        output_dir: 输出目录
        src_lang: 源语言名称（如 "English"）
        tgt_lang: 目标语言名称（如 "French"）
        src_code: 源语言代码（如 "eng_Latn"）
        tgt_code: 目标语言代码（如 "fra_Latn"）
        task_prefix: 任务名称前缀
    """

    lang_pair = f"{src_code[:2]}-{tgt_code[:2]}"  # en-fr

    task_config = {
        "include": "_flores_common_yaml",
        "task": f"{task_prefix}_{lang_pair}",
        "doc_to_text": f"{src_lang} sentence: {{{{sentence_{src_code}}}}}\n\n  {tgt_lang} sentence:",
        "doc_to_target": f"{{{{sentence_{tgt_code}}}}}"
    }

    output_file = output_dir / f"{task_prefix}_{lang_pair}.yaml"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"# FLORES {src_lang} → {tgt_lang} 翻译任务\n")
        f.write(f"# 使用 FLORES-200 数据集的 devtest split (1012 samples)\n\n")
        yaml.dump(task_config, f, sort_keys=False, allow_unicode=True)

    print(f"✓ 创建任务配置: {output_file}")


def create_group_yaml(output_dir: Path, task_prefix: str = "flores") -> None:
    """创建任务组配置"""

    group_config = {
        "group": f"{task_prefix}_enfr",
        "task": [
            f"{task_prefix}_en-fr",
            f"{task_prefix}_fr-en"
        ]
    }

    output_file = output_dir / f"{task_prefix}_enfr.yaml"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# FLORES 英语-法语翻译任务组\n")
        f.write("# 包含双向翻译: English→French 和 French→English\n\n")
        yaml.dump(group_config, f, sort_keys=False, allow_unicode=True)

    print(f"✓ 创建任务组配置: {output_file}")


def create_readme(output_dir: Path) -> None:
    """创建 README 文件"""

    readme_content = """# FLORES 英语-法语翻译评测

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

### flores_fr-en
法语 → 英语翻译

### flores_enfr
任务组，包含上述两个双向翻译任务。

## 使用方法

### 快速测试

```bash
# 测试英语→法语（5个样本）
lm_eval --model hf \\
    --model_args pretrained=gpt2 \\
    --tasks flores_en-fr \\
    --limit 5

# 测试双向翻译
lm_eval --model hf \\
    --model_args pretrained=gpt2 \\
    --tasks flores_enfr \\
    --limit 5
```

### 完整评测

```bash
# 评测双向翻译
lm_eval --model hf \\
    --model_args pretrained=your_model \\
    --tasks flores_enfr \\
    --device cuda:0 \\
    --batch_size 8
```

## 评估指标

- **BLEU**: 机器翻译标准评估指标（0-100，越高越好）
- **TER** (Translation Error Rate): 翻译错误率（0-1，越低越好）
- **chrF**: 基于字符 n-gram 的 F-score（0-100，越高越好）

## 参考

- **FLORES-200 论文**: https://arxiv.org/abs/2207.04672
- **HuggingFace 数据集**: https://huggingface.co/datasets/facebook/flores
"""

    output_file = output_dir / "README.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(readme_content)

    print(f"✓ 创建 README: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="创建 FLORES 英语-法语翻译评测任务",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 创建任务到默认目录
  python create_flores_enfr_task.py

  # 创建任务到指定目录
  python create_flores_enfr_task.py --output-dir lm_eval/tasks/flores_enfr

  # 只创建配置文件，不创建 README
  python create_flores_enfr_task.py --no-readme

  # 自定义任务名称前缀
  python create_flores_enfr_task.py --task-prefix my_flores
        """
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="flores_enfr",
        help="输出目录路径（默认: flores_enfr）"
    )

    parser.add_argument(
        "--task-prefix",
        type=str,
        default="flores",
        help="任务名称前缀（默认: flores）"
    )

    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="不创建 README 文件"
    )

    parser.add_argument(
        "--no-group",
        action="store_true",
        help="不创建任务组配置"
    )

    args = parser.parse_args()

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"创建 FLORES 英语-法语翻译评测任务")
    print(f"{'='*60}\n")
    print(f"输出目录: {output_dir.absolute()}\n")

    # 1. 创建通用配置
    create_common_yaml(output_dir)
    print()

    # 2. 创建英语→法语任务
    create_task_yaml(
        output_dir,
        src_lang="English",
        tgt_lang="French",
        src_code="eng_Latn",
        tgt_code="fra_Latn",
        task_prefix=args.task_prefix
    )

    # 3. 创建法语→英语任务
    create_task_yaml(
        output_dir,
        src_lang="French",
        tgt_lang="English",
        src_code="fra_Latn",
        tgt_code="eng_Latn",
        task_prefix=args.task_prefix
    )
    print()

    # 4. 创建任务组（可选）
    if not args.no_group:
        create_group_yaml(output_dir, task_prefix=args.task_prefix)
        print()

    # 5. 创建 README（可选）
    if not args.no_readme:
        create_readme(output_dir)
        print()

    print(f"{'='*60}")
    print("✅ 所有文件创建完成！")
    print(f"{'='*60}\n")

    print("下一步:")
    print(f"  1. 查看生成的文件: ls -la {output_dir}")
    print(f"  2. 测试任务配置:")
    print(f"     lm_eval --model hf --model_args pretrained=gpt2 --tasks {args.task_prefix}_en-fr --limit 5")
    print(f"  3. 完整评测:")
    print(f"     lm_eval --model hf --model_args pretrained=your_model --tasks {args.task_prefix}_enfr\n")


if __name__ == "__main__":
    main()
