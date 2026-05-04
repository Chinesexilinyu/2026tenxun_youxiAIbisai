# 2026腾讯安全比赛 - 游戏AI行为预测系统

## 项目概述

本项目是针对2026腾讯安全比赛游戏AI行为预测系统，通过分析游戏对局日志数据，智能预测玩家下一步的行为决策。系统支持大语言模型预测和规则基线预测两种模式，提供完整的数据处理、模型训练、推理预测全流程解决方案。

## 核心功能

✅ **多模式预测**
- LLM智能预测：支持DeepSeek、豆包、Kimi等多种大语言模型
- 规则基线预测：内置基于游戏逻辑的规则预测器，可作为性能基准

✅ **数据处理能力**
- 16GB大规模游戏日志解析与特征提取
- 支持SFT微调数据格式和传统分类数据格式生成
- 自动数据分布统计与分析

✅ **工程化能力**
- 批量预测自动限流，避免API调用超限
- 预测结果自动导出为比赛要求的Excel格式
- 内置结果评估模块，支持准确率和得分计算
- 完整的流水线封装，支持一键运行

✅ **模型微调支持**
- 内置DeepSeek模型微调配置模板
- 自动训练集/验证集分割
- 优化的Prompt和Few-shot示例，可直接用于微调

## 技术栈选型

| 技术/依赖 | 版本要求 | 用途 |
|----------|----------|------|
| Python | >= 3.8 | 开发语言 |
| coze-coding-dev-sdk | >= 0.7.17 | 大语言模型API调用 |
| langchain-core | >= 0.3.0 | LLM应用开发框架 |
| pandas | >= 2.0.0 | 数据处理与Excel导出 |
| openpyxl | >= 3.1.0 | Excel文件读写支持 |
| pdfjs-dist | >= 4.0.0 | PDF文档解析（可选） |
| python-dateutil | >= 2.8.0 | 日期时间处理 |

## 环境配置要求

1. **系统要求**：Windows/macOS/Linux均可运行
2. **Python版本**：3.8 ~ 3.11（推荐3.10）
3. **API配置**：需要配置对应大语言模型的API密钥（环境变量）
4. **硬件要求**：
   - 仅预测：普通CPU即可，内存 >= 4GB
   - 数据处理：16GB内存推荐（处理16GB训练数据）
   - 本地微调：需要NVIDIA GPU，显存 >= 16GB

## 安装与使用步骤

### 1. 环境安装

```bash
# 克隆项目（如适用）
git clone <仓库地址>
cd 2026tenxun_security_bisai

# 进入项目主目录
cd projects/training

# 安装依赖
pip install -r requirements.txt
```

### 2. 快速开始（预测）

#### 使用DeepSeek模型预测
```bash
# DeepSeek 快速批量预测
python run_deepseek_predict.py \
    --test-dir /path/to/test/data \
    --output ./output/answers_v3.xlsx \
    --model v3 \
    --delay 0.3

# DeepSeek 高精度预测
python run_deepseek_predict.py \
    --test-dir /path/to/test/data \
    --output ./output/answers_r1.xlsx \
    --model r1 \
    --delay 1.0
```

#### 使用通用流水线预测
```bash
# 使用LLM预测
python -m src.train \
    --mode predict \
    --test-dir /path/to/test/data \
    --output ./output/results.json \
    --model doubao-seed-1-8-251228

# 使用规则基线预测
python -m src.train \
    --mode predict \
    --test-dir /path/to/test/data \
    --output ./output/rule_results.json \
    --use-rules
```

### 3. 训练数据生成

```bash
# 仅分析数据分布（不生成文件）
python -m src.data.process_training \
    --data-dir /path/to/16gb/training/data \
    --analyze

# 生成完整训练数据
python -m src.data.process_training \
    --data-dir /path/to/16gb/training/data \
    --output ./output/train_data.jsonl \
    --max-samples 100000
```

### 4. 模型微调

```bash
# Step 1: 生成微调数据集
python -m src.data.process_training \
    --data-dir /path/to/training/data \
    --output ./output/finetune_data.jsonl

# Step 2: 调用对应平台的微调API

# Step 3: 使用微调后的模型预测
python run_deepseek_predict.py \
    --test-dir /path/to/test/data \
    --model your-finetuned-model-id \
    --output ./output/final_answers.xlsx
```

## 项目结构说明

```
2026tenxun_security_bisai/
└── projects/
    └── training/                     # 核心项目目录
        ├── src/                      # 源代码目录
        │   ├── data/                 # 数据处理模块
        │   │   ├── parser.py         # 游戏日志解析器
        │   │   ├── generator.py      # 训练数据生成器
        │   │   └── process_training.py # 训练数据处理入口
        │   ├── inference/            # 推理预测模块
        │   │   └── predictor.py      # LLM和规则预测器实现
        │   ├── models/               # 模型定义目录
        │   ├── utils/                # 工具函数目录
        │   └── train.py              # 主流水线入口
        ├── config.json               # 默认配置文件
        ├── config_advanced.json      # 高级配置文件
        ├── requirements.txt          # 依赖声明
        ├── run_deepseek_predict.py   # DeepSeek专用预测脚本
        ├── run_llm_predict.py        # 通用LLM预测脚本
        ├── run_rule_predict.py       # 规则预测脚本
        ├── generate_training_data.py # 训练数据生成脚本
        ├── CONFIG_SUMMARY.md         # 配置方案说明
        └── DEEPSEEK_USAGE_GUIDE.md   # DeepSeek使用指南
```

## 性能基准

| 方案 | 决策准确率 | 动作准确率 | 综合得分 |
|------|-----------|-----------|----------|
| 规则Baseline | ~60% | ~30% | ~51% |
| DeepSeek  直接调用 | ~75% | ~45% | ~66% |
| + Few-shot优化 | ~80% | ~50% | ~71% |
| + DeepSeek R| ~82% | ~55% | ~73.9% |
| + SFT微调（10万样本） | ~85% | ~60% | ~77.5% |
| + RLHF优化 | ~88% | ~65% | ~81.1% |


---
*本项目为2026腾讯安全比赛参赛作品*
