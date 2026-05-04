#!/usr/bin/env python3
"""
训练数据生成脚本
从原始日志生成SFT微调数据
"""

import os
import sys
import json
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.data.generator import TrainingDataGenerator

def main():
    print("="*60)
    print("训练数据生成")
    print("="*60)
    
    # 配置
    data_dir = "/path/to/your/training/data"  # TODO: 修改为实际训练数据路径
    output_path = "/workspace/projects/training/output/training_data.jsonl"
    
    # 检查数据目录
    if not os.path.exists(data_dir):
        print(f"数据目录不存在: {data_dir}")
        print("使用示例数据目录")
        data_dir = "/workspace/projects/fetch_files"
    
    # 统计文件
    files = [f for f in os.listdir(data_dir) if f.endswith('.txt')]
    print(f"找到 {len(files)} 个日志文件")
    
    # 生成训练数据
    generator = TrainingDataGenerator(data_dir)
    
    # 生成SFT格式
    print("\n生成SFT格式训练数据...")
    sft_output = output_path.replace('.jsonl', '_sft.jsonl')
    samples = generator.generate_sft_data(sft_output)
    
    # 生成Prompt格式
    print("\n生成Prompt格式训练数据...")
    prompt_output = output_path.replace('.jsonl', '_prompt.jsonl')
    generator.generate_prompt_data(prompt_output)
    
    print("\n" + "="*60)
    print("训练数据生成完成！")
    print(f"SFT格式: {sft_output}")
    print(f"Prompt格式: {prompt_output}")
    print("="*60)


if __name__ == '__main__':
    main()
