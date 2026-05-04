#!/usr/bin/env python3
"""
LLM预测脚本
使用大模型进行游戏行为预测
"""

import os
import sys
import json
import time
import pandas as pd
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.data.parser import GameLogParser, textize_game_data
from src.inference.predictor import GamePredictor

def main():
    print("="*60)
    print("游戏行为预测 - LLM版本")
    print("="*60)
    
    # 配置
    test_dir = "/path/to/your/test/data"  # TODO: 修改为实际测试数据路径
    output_path = "/workspace/projects/training/output/llm_predictions.xlsx"
    model = "doubao-seed-1-8-251228"  # 可选: deepseek-v3-2-251201, kimi-k2-5-260127
    
    # 检查测试数据
    if not os.path.exists(test_dir):
        print(f"测试数据目录不存在: {test_dir}")
        test_dir = "/workspace/projects/fetch_files"
        print(f"使用示例数据: {test_dir}")
    
    # 获取测试文件
    test_files = [f for f in os.listdir(test_dir) if f.endswith('.txt')]
    
    if not test_files:
        print(f"未找到测试文件(.txt)")
        return
    
    print(f"\n找到 {len(test_files)} 个测试文件")
    print(f"使用模型: {model}")
    
    # 初始化预测器
    print("\n初始化LLM预测器...")
    predictor = GamePredictor(model=model)
    
    # 预测
    results = []
    errors = 0
    
    for i, filename in enumerate(sorted(test_files), 1):
        filepath = os.path.join(test_dir, filename)
        
        try:
            print(f"预测 {i}/{len(test_files)}: {filename}")
            
            result = predictor.predict_from_file(filepath)
            
            results.append({
                '题目序号': i,
                '意图决策': result.get('decision_type', ''),
                '动作行为': result.get('action_type', ''),
                '来源文件': filename,
                '置信度': result.get('confidence', 0),
                'reasoning': result.get('reasoning', '')
            })
            
            # 避免请求过快
            time.sleep(0.5)
            
        except Exception as e:
            print(f"  处理失败: {e}")
            errors += 1
            results.append({
                '题目序号': i,
                '意图决策': '未知',
                '动作行为': '未知',
                '来源文件': filename,
                '置信度': 0,
                'reasoning': str(e)
            })
    
    print(f"\n预测完成！成功: {len(results)-errors}，失败: {errors}")
    
    # 统计
    decision_counts = {}
    action_counts = {}
    for r in results:
        dt = r['意图决策']
        at = r['动作行为']
        decision_counts[dt] = decision_counts.get(dt, 0) + 1
        action_counts[at] = action_counts.get(at, 0) + 1
    
    print("\n决策类型分布:")
    for k, v in sorted(decision_counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v} ({v/len(results)*100:.1f}%)")
    
    print("\n动作类型分布:")
    for k, v in sorted(action_counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v} ({v/len(results)*100:.1f}%)")
    
    # 保存Excel
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 主答案表
    df_answer = pd.DataFrame([{
        '题目序号': r['题目序号'],
        '意图决策': r['意图决策'],
        '动作行为': r['动作行为']
    } for r in results])
    df_answer.to_excel(output_path, index=False, sheet_name='题目答案')
    
    # 详细信息表
    df_detail = pd.DataFrame(results)
    detail_path = output_path.replace('.xlsx', '_detail.xlsx')
    df_detail.to_excel(detail_path, index=False, sheet_name='详细信息')
    
    print(f"\n答案已保存: {output_path}")
    print(f"详细信息: {detail_path}")


if __name__ == '__main__':
    main()
