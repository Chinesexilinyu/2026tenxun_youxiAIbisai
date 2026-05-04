#!/usr/bin/env python3
"""
快速预测脚本
使用规则快速生成答案（Baseline）
"""

import os
import sys
import json
import pandas as pd
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.data.parser import GameLogParser, textize_game_data
from src.inference.predictor import RuleBasedPredictor

def main():
    print("="*60)
    print("游戏行为预测 - 规则Baseline")
    print("="*60)
    
    # 配置路径
    test_dir = "/path/to/your/test/data"  # TODO: 修改为实际测试数据路径
    output_path = "/workspace/projects/training/output/rule_predictions.xlsx"
    
    # 检查测试数据
    if not os.path.exists(test_dir):
        print(f"测试数据目录不存在: {test_dir}")
        print("请修改 test_dir 变量指向实际测试数据位置")
        # 使用示例数据
        test_dir = "/workspace/projects/fetch_files"
        print(f"使用示例数据: {test_dir}")
    
    # 获取测试文件
    test_files = [f for f in os.listdir(test_dir) if f.endswith('.txt')]
    
    if not test_files:
        print(f"未找到测试文件(.txt) in {test_dir}")
        return
    
    print(f"\n找到 {len(test_files)} 个测试文件")
    
    # 初始化预测器
    predictor = RuleBasedPredictor()
    
    # 预测结果
    results = []
    
    for i, filename in enumerate(sorted(test_files), 1):
        filepath = os.path.join(test_dir, filename)
        print(f"预测 {i}/{len(test_files)}: {filename}", end='\r')
        
        try:
            result = predictor.predict_from_file(filepath)
            results.append({
                '题目序号': i,
                '意图决策': result.get('decision_type', ''),
                '动作行为': result.get('action_type', ''),
                '来源文件': filename
            })
        except Exception as e:
            print(f"\n处理失败 {filename}: {e}")
            results.append({
                '题目序号': i,
                '意图决策': '未知',
                '动作行为': '未知',
                '来源文件': filename
            })
    
    print(f"\n\n预测完成！")
    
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
    
    df = pd.DataFrame(results)
    df.to_excel(output_path, index=False, sheet_name='题目答案')
    
    print(f"\n答案已保存: {output_path}")
    print("请将 Excel 文件提交到比赛平台")


if __name__ == '__main__':
    main()
