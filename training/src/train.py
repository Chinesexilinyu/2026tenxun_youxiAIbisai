"""
主训练脚本
整合数据处理、模型调用和预测
"""

import os
import sys
import json
import argparse
from pathlib import Path

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from data.parser import GameLogParser, textize_game_data
from data.generator import TrainingDataGenerator, generate_answer_template
from inference.predictor import GamePredictor, RuleBasedPredictor


class GameAIPipeline:
    """游戏AI训练预测流水线"""
    
    def __init__(self, config_path: str = None):
        """初始化流水线"""
        self.config = self._load_config(config_path)
        self.predictor = None
        self.rule_predictor = RuleBasedPredictor()
        
    def _load_config(self, config_path: str = None) -> dict:
        """加载配置"""
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        # 默认配置
        return {
            'model': 'doubao-seed-1-8-251228',
            'temperature': 0.3,
            'max_tokens': 50,
            'data_dir': './data',
            'output_dir': './output',
            'use_llm': True,
            'use_rules': False
        }
    
    def initialize_predictor(self):
        """初始化预测器"""
        if self.config.get('use_llm', True):
            print(f"初始化LLM预测器，模型: {self.config['model']}")
            self.predictor = GamePredictor(model=self.config['model'])
        else:
            print("使用规则预测器")
            self.predictor = self.rule_predictor
    
    def run_training_data_generation(self, data_dir: str, output_path: str):
        """生成训练数据"""
        print(f"开始生成训练数据...")
        print(f"数据目录: {data_dir}")
        print(f"输出路径: {output_path}")
        
        generator = TrainingDataGenerator(data_dir)
        
        # 生成SFT格式数据
        sft_output = output_path.replace('.jsonl', '_sft.jsonl')
        samples = generator.generate_sft_data(sft_output)
        
        # 生成Prompt格式数据
        prompt_output = output_path.replace('.jsonl', '_prompt.jsonl')
        generator.generate_prompt_data(prompt_output)
        
        print(f"训练数据生成完成！")
        return {
            'sft_file': sft_output,
            'prompt_file': prompt_output,
            'sample_count': len(samples)
        }
    
    def run_prediction(self, test_data_dir: str, output_path: str) -> list:
        """运行预测"""
        print(f"开始预测...")
        print(f"测试数据目录: {test_data_dir}")
        print(f"输出路径: {output_path}")
        
        self.initialize_predictor()
        
        # 获取测试文件
        test_files = []
        if os.path.isdir(test_data_dir):
            test_files = [
                os.path.join(test_data_dir, f) 
                for f in os.listdir(test_data_dir) 
                if f.endswith('.txt')
            ]
        elif os.path.isfile(test_data_dir):
            test_files = [test_data_dir]
        
        print(f"找到 {len(test_files)} 个测试文件")
        
        # 批量预测
        results = []
        for i, filepath in enumerate(test_files, 1):
            print(f"预测进度: {i}/{len(test_files)}", end='\r')
            
            result = self.predictor.predict_from_file(filepath)
            result['source_file'] = os.path.basename(filepath)
            result['question_id'] = i
            results.append(result)
        
        print(f"\n预测完成！")
        
        # 保存结果
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"结果已保存: {output_path}")
        
        # 生成Excel答案
        excel_path = output_path.replace('.json', '_answers.xlsx')
        self.predictor.generate_answer_excel(results, excel_path)
        
        # 统计结果
        decision_stats = {}
        action_stats = {}
        for r in results:
            dt = r.get('decision_type', '未知')
            at = r.get('action_type', '未知')
            decision_stats[dt] = decision_stats.get(dt, 0) + 1
            action_stats[at] = action_stats.get(at, 0) + 1
        
        print("\n=== 预测统计 ===")
        print("决策类型分布:")
        for k, v in sorted(decision_stats.items(), key=lambda x: -x[1]):
            print(f"  {k}: {v} ({v/len(results)*100:.1f}%)")
        print("\n动作类型分布:")
        for k, v in sorted(action_stats.items(), key=lambda x: -x[1]):
            print(f"  {k}: {v} ({v/len(results)*100:.1f}%)")
        
        return results
    
    def run_evaluation(self, predictions: list, ground_truth: list) -> dict:
        """评估预测结果"""
        # 分类任务评估
        correct_decision = 0
        correct_action = 0
        
        for pred, gt in zip(predictions, ground_truth):
            if pred.get('decision_type') == gt.get('decision_type'):
                correct_decision += 1
            if pred.get('action_type') == gt.get('action_type'):
                correct_action += 1
        
        n = len(predictions)
        metrics = {
            'decision_accuracy': correct_decision / n if n > 0 else 0,
            'action_accuracy': correct_action / n if n > 0 else 0,
            'total_samples': n,
            'correct_decision': correct_decision,
            'correct_action': correct_action
        }
        
        # 计算得分（按比赛规则）
        # 初赛：决策70% + 精确动作30%
        metrics['preliminary_score'] = metrics['decision_accuracy'] * 0.7 + metrics['action_accuracy'] * 0.3
        
        print("\n=== 评估结果 ===")
        print(f"决策准确率: {metrics['decision_accuracy']*100:.2f}%")
        print(f"动作准确率: {metrics['action_accuracy']*100:.2f}%")
        print(f"初赛得分: {metrics['preliminary_score']*100:.2f}%")
        
        return metrics


def main():
    """主入口"""
    parser = argparse.ArgumentParser(description='游戏AI训练预测流水线')
    parser.add_argument('--mode', type=str, choices=['train', 'predict', 'eval'], 
                        default='predict', help='运行模式')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--data-dir', type=str, default='./data', help='数据目录')
    parser.add_argument('--test-dir', type=str, default='./test', help='测试数据目录')
    parser.add_argument('--output', type=str, default='./output/results.json', help='输出路径')
    parser.add_argument('--model', type=str, default='doubao-seed-1-8-251228', help='模型名称')
    parser.add_argument('--use-rules', action='store_true', help='使用规则预测器')
    
    args = parser.parse_args()
    
    # 创建流水线
    pipeline = GameAIPipeline(args.config)
    
    if args.use_rules:
        pipeline.config['use_llm'] = False
    
    # 根据模式运行
    if args.mode == 'train':
        pipeline.run_training_data_generation(args.data_dir, args.output)
    
    elif args.mode == 'predict':
        pipeline.run_prediction(args.test_dir, args.output)
    
    elif args.mode == 'eval':
        # 加载预测结果和真实标签
        with open(args.output, 'r') as f:
            predictions = json.load(f)
        # TODO: 加载真实标签
        # pipeline.run_evaluation(predictions, ground_truth)


if __name__ == '__main__':
    main()
