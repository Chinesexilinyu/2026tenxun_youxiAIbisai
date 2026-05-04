#!/usr/bin/env python3
"""
训练数据处理与微调配置
利用16GB训练数据进行模型微调
"""

import os
import sys
import json
import glob
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.data.parser import GameLogParser, textize_game_data
from src.data.generator import ActionType


@dataclass
class ProcessedSample:
    """处理后的训练样本"""
    input_text: str
    output_action: str
    decision_type: str
    action_type: str
    features: Dict[str, Any]
    source_file: str


class TrainingDataProcessor:
    """训练数据处理器"""
    
    def __init__(self, data_dir: str):
        """
        初始化处理器
        
        Args:
            data_dir: 原始训练数据目录
        """
        self.data_dir = data_dir
        self.files = self._discover_files()
        
        print(f"发现 {len(self.files)} 个训练文件")
        
    def _discover_files(self) -> List[str]:
        """发现所有训练文件"""
        patterns = [
            os.path.join(self.data_dir, '*.txt'),
            os.path.join(self.data_dir, '**/*.txt'),
        ]
        
        files = []
        for pattern in patterns:
            files.extend(glob.glob(pattern, recursive=True))
        
        # 去重并过滤
        files = list(set([f for f in files if os.path.isfile(f)]))
        return sorted(files)
    
    def process_file(self, filepath: str) -> List[ProcessedSample]:
        """
        处理单个文件，生成多个样本
        
        注意：同一文件可能包含多个玩家的数据
        """
        samples = []
        
        try:
            game_log = GameLogParser.parse_file(filepath)
            
            if not game_log.players:
                return samples
            
            # 获取标签
            label = self._extract_label(game_log)
            if not label:
                return samples
            
            # 为每个玩家生成样本
            for player_id, player_info in game_log.players.items():
                # 提取特征
                features = self._extract_features(game_log, player_id)
                
                # 文本化
                input_text = textize_game_data(game_log, player_id)
                
                samples.append(ProcessedSample(
                    input_text=input_text,
                    output_action=label,
                    decision_type=ActionType.get_category(label),
                    action_type=label,
                    features=features,
                    source_file=os.path.basename(filepath)
                ))
                
        except Exception as e:
            print(f"处理失败 {filepath}: {e}")
        
        return samples
    
    def _extract_label(self, game_log) -> str:
        """提取标签"""
        if not game_log.label_action:
            return None
            
        label_map = {
            'fire': '开火',
            'search': '搜',
            'rescue': '救援',
            'skill_cast': '放技能',
            'throw': '丢雷',
            'evade': '避战后撤'
        }
        
        return label_map.get(game_log.label_action, game_log.label_action)
    
    def _extract_features(self, game_log, player_id: str) -> Dict[str, Any]:
        """提取特征"""
        player = game_log.players.get(player_id)
        if not player:
            return {}
        
        # 基础特征
        features = {
            'health': player.health,
            'is_ads': player.is_ads,
            'speed': (player.speed_x**2 + player.speed_y**2 + player.speed_z**2)**0.5,
            'player_count': len(game_log.players),
            'damage_dealt': sum(d['damage'] for d in game_log.damage_events 
                               if str(d['attacker']) == player_id),
            'damage_taken': sum(d['damage'] for d in game_log.damage_events 
                               if str(d['target']) == player_id),
            'enemy_count': len(game_log.players) - 1,
            'death_count': len(game_log.death_events)
        }
        
        # 附近敌人距离
        if player:
            min_distance = float('inf')
            for pid, p in game_log.players.items():
                if pid != player_id:
                    dist = ((p.x - player.x)**2 + (p.z - player.z)**2)**0.5
                    min_distance = min(min_distance, dist)
            features['nearest_enemy_distance'] = min_distance
        
        return features
    
    def process_all(self, max_samples: int = None, shuffle: bool = True) -> List[ProcessedSample]:
        """
        处理所有文件
        
        Args:
            max_samples: 最大样本数
            shuffle: 是否打乱顺序
        """
        all_samples = []
        
        for i, filepath in enumerate(self.files):
            if (i + 1) % 100 == 0:
                print(f"处理进度: {i+1}/{len(self.files)}")
            
            samples = self.process_file(filepath)
            all_samples.extend(samples)
            
            if max_samples and len(all_samples) >= max_samples:
                break
        
        if shuffle:
            random.shuffle(all_samples)
        
        print(f"共生成 {len(all_samples)} 个样本")
        return all_samples
    
    def save_sft_format(self, samples: List[ProcessedSample], output_path: str):
        """保存为SFT格式"""
        records = []
        
        system_prompt = """你是一个专业的游戏AI决策系统，擅长分析游戏对局数据并预测玩家行为。

游戏背景：三角洲行动（Delta Force），一款军事战术射击游戏。

决策类型：
- 开火：主动向敌人开枪射击
- 搜：搜索物资或舔包
- 救援队友：救助倒地的队友
- 放技能：使用干员技能
- 丢雷：投掷手雷、闪光弹等投掷物
- 避战后撤：脱离战斗、转移位置"""
        
        for sample in samples:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"分析以下游戏数据，预测主玩家接下来的行为决策。\n\n{sample.input_text}"},
                {"role": "assistant", "content": sample.output_action}
            ]
            
            records.append({
                "messages": messages,
                "decision_type": sample.decision_type,
                "action_type": sample.action_type,
                "source_file": sample.source_file
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        
        print(f"SFT数据已保存: {output_path}")
        return records
    
    def save_classification_format(self, samples: List[ProcessedSample], output_path: str):
        """保存为分类格式（用于传统ML）"""
        records = []
        
        for sample in samples:
            # 构建特征向量描述
            features = sample.features
            
            text = f"{sample.input_text}\n\n特征：生命值{features.get('health', 0):.0f}，"
            text += f"附近敌人{features.get('enemy_count', 0)}名，"
            text += f"最近敌人距离{features.get('nearest_enemy_distance', 999):.0f}米，"
            text += f"造成伤害{features.get('damage_dealt', 0):.0f}，"
            text += f"承受伤害{features.get('damage_taken', 0):.0f}"
            
            records.append({
                "text": text,
                "decision_type": sample.decision_type,
                "action_type": sample.action_type
            })
        
        df = pd.DataFrame(records)
        df.to_csv(output_path, index=False)
        
        print(f"分类数据已保存: {output_path}")
        return records
    
    def analyze_distribution(self, samples: List[ProcessedSample]) -> Dict[str, Any]:
        """分析样本分布"""
        decision_dist = {}
        action_dist = {}
        health_dist = {'<30': 0, '30-60': 0, '60-100': 0, '100': 0}
        
        for s in samples:
            # 决策分布
            dt = s.decision_type
            decision_dist[dt] = decision_dist.get(dt, 0) + 1
            
            # 动作分布
            at = s.action_type
            action_dist[at] = action_dist.get(at, 0) + 1
            
            # 生命值分布
            h = s.features.get('health', 100)
            if h < 30:
                health_dist['<30'] += 1
            elif h < 60:
                health_dist['30-60'] += 1
            elif h < 100:
                health_dist['60-100'] += 1
            else:
                health_dist['100'] += 1
        
        return {
            'total_samples': len(samples),
            'decision_distribution': decision_dist,
            'action_distribution': action_dist,
            'health_distribution': health_dist
        }


class FineTuningConfig:
    """微调配置"""
    
    # DeepSeek 微调配置
    DEEPSEEK_FT_CONFIG = {
        "model": "deepseek-v3-2-251201",
        "train_format": "sft",
        "hyperparameters": {
            "learning_rate": 1e-5,
            "batch_size": 4,
            "epochs": 3,
            "warmup_steps": 100,
            "max_seq_length": 2048,
        },
        "system_prompt": """你是一个专业的游戏AI决策系统，擅长分析游戏对局数据并预测玩家行为。
        
请根据游戏数据预测玩家下一步动作，输出只能是以下之一：开火、搜、救援、放技能、丢雷、避战后撤"""
    }
    
    @classmethod
    def generate_ft_dataset(cls, samples: List[ProcessedSample], output_path: str):
        """生成微调数据集"""
        
        # 训练集/验证集分割
        random.seed(42)
        indices = list(range(len(samples)))
        random.shuffle(indices)
        
        train_size = int(len(samples) * 0.9)
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        train_samples = [samples[i] for i in train_indices]
        val_samples = [samples[i] for i in val_indices]
        
        # 保存
        processor = TrainingDataProcessor.__new__(TrainingDataProcessor)
        
        train_output = output_path.replace('.jsonl', '_train.jsonl')
        val_output = output_path.replace('.jsonl', '_val.jsonl')
        
        processor.save_sft_format(train_samples, train_output)
        processor.save_sft_format(val_samples, val_output)
        
        print(f"\n训练集: {len(train_samples)} 样本")
        print(f"验证集: {len(val_samples)} 样本")
        
        return {
            'train_file': train_output,
            'val_file': val_output,
            'train_size': len(train_samples),
            'val_size': len(val_samples)
        }
    
    @classmethod
    def print_config(cls):
        """打印微调配置"""
        print("\n" + "="*60)
        print("微调配置")
        print("="*60)
        for k, v in cls.DEEPSEEK_FT_CONFIG.items():
            print(f"{k}: {v}")
        print("="*60)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='训练数据处理')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='训练数据目录')
    parser.add_argument('--output', type=str, default='./output/training_data.jsonl',
                       help='输出文件')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='最大样本数')
    parser.add_argument('--analyze', action='store_true',
                       help='仅分析分布，不生成数据')
    
    args = parser.parse_args()
    
    print("="*60)
    print("训练数据处理")
    print("="*60)
    
    # 初始化处理器
    processor = TrainingDataProcessor(args.data_dir)
    
    # 分析
    if args.analyze:
        # 处理部分数据进行分析
        samples = processor.process_all(max_samples=1000)
        stats = processor.analyze_distribution(samples)
        
        print("\n样本分布统计:")
        print(f"总样本数: {stats['total_samples']}")
        print(f"\n决策类型分布: {stats['decision_distribution']}")
        print(f"\n动作类型分布: {stats['action_distribution']}")
        print(f"\n生命值分布: {stats['health_distribution']}")
    else:
        # 生成完整数据
        samples = processor.process_all(max_samples=args.max_samples)
        
        # 保存SFT格式
        processor.save_sft_format(samples, args.output)
        
        # 保存分类格式
        cls_output = args.output.replace('.jsonl', '_classification.csv')
        processor.save_classification_format(samples, cls_output)
        
        # 生成微调配置
        FineTuningConfig.print_config()
        FineTuningConfig.generate_ft_dataset(samples, args.output)


if __name__ == '__main__':
    main()
