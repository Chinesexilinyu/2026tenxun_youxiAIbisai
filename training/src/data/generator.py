"""
训练数据生成模块
从原始日志生成LLM微调数据
"""

import os
import json
import glob
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from .parser import GameLogParser, textize_game_data, ActionType

@dataclass
class TrainingSample:
    """训练样本"""
    instruction: str  # 指令
    input: str        # 输入（20秒上文）
    output: str      # 输出（预测行为）
    decision_type: str  # 决策类型（交战/避战）
    action_type: str    # 行为类型（开火/搜/救援/放技能/丢雷/避战后撤）

class TrainingDataGenerator:
    """训练数据生成器"""
    
    # 系统提示词
    SYSTEM_PROMPT = """你是一个专业的游戏AI决策系统，擅长分析游戏对局数据并预测玩家行为。

游戏背景：三角洲行动（Delta Force），一款军事战术射击游戏。
干员包括：骇爪、露娜、银翼、蜂医、威龙、红狼、无名、蝶等。

决策类型：
1. 交战类：开火、搜、救援队友、放技能、丢雷
2. 避战类：避战后撤

请根据提供的游戏数据，分析当前局势，预测玩家最可能的行为决策。"""
    
    # Few-shot示例
    EXAMPLES = [
        {
            "instruction": "分析以下游戏数据，预测主玩家接下来的行为决策。",
            "input": """主玩家状态：位于坐标(3574.8, -217.4, -6334.5)，生命值67.6，武器朝向342.7度，移动速度2.3，开镜状态。
附近有3名敌人：
- 威龙（ID:4587），距离45.2米，生命值100
- 威龙（ID:7610），距离38.5米，生命值100
- 银翼（ID:8905），距离89.1米，生命值100
造成伤害0，承受伤害32.4。""",
            "output": "避战后撤",
            "decision_type": "避战",
            "action_type": "避战后撤"
        },
        {
            "instruction": "分析以下游戏数据，预测主玩家接下来的行为决策。",
            "input": """主玩家状态：位于坐标(2841.2, -183.2, -6419.3)，生命值100，武器朝向359.7度，移动速度0.8，开镜状态。
附近有2名敌人：
- 威龙（ID:5662），距离55.3米，生命值75
- 红狼（ID:2210），距离22.8米，生命值100
造成伤害150，承受伤害0。""",
            "output": "开火",
            "decision_type": "交战",
            "action_type": "开火"
        }
    ]
    
    def __init__(self, data_dir: str):
        """
        初始化数据生成器
        data_dir: 原始日志文件目录
        """
        self.data_dir = data_dir
        self.files = glob.glob(os.path.join(data_dir, '*.txt'))
        print(f"找到 {len(self.files)} 个日志文件")
    
    def parse_and_create_sample(self, filepath: str, main_player_id: str) -> TrainingSample:
        """解析文件并创建训练样本"""
        # 解析日志
        game_log = GameLogParser.parse_file(filepath)
        
        # 文本化输入
        input_text = textize_game_data(game_log, main_player_id)
        
        # 解析标签
        if game_log.label_action:
            action_type = game_log.label_action
            decision_type = ActionType.get_category(action_type)
        else:
            # 默认未知
            action_type = "未知"
            decision_type = "未知"
        
        return TrainingSample(
            instruction="分析以下游戏数据，预测主玩家接下来的行为决策。",
            input=input_text,
            output=action_type,
            decision_type=decision_type,
            action_type=action_type
        )
    
    def generate_sft_data(self, output_path: str, sample_count: int = None):
        """
        生成SFT格式的训练数据
        格式：{messages: [{role, content}]}
        """
        samples = []
        
        for filepath in self.files[:sample_count] if sample_count else self.files:
            try:
                # 解析日志
                game_log = GameLogParser.parse_file(filepath)
                
                if not game_log.players:
                    continue
                
                # 获取主玩家（取最后一个玩家基础信息行对应的玩家）
                main_player_id = list(game_log.players.keys())[-1]
                
                # 文本化输入
                input_text = textize_game_data(game_log, main_player_id)
                
                # 解析标签
                action_type = "未知"
                decision_type = "未知"
                if game_log.label_action:
                    action_type_map = {
                        'fire': '开火',
                        'search': '搜',
                        'rescue': '救援',
                        'skill_cast': '放技能',
                        'throw': '丢雷',
                        'evade': '避战后撤'
                    }
                    action_type = action_type_map.get(game_log.label_action, game_log.label_action)
                    decision_type = ActionType.get_category(action_type)
                
                # 构建SFT消息格式
                messages = [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": f"{self.EXAMPLES[0]['instruction']}\n\n{self.EXAMPLES[0]['input']}"},
                    {"role": "assistant", "content": self.EXAMPLES[0]['output']},
                    {"role": "user", "content": f"{self.EXAMPLES[1]['instruction']}\n\n{self.EXAMPLES[1]['input']}"},
                    {"role": "assistant", "content": self.EXAMPLES[1]['output']},
                    {"role": "user", "content": f"分析以下游戏数据，预测主玩家接下来的行为决策。\n\n{input_text}"},
                    {"role": "assistant", "content": action_type}
                ]
                
                samples.append({
                    "messages": messages,
                    "decision_type": decision_type,
                    "action_type": action_type,
                    "source_file": os.path.basename(filepath)
                })
                
            except Exception as e:
                print(f"处理文件 {filepath} 失败: {e}")
                continue
        
        # 保存为JSONL格式
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"生成 {len(samples)} 条训练样本，保存到 {output_path}")
        return samples
    
    def generate_prompt_data(self, output_path: str):
        """
        生成纯Prompt格式的数据（用于API调用式训练）
        """
        samples = []
        
        for filepath in self.files:
            try:
                game_log = GameLogParser.parse_file(filepath)
                
                if not game_log.players:
                    continue
                
                main_player_id = list(game_log.players.keys())[-1]
                input_text = textize_game_data(game_log, main_player_id)
                
                action_type = "未知"
                if game_log.label_action:
                    action_type_map = {
                        'fire': '开火',
                        'search': '搜',
                        'rescue': '救援',
                        'skill_cast': '放技能',
                        'throw': '丢雷',
                        'evade': '避战后撤'
                    }
                    action_type = action_type_map.get(game_log.label_action, game_log.label_action)
                
                # 构建Prompt
                prompt = f"""【任务】分析以下游戏数据，预测主玩家接下来的行为决策。

【游戏数据】
{input_text}

【决策类型】
- 交战类：开火、搜、救援队友、放技能、丢雷
- 避战类：避战后撤

【输出格式】
直接输出预测的行为类型，如：开火

【预测】
"""
                
                samples.append({
                    "prompt": prompt,
                    "response": action_type,
                    "source_file": os.path.basename(filepath)
                })
                
            except Exception as e:
                print(f"处理文件 {filepath} 失败: {e}")
                continue
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"生成 {len(samples)} 条Prompt样本，保存到 {output_path}")
        return samples


def generate_answer_template(output_path: str):
    """生成答题卡模板"""
    template = {
        "题目序号": [],
        "意图决策": [],  # 交战/避战
        "动作行为": []   # 开火/搜/救援/放技能/丢雷/避战后撤
    }
    
    for i in range(1, 1001):  # 初赛1000题
        template["题目序号"].append(i)
        template["意图决策"].append("")
        template["动作行为"].append("")
    
    import pandas as pd
    df = pd.DataFrame(template)
    df.to_excel(output_path, index=False, sheet_name='题目答案')
    print(f"答题卡模板已生成：{output_path}")


if __name__ == '__main__':
    # 测试数据生成
    generator = TrainingDataGenerator('/workspace/projects/fetch_files')
    
    # 使用0001.txt作为示例生成
    sample = generator.parse_and_create_sample(
        '/workspace/projects/fetch_files/0001.txt',
        '3233'
    )
    
    print("\n=== 示例训练样本 ===")
    print(f"指令: {sample.instruction}")
    print(f"\n输入:\n{sample.input}")
    print(f"\n输出: {sample.output}")
    print(f"决策类型: {sample.decision_type}")
    print(f"动作类型: {sample.action_type}")
