#!/usr/bin/env python3
"""
DeepSeek API 预测脚本
支持 DeepSeek V3 / R1 模型
"""

import os
import sys
import json
import time
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.data.parser import GameLogParser, textize_game_data
from src.inference.predictor import GamePredictor
from src.data.generator import ActionType

# DeepSeek API 配置
DEEPSEEK_CONFIG = {
    # DeepSeek V3 - 快速推理
    "v3": {
        "model": "deepseek-chat",
        "temperature": 0.3,
        "max_tokens": 500,
        "description": "DeepSeek V3 - 快速、性价比高"
    },
    # DeepSeek R1 - 深度思考
    "r1": {
        "model": "deepseek-reasoner",
        "temperature": 0.5,
        "max_tokens": 500,
        "description": "DeepSeek R1 - 深度推理，适合复杂决策"
    }
}


class DeepSeekPredictor:
    """DeepSeek API 预测器"""

    # 优化的系统提示词
    SYSTEM_PROMPT = """【角色】你是三角洲行动（Delta Force）游戏AI决策专家

【任务】分析游戏对局数据，预测玩家下一步行为

【决策类型】
- 开火：主动向敌人开枪
- 搜：搜索物资/舔包
- 救援：救助倒地队友
- 放技能：使用干员技能
- 丢雷：投掷手雷/闪光
- 避战后撤：脱离战斗/转移

【决策逻辑】
1. HP<30 → 避战后撤
2. 敌人<30m + HP充足 → 开火
3. 队友倒地 → 救援
4. 攻楼/排点 → 丢雷
5. 无敌人 + 有物资 → 搜
6. 其他 → 开火（默认）

请直接输出一个动作类型，不要解释。"""

    # Few-shot 示例
    FEW_SHOT_EXAMPLES = [
        {
            "input": """主玩家状态：生命值85，开镜状态，武器已瞄准
附近敌人：1名，距离25米
伤害统计：已造成50点伤害
局势：敌人正在逃跑""",
            "output": "开火"
        },
        {
            "input": """主玩家状态：生命值25，低速移动
附近敌人：2名，距离15米
伤害统计：已被击中2次
局势：血量危险""",
            "output": "避战后撤"
        },
        {
            "input": """主玩家状态：生命值100，满状态
附近敌人：0名
物资提示：附近有高级物资点
局势：安全区域""",
            "output": "搜"
        }
    ]

    def __init__(self, model_type: str = "v3", api_key: str = None):
        """
        初始化预测器

        Args:
            model_type: 'v3' 快速模型 或 'r1' 深度推理模型
            api_key: DeepSeek API Key（优先使用传入值，否则从环境变量读取）
        """
        self.config = DEEPSEEK_CONFIG.get(model_type, DEEPSEEK_CONFIG["v3"])
        self.model = self.config["model"]
        self.temperature = self.config["temperature"]
        self.max_tokens = self.config["max_tokens"]

        # 初始化LLM客户端
        self.api_key = api_key or os.environ.get('DEEPSEEK_API_KEY')
        self.client = self._init_client()

        print(f"使用模型: {self.model}")
        print(f"描述: {self.config['description']}")

    def _init_client(self):
        """初始化DeepSeek官方客户端（OpenAI风格）"""
        try:
            from openai import OpenAI
            # 初始化OpenAI客户端（适配DeepSeek）
            client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.deepseek.com"
            )

            # 验证API Key是否存在
            if not self.api_key:
                raise ValueError("DEEPSEEK_API_KEY 未设置，请通过环境变量或参数传入")

            return client
        except ImportError:
            print("Warning: openai SDK 未安装，将使用模拟模式（执行: pip3 install openai 安装）")
            return None
        except ValueError as e:
            print(f"Warning: {e}，将使用模拟模式")
            return None

    def build_prompt(self, game_text: str) -> str:
        """构建用户Prompt"""
        # 构建 Few-shot 格式
        few_shot = "\n\n".join([
            f"【示例{idx + 1}】\n{g['input']}\n→ {g['output']}"
            for idx, g in enumerate(self.FEW_SHOT_EXAMPLES)
        ])

        prompt = f"""【任务】分析游戏数据，预测玩家行为

{few_shot}

【待预测】
{game_text}

【输出】直接输出一个动作类型："""

        return prompt

    def predict(self, game_text: str) -> Dict[str, Any]:
        """
        单条预测

        Args:
            game_text: 游戏数据文本化结果

        Returns:
            {'decision_type': '交战/避战', 'action_type': '开火/搜/...', 'raw': '原始响应'}
        """
        if not self.client:
            # 模拟模式
            return self._simulate_predict(game_text)

        # 构建消息列表（符合DeepSeek官方格式）
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": self.build_prompt(game_text)}
        ]

        try:
            # 调用DeepSeek官方API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=False
            )

            # 解析响应
            content = response.choices[0].message.content.strip()
            action = self._normalize_action(content)
            decision = ActionType.get_category(action)

            return {
                'decision_type': decision,
                'action_type': action,
                'raw_response': content,
                'model': self.model,
                'simulated': False
            }

        except Exception as e:
            print(f"API调用失败: {str(e)}，切换到模拟模式")
            return self._simulate_predict(game_text)

    def predict_from_file(self, filepath: str) -> Dict[str, Any]:
        """从文件预测"""
        game_log = GameLogParser.parse_file(filepath)

        if not game_log.players:
            return {'error': '无法解析玩家信息', 'source_file': os.path.basename(filepath)}

        main_player = list(game_log.players.keys())[-1]
        game_text = textize_game_data(game_log, main_player)

        return self.predict(game_text)

    def batch_predict(self, filepaths: List[str], delay: float = 0.5) -> List[Dict[str, Any]]:
        """
        批量预测

        Args:
            filepaths: 文件路径列表
            delay: 请求间隔（秒），避免触发限流

        Returns:
            预测结果列表
        """
        results = []

        for i, filepath in enumerate(filepaths, 1):
            print(f"预测 {i}/{len(filepaths)}: {os.path.basename(filepath)}")

            result = self.predict_from_file(filepath)
            result['source_file'] = os.path.basename(filepath)
            results.append(result)

            # 限流
            time.sleep(delay)

        return results

    def _normalize_action(self, action: str) -> str:
        """标准化动作"""
        action_map = {
            '开火': ['开火', '射击', '开枪', 'fire', 'attack'],
            '搜': ['搜', '搜索', '舔包', '拾取', 'loot'],
            '救援': ['救援', '救', '拉人', 'rescue', 'revive'],
            '放技能': ['技能', 'skill', '使用技能'],
            '丢雷': ['丢雷', '投掷', '雷', 'throw', 'grenade'],
            '避战后撤': ['避战', '后撤', '逃跑', '撤退', '转移', 'evade', 'retreat']
        }

        action = action.strip()
        for std_action, keywords in action_map.items():
            if any(kw.lower() in action.lower() for kw in keywords):
                return std_action

        return '开火'  # 默认

    def _simulate_predict(self, game_text: str) -> Dict[str, Any]:
        """模拟预测（无API时）"""
        import re

        # 简单规则模拟
        health_match = re.search(r'生命值(\d+(?:\.\d+)?)', game_text)
        health = float(health_match.group(1)) if health_match else 100.0

        nearby_match = re.search(r'附近有(\d+)名敌人', game_text)
        nearby = int(nearby_match.group(1)) if nearby_match else 0

        is_ads = '正在开镜' in game_text
        has_teammate_down = '队友倒地' in game_text
        has_building = '攻楼' in game_text or '排点' in game_text

        # 完善模拟逻辑，匹配决策规则
        if health < 30:
            action = '避战后撤'
        elif has_teammate_down:
            action = '救援'
        elif has_building:
            action = '丢雷'
        elif nearby > 0 and health >= 30:
            action = '开火'
        elif nearby == 0 and ('物资' in game_text or '舔包' in game_text):
            action = '搜'
        else:
            action = '开火'

        decision = ActionType.get_category(action)

        return {
            'decision_type': decision,
            'action_type': action,
            'raw_response': action,
            'model': self.model,
            'simulated': True
        }

    def save_excel(self, results: List[Dict[str, Any]], output_path: str):
        """保存为Excel"""
        df = pd.DataFrame([{
            '题目序号': i + 1,
            '意图决策': r.get('decision_type', ''),
            '动作行为': r.get('action_type', ''),
            '来源文件': r.get('source_file', ''),
            '模型': r.get('model', ''),
            '是否模拟': r.get('simulated', False)
        } for i, r in enumerate(results)])

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        df.to_excel(output_path, index=False, sheet_name='题目答案')
        print(f"答案已保存: {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='DeepSeek 游戏行为预测')
    parser.add_argument('--test-dir', type=str, default='/workspace/projects/fetch_files',
                        help='测试数据目录')
    parser.add_argument('--output', type=str, default='/workspace/projects/training/output/deepseek_predictions.xlsx',
                        help='输出文件路径')
    parser.add_argument('--model', type=str, choices=['v3', 'r1'], default='v3',
                        help='模型类型: v3(快速) 或 r1(深度推理)')
    parser.add_argument('--delay', type=float, default=0.5,
                        help='请求间隔（秒）')
    parser.add_argument('--api-key', type=str, default=None,
                        help='DeepSeek API Key（优先使用此参数，否则读取环境变量 DEEPSEEK_API_KEY）')

    args = parser.parse_args()

    print("=" * 60)
    print("DeepSeek 游戏行为预测")
    print("=" * 60)

    # 初始化预测器
    predictor = DeepSeekPredictor(model_type=args.model, api_key=args.api_key)

    # 获取测试文件
    test_files = []
    if os.path.exists(args.test_dir):
        test_files = [
                         os.path.join(args.test_dir, f)
                         for f in os.listdir(args.test_dir)
                         if f.endswith('.txt') and not f.startswith('3')
                     ][:10]  # 限制数量
    else:
        print(f"警告: 测试目录 {args.test_dir} 不存在")

    print(f"\n找到 {len(test_files)} 个测试文件")

    if test_files:
        # 批量预测
        results = predictor.batch_predict(test_files, delay=args.delay)

        # 统计
        decision_counts = {}
        action_counts = {}
        simulate_count = sum(1 for r in results if r.get('simulated', False))

        for r in results:
            if 'error' in r:
                continue
            dt = r.get('decision_type', '')
            at = r.get('action_type', '')
            decision_counts[dt] = decision_counts.get(dt, 0) + 1
            action_counts[at] = action_counts.get(at, 0) + 1

        print("\n===== 预测统计 =====")
        print(f"模拟预测数量: {simulate_count}/{len(results)}")
        print(f"决策分布: {decision_counts}")
        print(f"动作分布: {action_counts}")

        # 保存
        predictor.save_excel(results, args.output)
    else:
        print("无测试文件，跳过预测")


if __name__ == '__main__':
    main()