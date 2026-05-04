#!/usr/bin/env python3
"""
DeepSeek API 预测脚本
支持 DeepSeek V3 / R1 模型
适配文件名格式：0001.txt ~ 1000.txt（四位数字前导零）
每100个文件为一批次保存，中断不丢数据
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

# DeepSeek API 基础地址（官方固定）
DEEPSEEK_BASE_URL = "https://api.deepseek.com"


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
            api_key: DeepSeek API Key（优先级：参数 > 环境变量 > 默认）
        """
        self.config = DEEPSEEK_CONFIG.get(model_type, DEEPSEEK_CONFIG["v3"])
        self.model = self.config["model"]
        self.temperature = self.config["temperature"]
        self.max_tokens = self.config["max_tokens"]

        # 初始化LLM客户端（DeepSeek官方OpenAI兼容方式）
        self.client = self._init_client(api_key)

        print(f"使用模型: {self.model}")
        print(f"描述: {self.config['description']}")

    def _init_client(self, api_key: str = None):
        """初始化DeepSeek API客户端（官方OpenAI兼容方式）"""
        try:
            from openai import OpenAI

            # 优先使用传入的API Key，其次读取环境变量DEEPSEEK_API_KEY
            final_api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")

            if not final_api_key:
                print("Warning: 未找到DeepSeek API Key，将使用模拟模式")
                print("提示：请设置环境变量DEEPSEEK_API_KEY或通过--api-key参数传入")
                return None

            # 初始化OpenAI兼容客户端
            client = OpenAI(
                api_key=final_api_key,
                base_url=DEEPSEEK_BASE_URL
            )

            print("DeepSeek API客户端初始化成功")
            return client

        except ImportError:
            print("Warning: openai库未安装，将使用模拟模式")
            print("提示：请执行 pip install openai 安装依赖")
            return None

    def build_prompt(self, game_text: str) -> str:
        """构建Prompt"""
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

        prompt = self.build_prompt(game_text)

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=False
            )

            content = response.choices[0].message.content

            action = self._normalize_action(content.strip())
            decision = ActionType.get_category(action)

            return {
                'decision_type': decision,
                'action_type': action,
                'raw_response': content,
                'model': self.model
            }

        except Exception as e:
            print(f"API调用失败: {e}")
            print("将使用模拟模式继续处理")
            return self._simulate_predict(game_text)

    def predict_from_file(self, filepath: str) -> Dict[str, Any]:
        """从文件预测"""
        game_log = GameLogParser.parse_file(filepath)

        if not game_log.players:
            return {'error': '无法解析玩家信息'}

        main_player = list(game_log.players.keys())[-1]
        game_text = textize_game_data(game_log, main_player)

        return self.predict(game_text)

    def batch_predict(self, filepaths: List[str], batch_num: int, delay: float = 0.5) -> List[Dict[str, Any]]:
        """
        单批次预测

        Args:
            filepaths: 本批次的文件路径列表
            batch_num: 批次编号（用于日志和保存）
            delay: 请求间隔（秒），避免触发限流

        Returns:
            本批次预测结果列表
        """
        results = []
        total = len(filepaths)

        print(f"\n===== 开始处理第 {batch_num} 批次（共 {total} 个文件）=====")
        for i, filepath in enumerate(filepaths, 1):
            filename = os.path.basename(filepath)
            print(f"批次 {batch_num} - 处理 {i}/{total}: {filename}")

            result = self.predict_from_file(filepath)
            result['source_file'] = filename
            result['file_number'] = int(Path(filename).stem)  # 记录原始文件数字编号（1-1000）
            result['batch_num'] = batch_num
            results.append(result)

            # 限流
            time.sleep(delay)

        # 输出本批次统计
        self._print_batch_stats(results, batch_num)
        return results

    def _print_batch_stats(self, results: List[Dict[str, Any]], batch_num: int):
        """打印单批次统计信息"""
        decision_counts = {}
        action_counts = {}
        for r in results:
            dt = r.get('decision_type', '')
            at = r.get('action_type', '')
            decision_counts[dt] = decision_counts.get(dt, 0) + 1
            action_counts[at] = action_counts.get(at, 0) + 1

        print(f"\n第 {batch_num} 批次统计:")
        print(f"  决策分布: {decision_counts}")
        print(f"  动作分布: {action_counts}")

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

        if health < 30:
            return {'decision_type': '避战', 'action_type': '避战后撤', 'raw_response': '避战后撤', 'simulated': True}
        elif nearby > 0 and is_ads:
            return {'decision_type': '交战', 'action_type': '开火', 'raw_response': '开火', 'simulated': True}
        elif nearby == 0:
            return {'decision_type': '交战', 'action_type': '搜', 'raw_response': '搜', 'simulated': True}
        else:
            return {'decision_type': '交战', 'action_type': '开火', 'raw_response': '开火', 'simulated': True}

    def save_batch_excel(self, results: List[Dict[str, Any]], output_path: str, batch_num: int, mode: str = "separate"):
        """
        保存单批次结果到Excel

        Args:
            results: 本批次结果列表
            output_path: 基础输出路径
            batch_num: 批次编号
            mode: 保存模式
                  - separate: 每个批次生成独立文件（推荐，中断后易恢复）
                  - single: 所有批次保存到同一个文件的不同Sheet
        """
        # 构造数据框（新增文件编号列，与0001-1000对应）
        df = pd.DataFrame([{
            '文件编号': r.get('file_number', ''),  # 原始文件数字编号（1-1000）
            '文件名': r.get('source_file', ''),  # 原始文件名（0001.txt）
            '批次号': batch_num,
            '批次内序号': i + 1,
            '意图决策': r.get('decision_type', ''),
            '动作行为': r.get('action_type', ''),
            '模型': r.get('model', '')
        } for i, r in enumerate(results)])

        # 处理保存路径
        if mode == "separate":
            # 模式1：独立文件（推荐）
            base_name = Path(output_path).stem
            ext = Path(output_path).suffix
            batch_output_path = str(Path(output_path).parent / f"{base_name}_batch_{batch_num:02d}{ext}")

            df.to_excel(batch_output_path, index=False, sheet_name=f'批次{batch_num}')
            print(f"\n第 {batch_num} 批次结果已保存: {batch_output_path}")

        elif mode == "single":
            # 模式2：单文件多Sheet
            with pd.ExcelWriter(output_path, mode='a', engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name=f'批次{batch_num:02d}')
            print(f"\n第 {batch_num} 批次结果已追加到: {output_path} (Sheet: 批次{batch_num:02d})")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='DeepSeek 游戏行为预测（适配0001-1000.txt）')
    parser.add_argument('--test-dir', type=str, default='/workspace/projects/fetch_files',
                        help='测试数据目录（包含0001.txt~1000.txt）')
    parser.add_argument('--output', type=str, default='/workspace/projects/training/output/deepseek_predictions.xlsx',
                        help='输出文件基础路径')
    parser.add_argument('--model', type=str, choices=['v3', 'r1'], default='v3',
                        help='模型类型: v3(快速) 或 r1(深度推理)')
    parser.add_argument('--delay', type=float, default=0.5,
                        help='请求间隔（秒），避免触发限流')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='每批次处理文件数（默认100）')
    parser.add_argument('--save-mode', type=str, choices=['separate', 'single'], default='separate',
                        help='保存模式：separate(独立文件)/single(单文件多Sheet)')
    parser.add_argument('--start-num', type=int, default=1,
                        help='起始文件编号（默认1，即从0001.txt开始）')
    parser.add_argument('--end-num', type=int, default=1000,
                        help='结束文件编号（默认1000，即到1000.txt结束）')
    parser.add_argument('--api-key', type=str, default=None,
                        help='DeepSeek API Key（也可通过环境变量DEEPSEEK_API_KEY设置）')

    args = parser.parse_args()

    print("=" * 60)
    print("DeepSeek 游戏行为预测（适配0001-1000.txt四位数字标号）")
    print("=" * 60)

    # 初始化预测器
    predictor = DeepSeekPredictor(model_type=args.model, api_key=args.api_key)

    # 严格过滤并排序0001.txt~1000.txt文件
    test_files = []
    for f in os.listdir(args.test_dir):
        if not f.endswith('.txt'):
            continue

        stem = Path(f).stem
        # 仅匹配纯数字文件名，且在指定范围内
        if not stem.isdigit():
            continue

        file_num = int(stem)
        if args.start_num <= file_num <= args.end_num:
            test_files.append(os.path.join(args.test_dir, f))

    # 按文件数字编号严格升序排序（确保0001→0002→...→1000）
    test_files.sort(key=lambda x: int(Path(x).stem))

    print(f"\n找到 {len(test_files)} 个有效文件（{args.start_num:04d}.txt ~ {args.end_num:04d}.txt）")
    print(f"每批次处理 {args.batch_size} 个文件，保存模式：{args.save_mode}")

    if len(test_files) == 0:
        print("错误：未找到符合条件的文件，请检查目录和文件格式")
        sys.exit(1)

    # 拆分文件为多个批次
    batches = [
        test_files[i:i + args.batch_size]
        for i in range(0, len(test_files), args.batch_size)
    ]
    total_batches = len(batches)
    print(f"共分为 {total_batches} 个批次处理")

    # 全局统计初始化
    global_decision_counts = {}
    global_action_counts = {}

    # 逐批次处理并保存
    for batch_num, batch_files in enumerate(batches, 1):
        # 处理本批次
        batch_results = predictor.batch_predict(batch_files, batch_num, delay=args.delay)

        # 保存本批次结果
        predictor.save_batch_excel(batch_results, args.output, batch_num, mode=args.save_mode)

        # 更新全局统计
        for r in batch_results:
            dt = r.get('decision_type', '')
            at = r.get('action_type', '')
            global_decision_counts[dt] = global_decision_counts.get(dt, 0) + 1
            global_action_counts[at] = global_action_counts.get(at, 0) + 1

        # 输出全局统计（截至当前批次）
        print(f"\n===== 截至第 {batch_num}/{total_batches} 批次 全局统计 =====")
        print(f"已处理文件数: {batch_num * args.batch_size}")
        print(f"全局决策分布: {global_decision_counts}")
        print(f"全局动作分布: {global_action_counts}")
        print("=" * 60)

    # 最终输出全局统计
    print("\n===== 所有批次处理完成 =====")
    print(f"总处理文件数: {len(test_files)}")
    print(f"最终全局决策分布: {global_decision_counts}")
    print(f"最终全局动作分布: {global_action_counts}")


if __name__ == '__main__':
    main()