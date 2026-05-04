"""
数据解析模块
解析游戏日志文件，提取特征和标签
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

class ActionType(Enum):
    """6类决策行为"""
    FIRE = "开火"           # 交战类
    SEARCH = "搜"          # 交战类
    RESCUE = "救援"        # 交战类
    SKILL = "放技能"       # 交战类
    THROW = "丢雷"         # 交战类
    EVADE = "避战后撤"      # 避战类
    
    @classmethod
    def get_category(cls, action: str) -> str:
        """获取决策大类：交战/避战"""
        combat_actions = [cls.FIRE.value, cls.SEARCH.value, cls.RESCUE.value, 
                         cls.SKILL.value, cls.THROW.value]
        if action in combat_actions:
            return "交战"
        elif action == cls.EVADE.value:
            return "避战"
        return "未知"

@dataclass
class PlayerInfo:
    """玩家基础信息"""
    player_id: str
    x: float
    y: float
    z: float
    weapon_yaw: float
    weapon_pitch: float
    speed_x: float
    speed_y: float
    speed_z: float
    health: float
    is_ads: bool  # 是否开镜
    agent_name: str = ""  # 干员名

@dataclass
class GameEvent:
    """游戏事件"""
    timestamp: float
    event_type: str
    data: Dict[str, Any]
    
@dataclass
class GameLog:
    """游戏日志"""
    timestamp: float
    events: List[GameEvent]
    players: Dict[str, PlayerInfo]
    damage_events: List[Dict]
    death_events: List[Dict]
    label_action: Optional[str] = None  # 决策标签

class GameLogParser:
    """游戏日志解析器"""
    
    # 日志类型正则表达式
    PATTERNS = {
        'game_start': r'^([\d.]+)\|游戏开始\|(\d+)\|(\d+)\|(.+)$',
        'player_info': r'^([\d.]+)\|玩家基础信息\|玩家(\d+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]*)\|(.*)$',
        'damage': r'^([\d.]+)\|玩家造成伤害\|(\d+)\|(\d+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]*)\|(.*)$',
        'knockdown': r'^([\d.]+)\|玩家击倒\|(\d+)\|(\d+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)$',
        'death': r'^([\d.]+)\|玩家死亡\|(\d+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)$',
        'loot': r'^([\d.]+)\|可搜索的散点物资\|(\d+)\|([^|]+)\|([^|]+)\|([^|]+)$',
        'skill': r'^([\d.]+)\|技能生效\|(\d+)\|(\d+)\|(.+)$',
        'ping': r'^([\d.]+)\|标点\|(\d+)\|(\d+)\|([^|]+)\|([^|]+)\|([^|]+)$',
        'action': r'^([\d.]+)\|动作\|(\d+)\|(.+)$',
        # 决策类
        'fire': r'^([\d.]+)\|\(决策\)开火\|(\d+)\|([^|]+)\|([^|]+)$',
        'search': r'^([\d.]+)\|\(决策\)搜\|(\d+)\|(\d+)\|(.+)$',
        'rescue': r'^([\d.]+)\|\(决策\)救援\|(\d+)\|(\d+)\|(.+)$',
        'skill_cast': r'^([\d.]+)\|\(决策\)放技能\|(\d+)\|(.+)$',
        'throw': r'^([\d.]+)\|\(决策\)丢雷\|(\d+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|(.*)$',
    }
    
    @classmethod
    def parse_line(cls, line: str) -> Optional[GameEvent]:
        """解析单行日志"""
        line = line.strip()
        if not line:
            return None
            
        # 尝试匹配各类型
        for event_type, pattern in cls.PATTERNS.items():
            match = re.match(pattern, line)
            if match:
                timestamp = float(match.group(1))
                groups = match.groups()
                return GameEvent(
                    timestamp=timestamp,
                    event_type=event_type,
                    data={'groups': groups[1:]}  # 去掉时间戳
                )
        
        return None
    
    @classmethod
    def parse_file(cls, filepath: str) -> GameLog:
        """解析整个游戏日志文件"""
        events = []
        players = {}
        damage_events = []
        death_events = []
        label_action = None
        
        current_timestamp = 0.0
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                event = cls.parse_line(line)
                if event:
                    events.append(event)
                    current_timestamp = event.timestamp
                    
                    # 提取玩家信息
                    if event.event_type == 'player_info':
                        data = event.data['groups']
                        player_id = data[0]
                        
                        # 尝试安全解析health字段
                        try:
                            # data[14] 是 health，可能格式为 "67.6||关镜" 需要特殊处理
                            health_str = str(data[14]) if data[14] else '100.0'
                            health = float(health_str.split('|')[0]) if health_str else 100.0
                        except (ValueError, IndexError):
                            health = 100.0
                        
                        players[player_id] = PlayerInfo(
                            player_id=player_id,
                            x=float(data[1]) if data[1] else 0.0,
                            y=float(data[2]) if data[2] else 0.0,
                            z=float(data[3]) if data[3] else 0.0,
                            weapon_yaw=float(data[4]) if data[4] else 0.0,
                            weapon_pitch=float(data[5]) if data[5] else 0.0,
                            speed_x=float(data[6]) if data[6] else 0.0,
                            speed_y=float(data[7]) if data[7] else 0.0,
                            speed_z=float(data[8]) if data[8] else 0.0,
                            health=health,
                            is_ads='开镜' in (data[-1] if data[-1] else ''),
                            agent_name=data[-2] if len(data) > 20 else ''
                        )
                    
                    # 提取伤害事件
                    elif event.event_type == 'damage':
                        damage_events.append({
                            'timestamp': event.timestamp,
                            'attacker': event.data['groups'][0],
                            'target': event.data['groups'][1],
                            'damage': float(event.data['groups'][11])
                        })
                    
                    # 提取死亡事件
                    elif event.event_type == 'death':
                        death_events.append({
                            'timestamp': event.timestamp,
                            'player': event.data['groups'][0],
                            'reason': event.data['groups'][1]
                        })
                    
                    # 提取决策标签
                    elif event.event_type in ['fire', 'search', 'rescue', 'skill_cast', 'throw', 'evade']:
                        # 决策类事件作为标签
                        label_action = event.event_type
        
        return GameLog(
            timestamp=current_timestamp,
            events=events,
            players=players,
            damage_events=damage_events,
            death_events=death_events,
            label_action=label_action
        )
    
    @classmethod
    def extract_features(cls, game_log: GameLog, main_player_id: str) -> Dict[str, Any]:
        """提取主玩家的特征"""
        features = {
            'player_info': None,
            'nearby_enemies': [],
            'health': 100.0,
            'is_ads': False,
            'recent_damage_dealt': 0,
            'recent_damage_taken': 0,
            'enemy_kills': 0,
            'ally_down': 0,
            'nearby_loot': []
        }
        
        # 主玩家信息
        if main_player_id in game_log.players:
            player = game_log.players[main_player_id]
            features['player_info'] = {
                'x': player.x,
                'y': player.y,
                'z': player.z,
                'weapon_yaw': player.weapon_yaw,
                'health': player.health,
                'is_ads': player.is_ads,
                'speed': (player.speed_x**2 + player.speed_y**2 + player.speed_z**2)**0.5
            }
            features['health'] = player.health
            features['is_ads'] = player.is_ads
        
        # 伤害统计
        for dmg in game_log.damage_events:
            if str(dmg['attacker']) == main_player_id:
                features['recent_damage_dealt'] += dmg['damage']
            if str(dmg['target']) == main_player_id:
                features['recent_damage_taken'] += dmg['damage']
        
        # 击杀/倒下统计
        features['enemy_kills'] = len(game_log.death_events)
        
        # 附近敌人（基于位置）
        main_pos = features['player_info']
        if main_pos:
            for pid, player in game_log.players.items():
                if pid != main_player_id:
                    dist = ((player.x - main_pos['x'])**2 + 
                           (player.z - main_pos['z'])**2)**0.5
                    if dist < 500:  # 50米内
                        features['nearby_enemies'].append({
                            'player_id': pid,
                            'distance': dist,
                            'health': player.health,
                            'agent': player.agent_name
                        })
        
        return features


def textize_game_data(game_log: GameLog, main_player_id: str) -> str:
    """将游戏数据转换为自然语言描述"""
    features = GameLogParser.extract_features(game_log, main_player_id)
    
    lines = []
    
    # 基础状态
    if features['player_info']:
        p = features['player_info']
        lines.append(f"主玩家状态：位于坐标({p['x']:.1f}, {p['y']:.1f}, {p['z']:.1f})，")
        lines.append(f"生命值{p['health']:.0f}，武器朝向{p['weapon_yaw']:.1f}度，")
        lines.append(f"移动速度{p['speed']:.1f}，{'正在开镜' if p['is_ads'] else '关镜状态'}。")
    
    # 附近敌人
    if features['nearby_enemies']:
        lines.append(f"附近有{len(features['nearby_enemies'])}名敌人：")
        for enemy in sorted(features['nearby_enemies'], key=lambda x: x['distance'])[:3]:
            lines.append(f"- {enemy['agent']}（ID:{enemy['player_id']}），距离{enemy['distance']:.1f}米，生命值{enemy['health']:.0f}")
    else:
        lines.append("视野内无敌人。")
    
    # 伤害统计
    lines.append(f"造成伤害{features['recent_damage_dealt']:.0f}，承受伤害{features['recent_damage_taken']:.0f}。")
    
    return ''.join(lines)


if __name__ == '__main__':
    # 测试解析
    parser = GameLogParser()
    game_log = parser.parse_file('/workspace/projects/fetch_files/0001.txt')
    
    print(f"解析完成：")
    print(f"- 总事件数: {len(game_log.events)}")
    print(f"- 玩家数: {len(game_log.players)}")
    print(f"- 伤害事件: {len(game_log.damage_events)}")
    print(f"- 死亡事件: {len(game_log.death_events)}")
    print(f"- 标签动作: {game_log.label_action}")
    
    # 测试特征提取
    if game_log.players:
        main_player = list(game_log.players.keys())[0]
        features = parser.extract_features(game_log, main_player)
        print(f"\n主玩家 {main_player} 特征：")
        print(features)
