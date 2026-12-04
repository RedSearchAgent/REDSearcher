#!/usr/bin/env python3
"""
DAG (有向无环图) 数据结构类
负责存储、操作、打印、保存和加载推理DAG
"""

from typing import Dict, List, Tuple, Set, Optional
import json
from collections import defaultdict, deque


class DAGNode:
    """DAG节点类"""
    
    def __init__(self, node_id: str, label: str = "", node_type: str = "entity", 
                 distinguish_set: Optional[Set[str]] = None):
        self.id = node_id
        self.label = label or node_id
        self.type = node_type  # "entity" 或 "literal"
        self.distinguish_set = distinguish_set or set()
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            'id': self.id,
            'label': self.label,
            'type': self.type,
            'distinguish_set': list(self.distinguish_set)
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'DAGNode':
        """从字典创建节点"""
        return cls(
            node_id=data['id'],
            label=data.get('label', data['id']),
            node_type=data.get('type', 'entity'),
            distinguish_set=set(data.get('distinguish_set', []))
        )


class DAGEdge:
    """DAG边类"""
    
    def __init__(self, from_node: str, to_node: str, relation: str, relation_label: str = "",
                 edge_type: str = "distinguish", reasoning_direction: str = "forward",
                 wikidata_direction: str = "unknown", wikidata_edge_description: str = ""):
        self.from_node = from_node
        self.to_node = to_node
        self.relation = relation
        self.relation_label = relation_label or relation
        self.type = edge_type  # 仅保留 "distinguish" 类型
        self.reasoning_direction = reasoning_direction
        self.wikidata_direction = wikidata_direction
        self.wikidata_edge_description = wikidata_edge_description
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            'from': self.from_node,
            'to': self.to_node,
            'relation': self.relation,
            'relation_label': self.relation_label,
            'type': self.type,
            'reasoning_direction': self.reasoning_direction,
            'wikidata_direction': self.wikidata_direction,
            'wikidata_edge_description': self.wikidata_edge_description
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'DAGEdge':
        """从字典创建边"""
        return cls(
            from_node=data['from'],
            to_node=data['to'],
            relation=data['relation'],
            relation_label=data.get('relation_label', data['relation']),
            edge_type=data.get('type', 'distinguish'),
            reasoning_direction=data.get('reasoning_direction', 'forward'),
            wikidata_direction=data.get('wikidata_direction', 'unknown'),
            wikidata_edge_description=data.get('wikidata_edge_description', '')
        )


class ReasoningDAG:
    """推理DAG类 - 存储和操作最终的DAG数据结构"""
    
    def __init__(self, seed_entity: str = ""):
        self.seed_entity = seed_entity
        self.nodes: Dict[str, DAGNode] = {}
        self.distinguish_edges: List[DAGEdge] = []
        self.node_labels: Dict[str, str] = {}
        self.relation_labels: Dict[str, str] = {}
        self.topological_triples: List[Dict] = []  # 拓扑排序的三元组列表
    
    def add_node(self, node: DAGNode):
        """添加节点"""
        self.nodes[node.id] = node
        # 🔑 确保node.id和node.label都不为None才添加到标签映射
        if node.label and node.id is not None:
            self.node_labels[node.id] = node.label
    
    def add_distinguish_edge(self, edge: DAGEdge):
        """添加识别集边"""
        self.distinguish_edges.append(edge)
        if edge.relation_label:
            self.relation_labels[edge.relation] = edge.relation_label
    
    def get_metadata(self) -> Dict:
        """获取元数据"""
        return {
            'total_nodes': len(self.nodes),
            'distinguish_edges_count': len(self.distinguish_edges)
        }
    
    def verify_acyclic(self) -> Tuple[bool, List[str]]:
        """验证DAG是否为有向无环图"""
        # 构建邻接表
        graph_edges = defaultdict(list)
        in_degree = defaultdict(int)
        all_nodes = set(self.nodes.keys())
        
        # 添加识别集边
        for edge in self.distinguish_edges:
            graph_edges[edge.from_node].append(edge.to_node)
            in_degree[edge.to_node] += 1
            all_nodes.add(edge.from_node)
            all_nodes.add(edge.to_node)
        
        # 确保所有节点都在in_degree中
        for node in all_nodes:
            if node not in in_degree:
                in_degree[node] = 0
        
        # 拓扑排序检测环
        queue = deque([node for node in all_nodes if in_degree[node] == 0])
        processed_count = 0
        
        while queue:
            current = queue.popleft()
            processed_count += 1
            
            for neighbor in graph_edges[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        # 如果处理的节点数等于总节点数，则无环
        is_acyclic = processed_count == len(all_nodes)
        
        # 找出参与环的节点
        cycle_nodes = [node for node in all_nodes if in_degree[node] > 0]
        
        return is_acyclic, cycle_nodes
    
    def generate_topological_triples(self):
        """生成按拓扑排序的三元组列表"""
        self.topological_triples = []
        
        # 获取有识别集的节点
        nodes_with_distinguish_set = set()
        for node_id, node in self.nodes.items():
            if node.distinguish_set:
                nodes_with_distinguish_set.add(node_id)
                nodes_with_distinguish_set.update(node.distinguish_set)
        
        if not nodes_with_distinguish_set:
            return
        
        # 构建邻接表（仅包含有识别集的节点）
        graph_edges = defaultdict(list)
        in_degree = defaultdict(int)
        
        # 添加识别集边，但只保留在nodes_with_distinguish_set中的节点
        for edge in self.distinguish_edges:
            if (edge.from_node in nodes_with_distinguish_set and 
                edge.to_node in nodes_with_distinguish_set):
                graph_edges[edge.from_node].append(edge.to_node)
                in_degree[edge.to_node] += 1
        
        # 初始化所有相关节点的入度
        for node_id in nodes_with_distinguish_set:
            if node_id not in in_degree:
                in_degree[node_id] = 0
        
        # 拓扑排序
        queue = deque([node for node in nodes_with_distinguish_set if in_degree[node] == 0])
        topo_order = []
        
        while queue:
            current = queue.popleft()
            topo_order.append(current)
            
            for neighbor in graph_edges[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        # 按拓扑顺序生成三元组
        for node_id in topo_order:
            node = self.nodes.get(node_id)
            if node and node.distinguish_set:
                # 为每个识别集节点生成指向该节点的三元组
                for edge in self.distinguish_edges:
                    if (edge.to_node == node_id and 
                        edge.from_node in nodes_with_distinguish_set):
                        triple = {
                            'from_node': edge.from_node,
                            'from_label': self.node_labels.get(edge.from_node, edge.from_node),
                            'relation': edge.relation,
                            'relation_label': edge.relation_label,
                            'to_node': edge.to_node,
                            'to_label': self.node_labels.get(edge.to_node, edge.to_node),
                            'wikidata_direction': edge.wikidata_direction,
                            'reasoning_direction': edge.reasoning_direction,
                            'description': edge.wikidata_edge_description
                        }
                        self.topological_triples.append(triple)
    
    def print_summary(self, include_labels: bool = True):
        """打印DAG总结"""
        print("🔍 DAG 结构总览")
        print("=" * 50)
        
        # 基本统计
        metadata = self.get_metadata()
        print(f"📊 节点总数: {metadata['total_nodes']}")
        print(f"🧩 识别集边数: {metadata['distinguish_edges_count']}")
        
        # 识别集信息
        print(f"\n🧩 识别集详情:")
        nodes_with_distinguish = {node_id: node for node_id, node in self.nodes.items() 
                                if node.distinguish_set}
        
        if nodes_with_distinguish:
            for node_id, node in nodes_with_distinguish.items():
                node_label = self.node_labels.get(node_id, node_id) if include_labels else node_id
                distinguish_labels = []
                for distinguish_id in node.distinguish_set:
                    distinguish_label = self.node_labels.get(distinguish_id, distinguish_id) if include_labels else distinguish_id
                    distinguish_labels.append(distinguish_label)
                
                print(f"   🔗 {node_label}: {distinguish_labels}")
        else:
            print("   暂无识别集")
        
        # 边的详情
        print(f"\n🔗 边详情:")
        print("   识别集边:")
        for edge in self.distinguish_edges:
            from_label = self.node_labels.get(edge.from_node, edge.from_node) if include_labels else edge.from_node
            to_label = self.node_labels.get(edge.to_node, edge.to_node) if include_labels else edge.to_node
            wikidata_desc = edge.wikidata_edge_description
            if include_labels and wikidata_desc:  # 确保wikidata_desc不为None
                # 替换ID为标签
                for node_id, label in self.node_labels.items():
                    # 确保node_id和label都不为None
                    if node_id is not None and label is not None:
                        wikidata_desc = wikidata_desc.replace(node_id, label)
            print(f"     {from_label} ←→ {to_label} | Wikidata: {wikidata_desc or 'unknown'}")
    
    def to_dict(self) -> Dict:
        """转换为字典格式（用于JSON序列化）"""
        # 生成拓扑排序的三元组
        self.generate_topological_triples()
        
        return {
            'metadata': self.get_metadata(),
            'seed_entity': self.seed_entity,
            'nodes': {node_id: node.to_dict() for node_id, node in self.nodes.items()},
            'edges': {
                'distinguish': [edge.to_dict() for edge in self.distinguish_edges]
            },
            'labels': {
                'nodes': self.node_labels,
                'relations': self.relation_labels
            },
            'topological_triples': self.topological_triples
        }
    
    def generate_dot_format(self) -> str:
        """生成DOT格式的图表示"""
        dot_lines = []
        dot_lines.append("digraph ReasoningDAG {")
        dot_lines.append("  rankdir=TB;")
        dot_lines.append("  node [shape=box, style=filled];")
        dot_lines.append("")
        
        # 收集所有有识别集的节点
        nodes_with_distinguish_set = {node_id for node_id, node in self.nodes.items() 
                                    if node.distinguish_set}
        
        # 收集所有在识别集中出现的节点（叶子节点）
        leaf_nodes = set()
        for node in self.nodes.values():
            leaf_nodes.update(node.distinguish_set)
        
        # 生成节点定义
        for node_id, node in self.nodes.items():
            label = self.node_labels.get(node_id, node_id)
            # 转义标签中的特殊字符
            escaped_label = label.replace('"', '\\"').replace('\\', '\\\\')
            
            # 确定节点颜色
            if node_id == self.seed_entity:
                # 根节点（seed）- 淡绿色
                color = "lightgreen"
            elif node_id in nodes_with_distinguish_set:
                # 非叶子节点（有识别集的节点）- 白色
                color = "white"
            elif node_id in leaf_nodes:
                # 叶子节点（识别集元素节点）- 淡灰色
                color = "lightgray"
            else:
                # 其他节点 - 默认白色
                color = "white"
            
            dot_lines.append(f'  "{node_id}" [label="{escaped_label}", fillcolor={color}];')
        
        dot_lines.append("")
        
        # 生成边定义
        for edge in self.distinguish_edges:
            relation_label = self.relation_labels.get(edge.relation, edge.relation)
            # 转义关系标签中的特殊字符
            escaped_relation = relation_label.replace('"', '\\"').replace('\\', '\\\\')
            
            dot_lines.append(f'  "{edge.from_node}" -> "{edge.to_node}" [label="{escaped_relation}"];')
        
        dot_lines.append("}")
        
        return "\n".join(dot_lines)
    
    def save_to_file(self, filepath: str, include_build_info: bool = True):
        """保存到JSON文件，同时生成DOT格式"""
        dag_data = self.to_dict()
        
        # 生成DOT格式
        dot_content = self.generate_dot_format()
        
        if include_build_info:
            output_data = {
                "build_info": {
                    "seed_entity": self.seed_entity,
                    "success": True,
                    "timestamp": None  # 可以添加时间戳
                },
                "dag": dag_data,
                "dot_format": dot_content
            }
        else:
            output_data = dag_data
            output_data["dot_format"] = dot_content
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"💾 DAG数据已保存到: {filepath}")
        print(f"📊 DOT格式图表示已包含在JSON文件中")
    
    @classmethod
    def load_from_file(cls, filepath: str) -> 'ReasoningDAG':
        """从JSON文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 处理两种可能的格式
        if 'dag' in data:
            # 包含build_info的格式
            dag_data = data['dag']
            seed_entity = data.get('build_info', {}).get('seed_entity', '')
        else:
            # 直接的DAG数据格式
            dag_data = data
            seed_entity = data.get('seed_entity', '')
        
        return cls.from_dict(dag_data, seed_entity)
    
    @classmethod
    def from_dict(cls, data: Dict, seed_entity: str = "") -> 'ReasoningDAG':
        """从字典创建DAG"""
        dag = cls(seed_entity or data.get('seed_entity', ''))
        
        # 加载节点
        for node_id, node_data in data.get('nodes', {}).items():
            node = DAGNode.from_dict(node_data)
            dag.add_node(node)
        
        # 加载识别集边
        for edge_data in data.get('edges', {}).get('distinguish', []):
            edge = DAGEdge.from_dict(edge_data)
            dag.add_distinguish_edge(edge)
        
        # 加载标签
        dag.node_labels.update(data.get('labels', {}).get('nodes', {}))
        dag.relation_labels.update(data.get('labels', {}).get('relations', {}))
        
        return dag
    
    def __repr__(self):
        metadata = self.get_metadata()
        return f"ReasoningDAG(seed={self.seed_entity}, nodes={metadata['total_nodes']}, distinguish_edges={metadata['distinguish_edges_count']})" 