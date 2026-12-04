from typing import Dict, List, Tuple, Set, Optional
import json
import re
from utils.wikidata_utils import WikidataClient, DistinguishingSetCalculator
from dag import ReasoningDAG, DAGNode, DAGEdge
import Levenshtein



pid2label = json.load(open('./data/pid2label.json', 'r'))
pid2label_filtered = json.load(open('./data/pid2label_filtered.json', 'r'))
# "P31": "instance of", "P279": "subclass of", "family name": "P734", "given name": "P735", 
# "P1889": "different from", "P180": "depicts", "P138": "named after", "P12800": "Vikidia article ID",
# "P407": "language of work or name",
useless_relations = ["P31", "P279", "P734", "P735", "P1889", "P180", "P138", "P12800", "P407"]

# load concepts, and skip those concepts
concepts = json.load(open('./data/concept.json', 'r'))

useless_label_patterns = [
        r'List of .*',
        r'Index of .*',
        r'\(disambiguation\)',
        r'^Wikipedia:.*',
        r'^Help:.*',
        r'^Template:.*',
        r'^Category:.*',
        r'^Talk:.*',
        r'^File:.*'
    ]

class Node:
    """图中的节点类"""
    
    def __init__(self, entity_id: str, node_type: str = "entity"):
        self.entity_id = entity_id
        self.node_type = node_type  # "entity" 或 "literal"
        self.distinguish_set: Set[str] = set()  # 最小识别邻居集合
    
    def is_entity(self) -> bool:
        """判断是否为实体节点"""
        return self.node_type == "entity"
    
    def is_literal(self) -> bool:
        """判断是否为字面值节点"""
        return self.node_type == "literal"
    
    def __repr__(self):
        return f"Node(entity_id={self.entity_id}, type={self.node_type})"


class Graph:
    """
    知识图谱类，包含缓存机制
    
    注意事项：
    - 支持两种节点类型：entity（实体）和 literal（字面值）
    - literal 类型节点（如日期、数字等）暂时不支持进一步扩展
    """
    
    def __init__(self, wikidata_client: Optional[WikidataClient] = None, 
                 distinguishing_calculator: Optional[DistinguishingSetCalculator] = None):
        # 存储不同类型的边
        self.wikidata_edges: List[Tuple[str, str, str]] = []  # (from, to, relation)
        self.distinguish_edges: List[Tuple[str, str]] = []  # 识别集到节点的边
        
        # 缓存数据
        self.neighbor_cache: Dict[str, List[Tuple[str, str, str]]] = {}  # {node_id: [(neighbor_id, relation_type, direction), ...]}
        self.distinguish_cache: Dict[str, Set[str]] = {}
        self.failed_distinguish_cache: Set[str] = set()  # 记录无法获取识别集的节点
        self.failed_expand_cache: Set[str] = set()      # 记录无法扩展的节点
        
        # 添加qid映射字典
        self.qid_label_map: Dict[str, str] = {}  # {entity_id: label}
        self.pid_label_map: Dict[str, str] = pid2label   # {property_id: label}
        
        # 节点集合
        self.nodes: Dict[str, Node] = {}
        
        # Wikidata接口
        self.wikidata_client = wikidata_client
        self.distinguishing_calculator = distinguishing_calculator


    
    def add_node(self, entity_id: str, node_type: str = "entity") -> Node:
        """添加节点到图中"""
        if entity_id not in self.nodes:
            self.nodes[entity_id] = Node(entity_id, node_type)
        return self.nodes[entity_id]
    
    def get_node(self, entity_id: str) -> Optional[Node]:
        """获取节点"""
        return self.nodes.get(entity_id)
    
    def add_wikidata_edge(self, from_node: str, to_node: str, relation_type: str):
        """添加Wikidata边"""
        edge = (from_node, to_node, relation_type)
        if edge not in self.wikidata_edges:
            self.wikidata_edges.append(edge)
            # 确保节点存在
            self.add_node(from_node)
            self.add_node(to_node)
    
    def add_distinguish_edge(self, distinguish_node: str, target_node: str):
        """添加识别集边"""
        edge = (distinguish_node, target_node)
        if edge not in self.distinguish_edges:
            self.distinguish_edges.append(edge)
            # 确保节点存在
            self.add_node(distinguish_node)
            self.add_node(target_node)
    
    def skip_relation(self, relation_id: str) -> bool:
        """
        判断是否跳过该关系
        """
        if relation_id not in pid2label_filtered or relation_id in useless_relations:
            return True
        return False

    def skip_label(self, label: str, seed_entity_label: str, edit_distance: int = 3) -> bool:
        """
        判断是否跳过该标签:
         1. 如果在 useless_label_patterns 中，则跳过
         2. 如果 seed_entity label 和 当前 label 编辑距离小于 3，则跳过
         3. 如果一个label是另一个label的子串，则跳过
        """
        if label in self.qid_label_map:
            label = self.qid_label_map[label]
        regex = re.compile('|'.join(useless_label_patterns), re.IGNORECASE)
        if regex.search(label):
            return True
        if seed_entity_label and label and Levenshtein.distance(seed_entity_label.lower(), label.lower()) <= 3:
            return True
        if seed_entity_label and label and seed_entity_label.lower() in label.lower():
            return True
        if seed_entity_label and label and label.lower() in seed_entity_label.lower():
            return True
        return False
    
    def get_neighbors_cached(self, node_id: str) -> List[Tuple[str, str, str]]:
        """获取节点邻居（带缓存），包括正向和反向邻居"""
        if node_id not in self.neighbor_cache:
            self.neighbor_cache[node_id] = []  # 初始化缓存
            
            # 调用_get_wikidata_neighbors_with_relations返回的是四元组列表和映射字典
            # neighbors: [(neighbor_id, relation_id, direction, is_entity_or_literal)]
            neighbors, qid_label_map = self._get_wikidata_neighbors_with_relations(node_id)
            
            # 更新全局qid_label_map
            self.qid_label_map.update(qid_label_map)
            
            # 获取当前节点的标签，用于过滤同名实体
            current_node_label = self.get_entity_label(node_id)
            
            # 缓存 neighbors cache, 更新 wikidata_edges
            for neighbor_id, relation_id, direction, is_entity in neighbors:
                if self.skip_relation(relation_id):
                    continue
                
                if is_entity == "is_entity":
                    neighbor_label = self.get_entity_label(neighbor_id)
                    if self.skip_label(neighbor_label, current_node_label):
                        continue
                    if neighbor_id in concepts:
                        continue
                else:
                    if self.skip_label(neighbor_id, current_node_label):
                        continue

                # 根据是否为实体确定节点类型
                neighbor_type = "entity" if is_entity == "is_entity" else "literal"
                
                # 确保邻居节点存在并设置正确类型
                self.add_node(neighbor_id, neighbor_type)
                
                self.neighbor_cache[node_id].append((neighbor_id, relation_id, direction))

                if direction == 'forward':
                    self.add_wikidata_edge(node_id, neighbor_id, relation_id)
                else:
                    self.add_wikidata_edge(neighbor_id, node_id, relation_id)
        
        return self.neighbor_cache[node_id]

    def _validate_entity_node(self, node_id: str, operation_name: str) -> bool:
        """统一的节点类型验证"""
        if self.is_node_failed(node_id, "distinguish") or self.is_node_failed(node_id, "expand"):
            return False
        
        node = self.get_node(node_id)
        if node and not node.is_entity():
            print(f"跳过 {operation_name}: {node_id} 是 literal 节点")
            return False
        
        return True
    
    def get_distinguish_set_cached(self, node_id: str, required_triple: Optional[Tuple[str, str, str]] = None) -> Set[str]:
        """纯粹的获取函数，不修改图结构"""
        if not self._validate_entity_node(node_id, "识别集计算"):
            return set()
        
        # 检查缓存
        if node_id in self.distinguish_cache:
            return self.distinguish_cache[node_id]
        
        # 计算新的识别集
        try:
            distinguish_set = self._get_minimal_distinguishing_set(node_id, required_triple)
            if distinguish_set:
                self.distinguish_cache[node_id] = distinguish_set
            else:
                self.mark_node_failed(node_id, "distinguish")
            return distinguish_set
        except Exception as e:
            self.mark_node_failed(node_id, "distinguish")
            return set()

    def add_distinguish_edges_for_node(self, node_id: str) -> bool:
        """独立的添加边函数"""
        distinguish_set = self.get_distinguish_set_cached(node_id)
        if not distinguish_set:
            return False
        
        # 添加识别集边
        for distinguish_node in distinguish_set:
            self.add_distinguish_edge(distinguish_node, node_id)
        
        # 更新节点的识别集属性
        node = self.get_node(node_id)
        if node:
            node.distinguish_set = distinguish_set
        
        return True
    
    def _get_wikidata_neighbors_with_relations(self, node_id: str) -> Tuple[List[Tuple[str, str, str, str]], Dict[str, str]]:
        """
        从Wikidata查询节点的邻居和关系
        这是一个高成本的外部API调用，需要具体实现
        Returns:
            Tuple[List[Tuple[str, str, str, str]], Dict[str, str]]: 
            ([(neighbor_id, relation_id, direction, is_entity_or_literal), ...], {entity_id: label, ...})
        """
        if self.wikidata_client is None:
            raise NotImplementedError("需要提供Wikidata客户端")
        
        return self.wikidata_client.get_neighbors_with_relations(node_id)
    
    def _get_minimal_distinguishing_set(self, node_id: str, required_triple: Optional[Tuple[str, str, str]] = None) -> Set[str]:
        """
        计算节点的最小识别集
        如果有required_triple约束，需要确保识别集能够区分该三元组
        
        TODO: 当前只支持 entity 类型节点的识别集计算，literal 类型节点暂不支持扩展
        """
        node = self.get_node(node_id)
        if node and not node.is_entity():
            # 对于 literal 节点，返回空识别集
            return set()
        
        if self.distinguishing_calculator is None:
            raise NotImplementedError("需要提供识别集计算器")
        
        # 获取已缓存的邻居信息，避免重复查询
        try:
            # 首先尝试从缓存获取邻居信息
            cached_neighbors = self.get_neighbors_cached(node_id)
            
            # 将缓存格式转换为识别集计算器需要的格式
            # cached_neighbors: [(neighbor_id, relation_id, direction)]
            # 需要转换为: [(neighbor_id, relation_id, direction, is_entity_or_literal)]
            neighbors_with_type = []
            for neighbor_id, relation_id, direction in cached_neighbors:
                    
                neighbor_node = self.get_node(neighbor_id)
                is_entity = 'is_entity' if neighbor_node and neighbor_node.is_entity() else 'is_literal'
                neighbors_with_type.append((neighbor_id, relation_id, direction, is_entity))
            
            # 调用识别集计算器（现在传入的neighbors已经不包含主链节点）
            distinguish_set = self.distinguishing_calculator.get_minimal_distinguishing_set(
                node_id, neighbors_with_type, required_triple)
            
            # 移除之前在最后过滤的逻辑，因为现在在源头就过滤了
            return distinguish_set
            
        except Exception as e:
            print(f"计算实体 {node_id} 的识别集时出错: {e}")
            return set()

    def get_entity_label(self, entity_id: str) -> Optional[str]:
        """获取实体或属性的标签"""
        return self.qid_label_map.get(entity_id)

    def is_node_failed(self, node_id: str, failure_type: str) -> bool:
        """检查节点是否已知失败"""
        if failure_type == "distinguish":
            return node_id in self.failed_distinguish_cache
        elif failure_type == "expand":
            return node_id in self.failed_expand_cache
        return False
    
    def mark_node_failed(self, node_id: str, failure_type: str):
        """标记节点失败"""
        if failure_type == "distinguish":
            self.failed_distinguish_cache.add(node_id)
        elif failure_type == "expand":
            self.failed_expand_cache.add(node_id)
    
    def _get_wikidata_edge_description(self, from_node: str, to_node: str, relation: str, direction: str) -> str:
        """
        生成Wikidata边的描述
        
        Args:
            from_node: 边的起始节点（在推理依赖关系中）
            to_node: 边的目标节点（在推理依赖关系中）
            relation: 关系ID
            direction: Wikidata中的实际方向
        
        Returns:
            str: Wikidata边的描述
        """
        # 🔑 确保所有参数都不为None
        from_node = from_node or 'unknown'
        to_node = to_node or 'unknown'
        relation = relation or 'unknown'
        direction = direction or 'unknown'
        
        if not relation or relation == 'unknown' or not direction or direction == 'unknown':
            return f"{from_node} --[unknown]--> {to_node}"
        
        relation_label = self.pid_label_map.get(relation, relation)
        
        if direction == 'forward':
            # Wikidata中的方向与推理依赖方向一致
            return f"{from_node} --[{relation_label}]--> {to_node}"
        else:
            # Wikidata中的方向与推理依赖方向相反
            return f"{to_node} --[{relation_label}]--> {from_node}"
    
    def to_reasoning_dag(self, seed_entity: str = "") -> ReasoningDAG:
        """
        将Graph转换为ReasoningDAG对象
        这个方法是Graph和ReasoningDAG之间的桥梁
        """
        dag = ReasoningDAG(seed_entity)
        
        # 1. 收集所有相关节点ID（所有存在的节点）
        dag_node_ids = set()
        
        # 1.1 添加所有图中的节点
        for node_id, node in self.nodes.items():
            dag_node_ids.add(node_id)
        
        # 1.2 添加所有识别集边涉及的节点
        for distinguish_node, target_node in self.distinguish_edges:
            dag_node_ids.add(distinguish_node)
            dag_node_ids.add(target_node)
        
        # 1.3 添加所有节点的识别集中提到的节点
        for node_id, node in self.nodes.items():
            if node.distinguish_set:
                dag_node_ids.update(node.distinguish_set)
                dag_node_ids.add(node_id)
        
        # 2. 创建DAG节点
        for node_id in dag_node_ids:
            node = self.get_node(node_id)
            if node:
                dag_node = DAGNode(
                    node_id=node_id,
                    label=self.get_entity_label(node_id) or node_id,
                    node_type=node.node_type,
                    distinguish_set=node.distinguish_set.copy()
                )
            else:
                # 对于不在节点列表中但在识别集中提到的节点
                dag_node = DAGNode(
                    node_id=node_id,
                    label=self.get_entity_label(node_id) or node_id,
                    node_type='entity',
                    distinguish_set=set()
                )
            dag.add_node(dag_node)
        
        # 确保种子实体的标签被正确传递
        if seed_entity and seed_entity in self.qid_label_map:
            dag.node_labels[seed_entity] = self.qid_label_map[seed_entity]
        
        # 3. 创建识别集边
        for distinguish_node, target_node in self.distinguish_edges:
            # 查找关系和方向
            relation = None
            direction = None
            
            # 推理方向：distinguish_node -> target_node
            # 需要查找 Wikidata 中的实际三元组方向
            
            if target_node in self.neighbor_cache:
                # 在 target_node 的邻居中查找 distinguish_node
                # neighbor_cache[target_node] 中的 direction 是从 target_node 出发的
                # 如果 direction='forward'，表示 Wikidata 三元组是 target_node -> distinguish_node
                # 而推理方向是 distinguish_node -> target_node，所以是相反的
                for neighbor_id, rel_id, dir_from_target in self.neighbor_cache[target_node]:
                    if neighbor_id == distinguish_node:
                        relation = rel_id
                        # 反转方向，因为推理方向和 Wikidata 方向相反
                        direction = 'reverse' if dir_from_target == 'forward' else 'forward'
                        break
            
            if not relation and distinguish_node in self.neighbor_cache:
                # 在 distinguish_node 的邻居中查找 target_node
                # neighbor_cache[distinguish_node] 中的 direction 是从 distinguish_node 出发的
                # 如果 direction='forward'，表示 Wikidata 三元组是 distinguish_node -> target_node
                # 推理方向也是 distinguish_node -> target_node，所以是相同的
                for neighbor_id, rel_id, dir_from_distinguish in self.neighbor_cache[distinguish_node]:
                    if neighbor_id == target_node:
                        relation = rel_id
                        # 不反转，因为推理方向和 Wikidata 方向相同
                        direction = dir_from_distinguish
                        break
            
            dag_edge = DAGEdge(
                from_node=distinguish_node,
                to_node=target_node,
                relation=relation or 'unknown',
                relation_label=self.pid_label_map.get(relation, relation) if relation else 'unknown',
                edge_type='distinguish',
                reasoning_direction='forward',
                wikidata_direction=direction or 'unknown',
                wikidata_edge_description=self._get_wikidata_edge_description(distinguish_node, target_node, relation, direction)
            )
            dag.add_distinguish_edge(dag_edge)
        
        return dag
    
    def __repr__(self):
        return f"Graph(nodes={len(self.nodes)}, wikidata_edges={len(self.wikidata_edges)}, distinguish_edges={len(self.distinguish_edges)})" 