from typing import Set, Optional, Dict
import random
import json
from collections import deque
from graph import Graph
from utils.wikidata_utils import create_wikidata_interface
from dag import ReasoningDAG

# 常见的实体关系，这些关系通常不够独特，应该避免作为推理链的主要关系
# "P21": "sex or gender", "P91": "sexual orientation", "P103": "native language", "P1412": "languages spoken, written or signed",
# "P106": "occupation", "P101": "field of work", "P452": "industry", "P30": "continent",
NORMAL_ENTITY_RELATIONS = ["P21", "P91", "P103", "P1412", "P106", "P101", "P452", "P30"]
# less frequent relations, avoid using them as main relations
less_freq_relations_file = "./data/prop_freq_less_than_3M.json"

with open(less_freq_relations_file, encoding='utf-8') as f:
    LESS_FREQ_RELATIONS = json.load(f)


class GraphBuildResult:
    """图构建结果类"""
    
    def __init__(self, success: bool, graph: Optional[Graph] = None, 
                 max_chain_length: int = 0, error_msg: str = "", seed_entity: str = "",
                 quality_stats: Optional[Dict] = None):
        self.success = success
        self.graph = graph
        self.max_chain_length = max_chain_length  # 记录最长链的长度
        self.error_msg = error_msg
        self.seed_entity = seed_entity
        self.quality_stats = quality_stats or {}  # 图质量统计信息
        
        # 如果构建成功，创建ReasoningDAG对象
        self.reasoning_dag: Optional[ReasoningDAG] = None
        if self.success and self.graph:
            self.reasoning_dag = self.graph.to_reasoning_dag(self.seed_entity)
        
        # 保留dag_data属性以保持向后兼容
        self.dag_data = self.reasoning_dag.to_dict() if self.reasoning_dag else None
    
    def print_result_summary(self, include_labels: bool = True, detailed: bool = True):
        """打印构建结果总结"""
        print(f"\n📋 图构建结果总结 (种子实体: {self.seed_entity})")
        print("=" * 60)
        
        if not self.success:
            print(f"❌ 构建失败: {self.error_msg}")
            return
        
        print("✅ 构建成功!")
        
        if self.reasoning_dag:
            metadata = self.reasoning_dag.get_metadata()
            print(f"📊 统计信息:")
            print(f"   - 最长推理链长度: {self.max_chain_length}")
            print(f"   - DAG节点总数: {metadata['total_nodes']}")
            print(f"   - 识别集边数: {metadata['distinguish_edges_count']}")
            
            # 显示质量统计信息
            if self.quality_stats:
                print(f"   - 有识别集的节点数: {self.quality_stats.get('nodes_with_distinguish_set', 'N/A')}")
                print(f"   - 最大识别集大小: {self.quality_stats.get('max_distinguish_set_size', 'N/A')}")
            
            if detailed:
                print()
                self.reasoning_dag.print_summary(include_labels)
        
        print(f"\n{'='*60}")
    
    def save_dag_to_file(self, filepath: str):
        """将DAG数据保存到JSON文件"""
        if not self.success or not self.reasoning_dag:
            raise ValueError("无法保存失败的构建结果")
        
        self.reasoning_dag.save_to_file(filepath, include_build_info=True)
    
    def __repr__(self):
        if self.success:
            total_nodes = self.reasoning_dag.get_metadata()['total_nodes'] if self.reasoning_dag else 0
            return f"GraphBuildResult(success=True, seed={self.seed_entity}, max_chain_length={self.max_chain_length}, total_nodes={total_nodes})"
        else:
            return f"GraphBuildResult(success=False, seed={self.seed_entity}, error='{self.error_msg}')"


class DAGBuilder:
    """DAG构建器 - 从答案倒推的新算法"""
    
    def __init__(self, min_chain_length: int = 2, max_chain_length: int = 5, 
                 expand_prob_max: float = 0.7, expand_prob_min: float = 0.2, max_attempts_per_node: int = 3,
                 max_nodes_with_distinguish_set: int = 10, min_nodes_with_distinguish_set: int = 4, 
                 min_distinguish_set_size: int = 3, strict_mode: bool = True, search_strategy: str = "dfs",
                 hybrid_bfs_limit: int = 1):
        """
        初始化DAG构建器
        
        Args:
            min_chain_length: 最小链长度
            max_chain_length: 最大链长度
            expand_prob_max: 扩展概率上限（根部）
            expand_prob_min: 扩展概率下限（最大深度处）
            max_attempts_per_node: 每个节点获取识别集的最大尝试次数
            max_nodes_with_distinguish_set: 最大允许的有识别集节点数
            min_distinguish_set_size: 最小识别集大小阈值
            min_nodes_with_distinguish_set: 最少需要的有识别集节点数
            strict_mode: True使用严谨策略（验证识别集唯一性），False使用宽松策略（快速构建，成功率高）
            search_strategy: "dfs" 或 "bfs" 或 "hybrid"，指定图遍历策略
            hybrid_bfs_limit: 混合策略中 BFS 的最大深度，超过此深度的节点将使用 DFS 扩展
        """
        self.min_chain_length = min_chain_length
        self.max_chain_length = max_chain_length
        self.expand_prob_max = expand_prob_max
        self.expand_prob_min = expand_prob_min
        self.max_attempts_per_node = max_attempts_per_node
        self.search_strategy = search_strategy
        self.hybrid_bfs_limit = hybrid_bfs_limit
        
        # 初始化Wikidata接口，支持strict_mode参数
        self.wikidata_client, self.distinguishing_calculator = create_wikidata_interface(strict_mode=strict_mode)
        
        # 记录当前构建路径，避免环状依赖和重复处理
        self.current_path: Set[str] = set()
        self.failed_nodes: Set[str] = set()
        
        # 记录从每个节点开始的最长链长度
        self.max_depth_from_node: Dict[str, int] = {}
        
        # 用于最终DAG的节点集合（只包含在识别集中的节点）
        self.dag_nodes: Set[str] = set()
        
        # 新增约束参数
        self.max_nodes_with_distinguish_set = max_nodes_with_distinguish_set
        self.min_distinguish_set_size = min_distinguish_set_size
        self.min_nodes_with_distinguish_set = min_nodes_with_distinguish_set
        
        # 跟踪统计信息
        self.nodes_with_distinguish_set: Set[str] = set()
        self.max_distinguish_set_size = 0
        self.max_chain_length_achieved = 0
    
    def build(self, seed_entity: str, seed_label: str = "") -> GraphBuildResult:
        """
        构建推理DAG的主方法
        
        Args:
            seed_entity: 种子实体（答案）
            seed_label: 种子实体的标签
        
        Returns:
            GraphBuildResult: 构建结果
        """
        # 初始化图和状态
        self.graph = Graph(self.wikidata_client, self.distinguishing_calculator)
        self.current_path.clear()
        self.failed_nodes.clear()
        self.max_depth_from_node.clear()
        self.dag_nodes.clear()
        self.nodes_with_distinguish_set.clear()
        self.max_distinguish_set_size = 0
        self.max_chain_length_achieved = 0
        
        try:
            # 添加种子节点到DAG
            seed_node = self.graph.add_node(seed_entity)
            self.dag_nodes.add(seed_entity)
            
            # 如果提供了种子标签，添加到映射中
            if seed_label:
                self.graph.qid_label_map[seed_entity] = seed_label
            
            # 从种子节点开始构建
            if self.search_strategy == "bfs":
                self.max_chain_length_achieved = self._build_bfs(seed_entity)
            elif self.search_strategy == "hybrid":
                self.max_chain_length_achieved = self._build_hybrid(seed_entity)
            else:
                self.max_chain_length_achieved = self._build_recursive(seed_entity, current_depth=0)
            
            # 清理图中不在DAG中的节点
            self._cleanup_graph()
            
            # 验证图的质量（包括推理链长度检查）
            quality_check_result = self._validate_graph_quality()
            if not quality_check_result['valid']:
                return GraphBuildResult(
                    False,
                    error_msg=quality_check_result['reason'],
                    seed_entity=seed_entity
                )
            
            return GraphBuildResult(
                True,
                graph=self.graph,
                max_chain_length=self.max_chain_length_achieved,
                seed_entity=seed_entity,
                quality_stats=quality_check_result.get('stats', {})
            )
            
        except Exception as e:
            return GraphBuildResult(
                False,
                error_msg=f"构建过程中发生错误: {str(e)}",
                seed_entity=seed_entity
            )
    
    def _build_recursive(self, current_entity: str, current_depth: int, parent_entity: str = None) -> int:
        """
        递归构建DAG
        
        Args:
            current_entity: 当前实体
            current_depth: 当前深度
            parent_entity: 父实体（从哪个节点扩展而来），用于排除父子关系三元组
        
        Returns:
            int: 从当前节点开始的最长链长度
        """
        # 如果是失败节点，返回0
        if current_entity in self.failed_nodes:
            return 0
        
        # 检查是否在当前路径中（避免环状依赖和重复处理）
        if current_entity in self.current_path:
            return self.max_depth_from_node.get(current_entity, 1)
        
        # 添加到当前路径
        self.current_path.add(current_entity)
        
        # 如果达到最大深度，停止扩展
        if current_depth >= self.max_chain_length:
            self.max_depth_from_node[current_entity] = 1
            self.current_path.discard(current_entity)
            return 1
        
        # 约束1: 如果已有识别集的节点数超过阈值，停止扩展
        if len(self.nodes_with_distinguish_set) >= self.max_nodes_with_distinguish_set:
            self.max_depth_from_node[current_entity] = 1
            self.current_path.discard(current_entity)
            return 1
        
        # 获取当前节点的识别集（排除与父节点的关系）
        distinguish_set = self._get_distinguish_set_for_node(current_entity, parent_entity)
        
        if not distinguish_set:
            self.failed_nodes.add(current_entity)
            self.max_depth_from_node[current_entity] = 1
            self.current_path.discard(current_entity)
            return 1
        
        # 记录统计信息
        self.nodes_with_distinguish_set.add(current_entity)
        current_distinguish_size = len(distinguish_set)
        self.max_distinguish_set_size = max(self.max_distinguish_set_size, current_distinguish_size)
        
        # 手动添加识别集边到图中（使用已计算的识别集，避免重新计算）
        for distinguish_node in distinguish_set:
            self.graph.add_distinguish_edge(distinguish_node, current_entity)
        
        # 更新节点的识别集属性
        node = self.graph.get_node(current_entity)
        if node:
            node.distinguish_set = distinguish_set
        
        # 递归处理识别集中的节点
        max_child_depth = 0
        valid_children = 0
        
        for distinguish_node in distinguish_set:
            # 跳过字面值节点
            if self.graph.get_node(distinguish_node) and self.graph.get_node(distinguish_node).is_literal():
                continue
            
            # 所有识别集节点都应该加入DAG（无论是否扩展）
            self.dag_nodes.add(distinguish_node)
            
            # 根据概率和深度决定是否扩展（线性衰减）
            depth_ratio = min(max((current_depth) / max(self.max_chain_length, 1), 0.0), 1.0)
            expand_probability = self.expand_prob_max - (self.expand_prob_max - self.expand_prob_min) * depth_ratio
            if random.random() > expand_probability:
                continue
            
            # 递归构建（传入当前节点作为父节点）
            child_depth = self._build_recursive(distinguish_node, current_depth + 1, current_entity)
            
            if child_depth > 0:
                valid_children += 1
                max_child_depth = max(max_child_depth, child_depth)
        
        # 记录从当前节点开始的最长链长度
        current_max_depth = 1 + max_child_depth
        self.max_depth_from_node[current_entity] = current_max_depth
        
        # 从当前路径中移除该节点
        self.current_path.discard(current_entity)
        
        return current_max_depth
    
    def _build_bfs(self, seed_entity: str) -> int:
        """
        使用 BFS 构建 DAG
        
        Args:
            seed_entity: 种子实体ID
            
        Returns:
            int: 达到的最大深度
        """
        # 队列元素: (entity_id, current_depth, parent_id)
        queue = deque([(seed_entity, 0, None)])
        
        # 记录已入队的节点，避免重复扩展
        visited_for_expansion = {seed_entity}
        
        max_depth_reached = 0
        
        while queue:
            current_entity, current_depth, parent_entity = queue.popleft()
            
            # 更新最大深度记录 (depth=0 时链长为 1)
            max_depth_reached = max(max_depth_reached, current_depth + 1)
            
            # 1. 终止条件检查
            # 1.1 失败节点
            if current_entity in self.failed_nodes:
                continue
                
            # 1.2 深度限制 (停止扩展)
            if current_depth >= self.max_chain_length:
                continue
                
            # 1.3 节点数量限制 (仅对深度>1的节点生效，确保根节点和第一层邻居都被拓展)
            if current_depth > 1 and len(self.nodes_with_distinguish_set) >= self.max_nodes_with_distinguish_set:
                continue

            # 2. 获取识别集
            distinguish_set = self._get_distinguish_set_for_node(current_entity, parent_entity)
            
            if not distinguish_set:
                self.failed_nodes.add(current_entity)
                continue
                
            # 3. 更新图和统计
            self.nodes_with_distinguish_set.add(current_entity)
            self.max_distinguish_set_size = max(self.max_distinguish_set_size, len(distinguish_set))
            
            # 手动添加识别集边到图中
            for distinguish_node in distinguish_set:
                self.graph.add_distinguish_edge(distinguish_node, current_entity)
            
            node = self.graph.get_node(current_entity)
            if node:
                node.distinguish_set = distinguish_set
                
            # 4. 处理邻居入队
            for distinguish_node in distinguish_set:
                # 字面值跳过
                if self.graph.get_node(distinguish_node) and self.graph.get_node(distinguish_node).is_literal():
                    continue
                
                # 所有识别集节点都应该加入DAG
                self.dag_nodes.add(distinguish_node)
                
                # 概率剪枝 (仅对深度>1的节点生效，第一层不剪枝)
                depth_ratio = min(max((current_depth) / max(self.max_chain_length, 1), 0.0), 1.0)
                expand_probability = self.expand_prob_max - (self.expand_prob_max - self.expand_prob_min) * depth_ratio
                if current_depth > 1 and random.random() > expand_probability:
                    continue
                
                # 关键：检查是否已经入队过
                if distinguish_node not in visited_for_expansion:
                    visited_for_expansion.add(distinguish_node)
                    queue.append((distinguish_node, current_depth + 1, current_entity))
        
        return max_depth_reached

    def _build_hybrid(self, seed_entity: str) -> int:
        """
        混合搜索策略：前几层使用 BFS，之后使用 DFS
        
        Args:
            seed_entity: 种子实体ID
            
        Returns:
            int: 达到的最大深度
        """
        # BFS 队列: (entity_id, current_depth, parent_id)
        queue = deque([(seed_entity, 0, None)])
        
        # 记录已入队的节点，避免重复扩展
        visited_for_expansion = {seed_entity}
        
        max_depth_reached = 0
        
        while queue:
            current_entity, current_depth, parent_entity = queue.popleft()
            
            # 更新最大深度记录
            max_depth_reached = max(max_depth_reached, current_depth + 1)
            
            # 1. 终止条件检查
            if current_entity in self.failed_nodes:
                continue
            
            if current_depth >= self.max_chain_length:
                continue
                
            # 混合策略中，BFS阶段不检查总节点数限制，确保根部丰满
            # 只有当转为 DFS 后，DFS 内部会检查限制
            
            # 2. 获取识别集
            distinguish_set = self._get_distinguish_set_for_node(current_entity, parent_entity)
            
            if not distinguish_set:
                self.failed_nodes.add(current_entity)
                continue
                
            # 3. 更新图和统计
            self.nodes_with_distinguish_set.add(current_entity)
            self.max_distinguish_set_size = max(self.max_distinguish_set_size, len(distinguish_set))
            
            for distinguish_node in distinguish_set:
                self.graph.add_distinguish_edge(distinguish_node, current_entity)
            
            node = self.graph.get_node(current_entity)
            if node:
                node.distinguish_set = distinguish_set
                
            # 4. 处理邻居：分发给 BFS 队列 或 DFS 递归
            for distinguish_node in distinguish_set:
                # 字面值跳过
                if self.graph.get_node(distinguish_node) and self.graph.get_node(distinguish_node).is_literal():
                    continue
                
                self.dag_nodes.add(distinguish_node)
                
                next_depth = current_depth + 1
                
                # 概率剪枝：BFS阶段(前几层)不剪枝，DFS阶段由_build_recursive内部处理剪枝
                # 但这里如果转入DFS前不剪枝，可能会导致DFS调用过多
                # 我们保持一致性：BFS阶段不剪枝
                
                if next_depth > self.hybrid_bfs_limit:
                    # 超过 BFS 限制，转为 DFS
                    # 注意：_build_recursive 内部会进行剪枝和限制检查
                    child_depth = self._build_recursive(distinguish_node, next_depth, current_entity)
                    if child_depth > 0:
                        max_depth_reached = max(max_depth_reached, child_depth)
                else:
                    # 未超过限制，继续 BFS 入队
                    if distinguish_node not in visited_for_expansion:
                        visited_for_expansion.add(distinguish_node)
                        queue.append((distinguish_node, next_depth, current_entity))
        
        return max_depth_reached

    def _get_distinguish_set_for_node(self, entity_id: str, parent_entity: str = None) -> Set[str]:
        """
        获取节点的识别集
        
        Args:
            entity_id: 实体ID
            parent_entity: 父实体ID，如果提供则会构建parent->entity的三元组并排除该关系
        
        Returns:
            Set[str]: 识别集
        """
        try:
            # 获取邻居信息 (返回三元组)
            neighbors_3tuple = self.graph.get_neighbors_cached(entity_id)
            
            if not neighbors_3tuple:
                return set()
            
            # 转换为四元组格式，添加is_entity信息
            neighbors = []
            for neighbor_id, relation_id, direction in neighbors_3tuple:
                # 检查邻居节点是否为实体类型
                neighbor_node = self.graph.get_node(neighbor_id)
                is_entity = "is_entity" if neighbor_node and neighbor_node.is_entity() else "is_literal"
                neighbors.append((neighbor_id, relation_id, direction, is_entity))
            
            # 过滤邻居：去除常见关系、当前路径中的节点（避免环状依赖）和失败节点
            filtered_neighbors = []
            for neighbor_id, relation_id, direction, is_entity in neighbors:
                if (relation_id not in NORMAL_ENTITY_RELATIONS and 
                    relation_id not in LESS_FREQ_RELATIONS and
                    neighbor_id not in self.current_path and  # 避免环状依赖
                    neighbor_id not in self.failed_nodes):
                    filtered_neighbors.append((neighbor_id, relation_id, direction, is_entity))
            
            if not filtered_neighbors:
                return set()
            
            # 使用识别集计算器获取识别集（所有过滤已在DAGBuilder中完成）
            distinguish_set = self.distinguishing_calculator.get_minimal_distinguishing_set(
                entity_id, filtered_neighbors
            )
            
            return distinguish_set
            
        except Exception as e:
            print(f"获取实体 {entity_id} 的识别集时出错: {e}")
            return set()
    
    def _cleanup_graph(self):
        """清理图中不在DAG中的节点"""
        # 获取所有节点ID
        all_node_ids = set(self.graph.nodes.keys())
        
        # 找到需要删除的节点
        nodes_to_remove = all_node_ids - self.dag_nodes
        
        # 删除不在DAG中的节点
        for node_id in nodes_to_remove:
            if node_id in self.graph.nodes:
                del self.graph.nodes[node_id]
        
        # 清理缓存中的相关数据
        for node_id in nodes_to_remove:
            self.graph.neighbor_cache.pop(node_id, None)
            self.graph.distinguish_cache.pop(node_id, None)
    
    def _validate_graph_quality(self) -> Dict[str, any]:
        """
        验证构建的图是否满足质量要求
        
        Returns:
            dict: 包含验证结果和原因的字典
        """
        try:
            # 约束1: 检查推理链长度
            if self.max_chain_length_achieved < self.min_chain_length:
                return {
                    'valid': False,
                    'reason': f"无法构建足够长的推理链（最长链长度: {self.max_chain_length_achieved}, 要求最小: {self.min_chain_length}）"
                }
            
            # 约束2: 检查最大识别集大小
            if self.max_distinguish_set_size < self.min_distinguish_set_size:
                return {
                    'valid': False,
                    'reason': f"图太简单：最大识别集大小为 {self.max_distinguish_set_size}，小于阈值 {self.min_distinguish_set_size}"
                }
            
            # 约束3: 检查有识别集的节点数量
            nodes_with_distinguish_count = len(self.nodes_with_distinguish_set)
            if nodes_with_distinguish_count < self.min_nodes_with_distinguish_set:
                return {
                    'valid': False,
                    'reason': f"图太小：只有 {nodes_with_distinguish_count} 个有识别集的节点，少于最小要求 {self.min_nodes_with_distinguish_set}"
                }
            
            # 所有检查都通过
            return {
                'valid': True,
                'reason': 'Graph quality validation passed',
                'stats': {
                    'nodes_with_distinguish_set': nodes_with_distinguish_count,
                    'max_distinguish_set_size': self.max_distinguish_set_size,
                    'max_chain_length_achieved': self.max_chain_length_achieved,
                    'total_dag_nodes': len(self.dag_nodes)
                }
            }
            
        except Exception as e:
            return {
                'valid': False,
                'reason': f"验证过程中发生错误: {str(e)}"
            }


def build_reasoning_dag_with_retries(seed_entity: str, seed_label: str = "", min_chain_length: int = 2,
                                   max_chain_length: int = 5, expand_prob_max: float = 0.7, expand_prob_min: float = 0.2,
                                   max_nodes_with_distinguish_set: int = 10, min_nodes_with_distinguish_set: int = 4,
                                   min_distinguish_set_size: int = 3, max_attempts_per_node: int = 5,
                                   max_attempts_dag_retries: int = 5, strict_mode: bool = True,
                                   search_strategy: str = "dfs", hybrid_bfs_limit: int = 1) -> GraphBuildResult:
    """
    带重试机制的DAG构建主函数
    
    Args:
        seed_entity: 种子实体ID（答案）
        seed_label: 种子实体的标签
        min_chain_length: 最小链长度
        max_chain_length: 最大链长度
        expand_prob_max: 扩展概率上限
        expand_prob_min: 扩展概率下限
        max_nodes_with_distinguish_set: 最大允许的有识别集节点数
        min_nodes_with_distinguish_set: 最少需要的有识别集节点数
        min_distinguish_set_size: 最小识别集大小阈值
        max_attempts_per_node: 每个节点获取识别集的最大尝试次数
        max_attempts_dag_retries: 最大重试次数
        strict_mode: True使用严谨策略（验证识别集唯一性），False使用宽松策略（快速构建）
        search_strategy: "dfs" 或 "bfs"，指定图遍历策略
    
    Returns:
        GraphBuildResult: 构建结果
    """
    
    for attempt in range(max_attempts_dag_retries):
        # 直接创建DAGBuilder并构建
        builder = DAGBuilder(min_chain_length, max_chain_length, expand_prob_max, expand_prob_min, max_attempts_per_node,
                             max_nodes_with_distinguish_set, min_nodes_with_distinguish_set, min_distinguish_set_size,
                             strict_mode=strict_mode, search_strategy=search_strategy, hybrid_bfs_limit=hybrid_bfs_limit)
        result = builder.build(seed_entity, seed_label)
        
        if result.success:
            return result
        
        print(f"尝试 {attempt + 1}/{max_attempts_dag_retries} 失败: {result.error_msg}")
        
        # 在重试之间添加一些随机性
        random.seed(random.randint(0, 10000))
    
    try:
        if not result.success:
            return GraphBuildResult(False, error_msg=f"经过{max_attempts_dag_retries}次尝试后仍然失败: {result.error_msg}", seed_entity=seed_entity)
    except Exception as e:
        return GraphBuildResult(False, error_msg=f"经过{max_attempts_dag_retries}次尝试后仍然失败: {str(e)}", seed_entity=seed_entity)
