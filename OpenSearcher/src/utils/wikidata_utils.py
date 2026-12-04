from typing import List, Tuple, Set, Optional
import requests
from typing import Dict
import random
import sys
import os
import time

# 添加父目录到路径以导入config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_proxy_config

# public endpoint
# "https://query.wikidata.org/sparql"
# local endpoint
# "http://localhost:8066/api/wikidata"
SPARQL_ENDPOINT = os.getenv("SPARQL_ENDPOINT")
if not SPARQL_ENDPOINT:
    from config import WIKIDATA_CONFIG
    SPARQL_ENDPOINT = WIKIDATA_CONFIG["endpoint_url"]


class WikidataClient:
    """Wikidata SPARQL客户端"""
    
    def __init__(self, endpoint_url: str = SPARQL_ENDPOINT):
        self.endpoint_url = endpoint_url
        self.session = requests.Session()

    
    def execute_sparql(self, query: str, timeout: int = 30) -> dict:
        """执行SPARQL查询"""
        if self.endpoint_url == "https://query.wikidata.org/sparql":
            return self.execute_sparql_API(query, timeout)
        else:
            return self.excute_sparql_local(query, timeout)
    
    def execute_sparql_API(self, query: str, timeout: int = 30) -> dict:
        """执行SPARQL查询"""
        params = {
            'query': query,
            'format': 'json'
        }
        headers = {
            'User-Agent': 'KG-Builder/1.0 (mailto:your-email@example.com)',
            'Accept': 'application/sparql-results+json'
        }
        
        try:
            response = self.session.get(self.endpoint_url, params=params, headers=headers, proxies=get_proxy_config(), timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            raise Exception(f"SPARQL查询失败: {e}")
    
    def excute_sparql_local(self, query: str, timeout: int = 30) -> dict:
        """执行SPARQL查询"""
        headers = {
            "Content-Type": "application/sparql-query; charset=UTF-8",
            "Accept": "application/sparql-results+json",
            "User-Agent": "KG-Builder/1.0 (mailto:your-email@example.com)"
        }
        response = self.session.post(self.endpoint_url, data=query, headers=headers, timeout=timeout)
        response.raise_for_status()
        return response.json()
    
    def extract_id(self, uri: str) -> Optional[str]:
        """从URI中提取ID"""
        if '/entity/Q' in uri:
            return uri.split('/')[-1]
        elif '/prop/direct/P' in uri:
            return uri.split('/')[-1]
        return None

    def _build_label_filter(self) -> str:
        """构建标签过滤条件"""
        # TODO: just support en, other languages are not supported
        return """
        FILTER(
            LANG(?label) = "en" ||
            REGEX(STR(?label), "^[0-9\\\\-:/TZ\\\\s]+$") ||
            REGEX(STR(?label), "^https?://")
        )
        """
    
    def _get_sparql_prefixes(self) -> str:
        """获取SPARQL查询所需的PREFIX声明"""
        return """
        PREFIX wd: <http://www.wikidata.org/entity/>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        """
    
    def _query_literals(self, entity_id: str, direction: str = 'forward') -> List[Tuple[str, str, str, str]]:
        """查询字面值邻居"""
        if direction == 'forward':
            pattern = f"wd:{entity_id} ?property ?object"
            target_var = "?object"
        else:
            pattern = f"?subject ?property wd:{entity_id}"
            target_var = "?subject"
        
        query = f"""
        {self._get_sparql_prefixes()}
        SELECT ?property {target_var} WHERE {{
            {pattern} .
            FILTER(STRSTARTS(STR(?property), "http://www.wikidata.org/prop/direct/"))
            FILTER(isLiteral({target_var}))
        }}
        LIMIT 1000
        """
        
        neighbors = []
        result = self.execute_sparql(query)
        if result and 'results' in result:
            for binding in result['results']['bindings']:
                property_uri = binding.get('property', {}).get('value', '')
                property_id = self.extract_id(property_uri)
                
                if direction == 'forward':
                    value = binding.get('object', {}).get('value', '')
                else:
                    value = binding.get('subject', {}).get('value', '')
                
                neighbors.append((value, property_id, direction, 'is_literal'))
        
        return neighbors
    
    def _query_entities_with_labels(self, entity_id: str, direction: str = 'forward') -> Tuple[List[Tuple[str, str, str, str]], Dict[str, str]]:
        """查询有标签的实体邻居"""
        if direction == 'forward':
            pattern = f"wd:{entity_id} ?property ?object"
            target_var = "?object"
            label_var = "?objectLabel"
            extract_key = "object"
        else:
            pattern = f"?subject ?property wd:{entity_id}"
            target_var = "?subject"
            label_var = "?subjectLabel"
            extract_key = "subject"
        
        query = f"""
        {self._get_sparql_prefixes()}
        SELECT ?property {target_var} {label_var} WHERE {{
            {pattern} .
            FILTER(STRSTARTS(STR(?property), "http://www.wikidata.org/prop/direct/"))
            FILTER(isIRI({target_var}))
            {target_var} rdfs:label {label_var} .
            {self._build_label_filter().replace('?label', label_var)}
        }}
        LIMIT 1000
        """
        
        neighbors = []
        qid_label_map = {}
        
        result = self.execute_sparql(query)
        if result and 'results' in result:
            for binding in result['results']['bindings']:
                property_uri = binding.get('property', {}).get('value', '')
                property_id = self.extract_id(property_uri)
                
                entity_uri = binding.get(extract_key, {}).get('value', '')
                entity_id = self.extract_id(entity_uri)
                entity_label = binding.get(f'{extract_key}Label', {}).get('value', '')
                
                if entity_id and entity_label:
                    neighbors.append((entity_id, property_id, direction, 'is_entity'))
                    qid_label_map[entity_id] = entity_label
        
        return neighbors, qid_label_map
    
    def _get_forward_neighbors(self, entity_id: str) -> Tuple[List[Tuple[str, str, str, str]], Dict[str, str]]:
        """获取前向邻居"""
        # Step 1: 获取字面值邻居
        literal_neighbors = self._query_literals(entity_id, 'forward')
        
        # Step 2: 获取实体邻居及其标签
        entity_neighbors, qid_label_map = self._query_entities_with_labels(entity_id, 'forward')
        
        # 合并结果
        all_neighbors = literal_neighbors + entity_neighbors
        return all_neighbors, qid_label_map
    
    def _get_reverse_neighbors(self, entity_id: str) -> Tuple[List[Tuple[str, str, str, str]], Dict[str, str]]:
        """获取反向邻居"""
        # Step 1: 获取字面值邻居
        literal_neighbors = self._query_literals(entity_id, 'reverse')
        
        # Step 2: 获取实体邻居及其标签
        entity_neighbors, qid_label_map = self._query_entities_with_labels(entity_id, 'reverse')
        
        # 合并结果
        all_neighbors = literal_neighbors + entity_neighbors
        return all_neighbors, qid_label_map

    def get_neighbors_with_relations(self, entity_id: str, limit: int = 150, require_reverse: bool = True) -> Tuple[List[Tuple[str, str, str, str]], Dict[str, str]]:
        """
        获取实体的邻居和关系
        
        Args:
            entity_id: Wikidata实体ID (如 Q42)
            limit: 返回结果的最大数量
            require_reverse: 是否需要反向关系
        Returns:
            List[Tuple[str, str, str, str]]: [(neighbor_id, relation_id, direction, is_entity_or_literal), ...]
            Dict[str, str]: 实体ID到标签的映射
        """
        if not entity_id.startswith('Q'):
            raise ValueError(f"无效的实体ID: {entity_id}")
        
        # Step 1: 获取前向邻居
        neighbors, qid_label_map = self._get_forward_neighbors(entity_id)
        
        # Step 2: 获取反向邻居（如果需要）
        if require_reverse:
            reverse_neighbors, reverse_qid_label_map = self._get_reverse_neighbors(entity_id)
            neighbors.extend(reverse_neighbors)
            qid_label_map.update(reverse_qid_label_map)
        
        # Step 3: 规范化和去重
        neighbors = self._normalize_query_results(neighbors, entity_id)
        neighbors = self._deduplicate_neighbors(neighbors, qid_label_map)
        
        return neighbors, qid_label_map
    
    def _deduplicate_neighbors(self, neighbors: List[Tuple[str, str, str, str]], qid_label_map: Dict[str, str]) -> List[Tuple[str, str, str, str]]:
        """
        去除重复的邻居三元组，保留标签优先级最高的记录
        
        Args:
            neighbors: 邻居列表 [(neighbor_id, property_id, direction, is_entity_or_literal), ...]
            qid_label_map: 实体ID到标签的映射
        
        Returns:
            去重后的邻居列表
        """
        seen = set()
        deduplicated = []
        preferred_labels = {}  # 用于保存优先级最高的标签
        
        for neighbor_id, property_id, direction, is_entity in neighbors:
            # 创建去重key（不包含标签信息）
            dedup_key = (neighbor_id, property_id, direction, is_entity)
            
            if dedup_key not in seen:
                seen.add(dedup_key)
                deduplicated.append((neighbor_id, property_id, direction, is_entity))
                
                # 如果是实体类型，记录当前标签作为首选
                if is_entity == 'is_entity' and neighbor_id in qid_label_map:
                    preferred_labels[neighbor_id] = qid_label_map[neighbor_id]
            else:
                # 如果已经存在，检查是否需要更新标签（优先级：中文 > 英文 > 其他）
                if is_entity == 'is_entity' and neighbor_id in qid_label_map:
                    current_label = qid_label_map[neighbor_id]
                    preferred_label = preferred_labels.get(neighbor_id, '')
                    
                    # 简单的语言优先级判断
                    should_update = False
                    if self._is_chinese_label(current_label) and not self._is_chinese_label(preferred_label):
                        should_update = True
                    elif self._is_english_label(current_label) and not self._is_chinese_label(preferred_label) and not self._is_english_label(preferred_label):
                        should_update = True
                    
                    if should_update:
                        preferred_labels[neighbor_id] = current_label
        
        # 更新qid_label_map为优选标签
        for entity_id, preferred_label in preferred_labels.items():
            qid_label_map[entity_id] = preferred_label
        
        return deduplicated
    
    def _is_chinese_label(self, label: str) -> bool:
        """判断是否为中文标签"""
        if not label:
            return False
        # 简单的中文字符检测
        for char in label:
            if '\u4e00' <= char <= '\u9fff':  # 中文字符范围
                return True
        return False
    
    def _is_english_label(self, label: str) -> bool:
        """判断是否为英文标签"""
        if not label:
            return False
        # 简单的英文字符检测（主要是字母）
        return any(char.isalpha() and char.isascii() for char in label)
    
    def get_entity_label(self, entity_id: str, language: str = 'zh') -> Optional[str]:
        """获取实体的标签"""
        query = f"""
        {self._get_sparql_prefixes()}
        SELECT ?label WHERE {{
          wd:{entity_id} rdfs:label ?label .
          FILTER(LANG(?label) = "{language}")
        }}
        LIMIT 1
        """
        
        try:
            result = self.execute_sparql(query)
            bindings = result.get('results', {}).get('bindings', [])
            if bindings:
                return bindings[0].get('label', {}).get('value', '')
            return None
        except Exception as e:
            print(f"查询实体 {entity_id} 的标签时出错: {e}")
            return None
    
    def _normalize_query_results(self, results: List[Tuple[str, str, str, str]], 
                               entity_id: str) -> List[Tuple[str, str, str, str]]:
        """
        规范化查询结果格式
        
        Args:
            results: 原始查询结果
            entity_id: 当前实体ID
        
        Returns:
            规范化后的结果 [(neighbor_id, relation_id, direction, is_entity_or_literal), ...]
        """
        normalized = []
        seen = set()
        
        for item in results:
            # 确保每个元组有4个元素
            if len(item) == 4:
                neighbor_id, relation_id, direction, is_entity = item
                
                # 创建唯一键
                key = (neighbor_id, relation_id, direction)
                if key not in seen:
                    seen.add(key)
                    
                    # 确保关系ID格式正确（只保留P开头的ID）
                    if relation_id.startswith('http'):
                        relation_id = self.extract_id(relation_id) or relation_id
                    
                    # 确保实体ID格式正确
                    if neighbor_id.startswith('http'):
                        neighbor_id = self.extract_id(neighbor_id) or neighbor_id
                    
                    normalized.append((neighbor_id, relation_id, direction, is_entity))
        
        return normalized
    
    def _merge_query_results(self, literals: List[Tuple[str, str, str, str]], 
                           entities: List[Tuple[str, str, str, str]]) -> List[Tuple[str, str, str, str]]:
        """
        合并字面值和实体查询结果
        
        Args:
            literals: 字面值查询结果
            entities: 实体查询结果
        
        Returns:
            合并后的结果
        """
        # 使用字典去重，键为(neighbor_id, relation_id, direction)
        merged_dict = {}
        
        # 先添加实体（优先级更高）
        for neighbor_id, relation_id, direction, is_entity in entities:
            key = (neighbor_id, relation_id, direction)
            merged_dict[key] = (neighbor_id, relation_id, direction, is_entity)
        
        # 再添加字面值（如果没有重复）
        for neighbor_id, relation_id, direction, is_entity in literals:
            key = (neighbor_id, relation_id, direction)
            if key not in merged_dict:
                merged_dict[key] = (neighbor_id, relation_id, direction, is_entity)
        
        return list(merged_dict.values())


class DistinguishingSetCalculator:
    """
    改进的识别集计算器，支持两种策略
    
    严谨策略（strict_mode=True）：
    1. 随机选择一个三元组
    2. 使用SPARQL查询验证是否能唯一识别
    3. 如果不能，继续添加三元组，最多6个
    4. 连续失败3次则认为无识别集
    
    宽松策略（strict_mode=False）：
    1. 按关系对邻居进行分组
    2. 随机选择最多3个不同的关系
    3. 从每个关系中随机选择一个邻居作为识别集成员
    4. 优先级高，成功率高，但不一定是最小识别集
    """
    
    def __init__(self, wikidata_client: Optional['WikidataClient'] = None, strict_mode: bool = True):
        self.cache = {}
        self.wikidata_client = wikidata_client
        self.strict_mode = strict_mode  # True使用严谨策略，False使用宽松策略
        self.max_triples = 4  # 最大三元组数量
        self.max_attempts = 10  # 最大尝试次数（从8降到6，减少查询次数）
        self.request_count = 0  # 跟踪请求次数
        self.max_queries_per_entity = 35  # 每个实体最多30次查询
    
    def get_minimal_distinguishing_set(self, entity_id: str, 
                                     neighbors: List[Tuple[str, str, str, str]]) -> Set[str]:
        """
        计算实体的最小识别集，支持两种策略
        
        Args:
            entity_id: 目标实体ID
            neighbors: 邻居信息列表 [(neighbor_id, relation_id, direction, is_entity_or_literal), ...]
                      注意：调用方应该已经完成所有必要的过滤（如排除当前路径节点、失败节点等）
        
        Returns:
            Set[str]: 最小识别邻居集合
        """
        cache_key = entity_id
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # 重置请求计数器
        self.request_count = 0
        
        try:
            # 过滤出实体类型的邻居（所有其他过滤已在调用方完成）
            entity_neighbors = [(n_id, r_id, dir, is_e) for n_id, r_id, dir, is_e in neighbors 
                               if is_e == 'is_entity']
            
            if not entity_neighbors:
                self.cache[cache_key] = set()
                return set()
            
            # 根据模式选择策略
            if self.strict_mode:
                return self._get_strict_distinguishing_set(entity_id, entity_neighbors)
            else:
                return self._get_relaxed_distinguishing_set(entity_id, entity_neighbors)
            
        except Exception as e:
            print(f"实体 {entity_id} 的识别集构建失败: {e} (已执行 {self.request_count} 次查询)")
            self.cache[cache_key] = set()
            return set()
    
    def _get_strict_distinguishing_set(self, entity_id: str, 
                                      entity_neighbors: List[Tuple[str, str, str, str]]) -> Set[str]:
        """
        严谨策略：需要验证识别集的唯一性（原逻辑）
        """
        assert self.wikidata_client is not None, "wikidata_client is not initialized"
        
        # 智能退出：先用所有邻居测试，如果无法唯一识别则直接返回
        if len(entity_neighbors) <= 30:
            if not self._test_all_neighbors_uniqueness(entity_id, entity_neighbors):
                self.cache[entity_id] = set()
                return set()
        
        # 智能重试：使用最佳识别集构建逻辑
        best_result = self._build_best_distinguishing_set(entity_id, entity_neighbors)
        
        self.cache[entity_id] = best_result
        print(f"实体 {entity_id} 的识别集构建完成（严谨模式），共执行了 {self.request_count} 次SPARQL查询")
        return best_result
    
    def _get_relaxed_distinguishing_set(self, entity_id: str, 
                                       entity_neighbors: List[Tuple[str, str, str, str]]) -> Set[str]:
        """
        宽松策略：无需验证，基于关系多样性的快速识别集构建
        
        逻辑：
        1. 按关系对邻居进行分组
        2. 随机选择最多3个不同的关系
        3. 从每个关系中随机选择一个邻居
        4. 这种方法更快、成功率高，但可能不是最小识别集
        """
        try:
            # 1. 按关系ID对邻居进行分组
            relation_groups = {}
            for neighbor_id, relation_id, direction, is_entity in entity_neighbors:
                if is_entity == 'is_entity':
                    if relation_id not in relation_groups:
                        relation_groups[relation_id] = []
                    relation_groups[relation_id].append(neighbor_id)
            
            if not relation_groups:
                self.cache[entity_id] = set()
                return set()
            
            distinguish_set = set()
            
            # 2. 随机选择最多3个不同的关系
            selected_relations = list(relation_groups.keys())
            random.shuffle(selected_relations)
            selected_relations = selected_relations[:3]  # 最多选择3个不同关系
            
            # 3. 从每个选中的关系中随机选择一个邻居
            for relation_id in selected_relations:
                neighbors_for_relation = relation_groups[relation_id]
                selected_neighbor = random.choice(neighbors_for_relation)
                distinguish_set.add(selected_neighbor)
            
            self.cache[entity_id] = distinguish_set
            print(f"实体 {entity_id} 的识别集构建完成（宽松模式），共{len(distinguish_set)}个邻居")
            return distinguish_set
            
        except Exception as e:
            print(f"宽松策略计算实体 {entity_id} 的识别集时出错: {e}")
            self.cache[entity_id] = set()
            return set()
    
    def _test_all_neighbors_uniqueness(self, entity_id: str, 
                                      entity_neighbors: List[Tuple[str, str, str, str]]) -> bool:
        """
        测试使用所有邻居是否能唯一识别实体
        
        Args:
            entity_id: 目标实体ID
            entity_neighbors: 所有邻居列表
            
        Returns:
            bool: True表示能唯一识别，False表示不能
        """
        if not entity_neighbors:
            return False
        
        try:
            # 构建包含所有邻居的三元组
            all_triples, _ = self._build_candidate_triples(entity_id, entity_neighbors)
            
            # 验证是否能唯一识别
            return self._verify_unique_identification(entity_id, all_triples)
            
        except Exception as e:
            return False
    
    def _build_best_distinguishing_set(self, entity_id: str, 
                                      entity_neighbors: List[Tuple[str, str, str, str]]) -> Set[str]:
        """
        构建最佳识别集：尝试多种策略并返回最大的有效识别集
        """
        best_set = set()
        best_size = 0
        
        retry_diversity = int(self.max_attempts * 0.4) if self.max_attempts > 1 else 1
        retry_random = self.max_attempts - retry_diversity
        
        # 第一轮：使用关系多样性策略
        for attempt in range(retry_diversity):
            # 检查是否超过查询限制
            if self.request_count >= self.max_queries_per_entity:
                print(f"已达到查询限制 ({self.max_queries_per_entity})，提前终止")
                break
            
            # 直接内联策略逻辑：多样性策略
            candidates = self._ensure_relation_diversity(entity_neighbors)
            current_set = self._build_distinguishing_set_batched(entity_id, candidates)
            current_size = len(current_set)
            
            if current_size > best_size:
                best_set = current_set
                best_size = current_size
                # 早期终止：如果找到足够大的识别集，提前返回
                if current_size >= min(3, self.max_triples):
                    print(f"找到足够大的识别集 (size={current_size})，提前终止")
                    return best_set
            time.sleep(0.01)
        
        # 第二轮：使用随机策略
        for attempt in range(retry_random):
            # 检查是否超过查询限制
            if self.request_count >= self.max_queries_per_entity:
                print(f"已达到查询限制 ({self.max_queries_per_entity})，提前终止")
                break
            
            # 直接内联策略逻辑：随机策略
            candidates = entity_neighbors.copy()
            random.shuffle(candidates)
            current_set = self._build_distinguishing_set_incremental(entity_id, candidates)
            current_size = len(current_set)
            
            if current_size > best_size:
                best_set = current_set
                best_size = current_size
                # 早期终止：如果找到足够大的识别集，提前返回
                if current_size >= min(3, self.max_triples):
                    print(f"找到足够大的识别集 (size={current_size})，提前终止")
                    return best_set
            time.sleep(0.01)
        return best_set
    
    def _build_distinguishing_set_batched(self, entity_id: str, 
                                         candidates: List[Tuple[str, str, str, str]]) -> Set[str]:
        """批量验证模式：尝试不同大小的组合"""
        for size in range(1, min(len(candidates), self.max_triples) + 1):
            # 检查请求限制
            if self.request_count >= self.max_queries_per_entity:
                break
            
            selected_candidates = candidates[:size]
            candidate_triples, candidate_set = self._build_candidate_triples(entity_id, selected_candidates)
            
            if self._verify_unique_identification(entity_id, candidate_triples):
                return candidate_set
        
        return set()
    
    def _build_distinguishing_set_incremental(self, entity_id: str, 
                                            candidates: List[Tuple[str, str, str, str]]) -> Set[str]:
        """递增验证模式：逐步添加邻居"""
        for size in range(1, min(len(candidates), self.max_triples) + 1):
            # 检查请求限制
            if self.request_count >= self.max_queries_per_entity:
                break
            
            # 使用前size个候选者
            selected_candidates = candidates[:size]
            
            # 复用三元组构建逻辑
            candidate_triples, candidate_set = self._build_candidate_triples(entity_id, selected_candidates)
            
            # 验证当前候选集是否能唯一识别
            if self._verify_unique_identification(entity_id, candidate_triples):
                return candidate_set
        
        return set()
    
    def _build_candidate_triples(self, entity_id: str, 
                               candidates: List[Tuple[str, str, str, str]]) -> Tuple[List[Tuple[str, str, str, str]], Set[str]]:
        """
        构建候选三元组的共同逻辑
        
        Returns:
            Tuple[候选三元组列表, 候选集合]
        """
        candidate_triples = []
        candidate_set = set()
        
        for neighbor_id, relation_id, direction, _ in candidates:
            if direction == 'forward':
                candidate_triples.append((entity_id, relation_id, neighbor_id, direction))
            else:
                candidate_triples.append((neighbor_id, relation_id, entity_id, direction))
            candidate_set.add(neighbor_id)
        
        return candidate_triples, candidate_set
    
    def _ensure_relation_diversity(self, entity_neighbors: List[Tuple[str, str, str, str]]) -> List[Tuple[str, str, str, str]]:
        """确保关系多样性：从每个关系中随机选择邻居"""
        relation_groups = {}
        for neighbor in entity_neighbors:
            relation = neighbor[1]
            if relation not in relation_groups:
                relation_groups[relation] = []
            relation_groups[relation].append(neighbor)
        
        # 从每个关系组中随机选1个，直到达到max_triples
        selected = []
        relations = list(relation_groups.keys())
        random.shuffle(relations)
        
        for relation in relations:
            if len(selected) >= self.max_triples:
                break
            neighbor = random.choice(relation_groups[relation])
            selected.append(neighbor)
        
        return selected
    
    def _verify_unique_identification(self, target_entity: str, 
                                    triples: List[Tuple[str, str, str, str]]) -> bool:
        """
        使用SPARQL查询验证三元组集合是否能唯一识别目标实体
        
        Args:
            target_entity: 目标实体ID
            triples: 三元组列表 [(entity, relation, neighbor, direction), ...]
        
        Returns:
            bool: 是否能唯一识别
        """
        try:
            # 构建SPARQL查询
            query = self._build_verification_query(triples)
            
            # 增加请求计数
            self.request_count += 1
            
            # 执行查询
            results = self.wikidata_client.execute_sparql(query, timeout=10)
            bindings = results.get('results', {}).get('bindings', [])
            
            # 检查结果：如果只有一个实体满足所有条件，且该实体是目标实体
            if len(bindings) == 1:
                result_entity = bindings[0].get('entity', {}).get('value', '')
                if result_entity.endswith(f'/{target_entity}'):
                    return True
            
            return False
            
        except Exception as e:
            print(f"验证唯一识别时出错: {e}")
            return False
    
    def _build_verification_query(self, triples: List[Tuple[str, str, str, str]]) -> str:
        """构建验证查询的SPARQL"""
        patterns = []
        
        for i, (subject, relation, object_val, direction) in enumerate(triples):
            # 确保关系ID格式正确
            if not relation.startswith('P'):
                continue
                
            if direction == 'forward':
                patterns.append(f"?entity wdt:{relation} wd:{object_val} .")
            else:
                patterns.append(f"wd:{subject} wdt:{relation} ?entity .")
        
        if not patterns:
            return ""
            
        query = f"""
        PREFIX wd: <http://www.wikidata.org/entity/>
        PREFIX wdt: <http://www.wikidata.org/prop/direct/>
        
        SELECT DISTINCT ?entity WHERE {{
            {' '.join(patterns)}
        }}
        LIMIT 10
        """
        
        return query
    

# TODO, implement
class LLMDistinguishingSetCalculator(DistinguishingSetCalculator):
    """Literal识别集计算器"""
    
    def __init__(self):
        self.cache = {}


def create_wikidata_interface(strict_mode: bool = True) -> Tuple[WikidataClient, DistinguishingSetCalculator]:
    """
    创建Wikidata接口实例
    
    Args:
        strict_mode: True使用严谨策略（验证识别集唯一性），False使用宽松策略（快速构建）
    
    Returns:
        Tuple[WikidataClient, DistinguishingSetCalculator]: Wikidata客户端和识别集计算器
    """
    client = WikidataClient()
    calculator = DistinguishingSetCalculator(wikidata_client=client, strict_mode=strict_mode)
    return client, calculator
