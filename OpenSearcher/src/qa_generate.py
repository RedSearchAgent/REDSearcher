#!/usr/bin/env python3
"""
多跳问题生成器

功能：
1. 加载DAG，进行拓扑排序
2. 为被扩展的节点生成描述
3. 构造多跳问题
4. 将问题模糊化
"""

import json
import os
import sys
from typing import Dict, List, Optional, Callable, Any
from collections import defaultdict, deque
from functools import wraps
import requests
import time
import random
from openai import OpenAI

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from prompt import ITEM_DESCRIPTION_PROMPT, QUERY_GENERATE_PROMPT, QUERY_FUZZY_PROMPT


def execute_with_retries(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: tuple = (Exception,)
):
    """
    通用重试装饰器
    
    Args:
        max_retries: 最大重试次数
        initial_delay: 初始延迟时间（秒）
        backoff_factor: 退避因子（每次重试延迟时间翻倍）
        exceptions: 需要捕获并重试的异常类型
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            delay = initial_delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt < max_retries:
                        print(f"⚠️  {func.__name__} 失败 (尝试 {attempt + 1}/{max_retries + 1}): {e}")
                        print(f"   等待 {delay:.1f} 秒后重试...")
                        time.sleep(delay)
                        delay *= backoff_factor
                    else:
                        print(f"❌ {func.__name__} 失败，已达最大重试次数 ({max_retries + 1})")
            
            # 所有重试都失败，抛出最后一个异常或返回空字符串
            if last_exception:
                print(f"❌ 最终失败: {last_exception}")
            return ""
        
        return wrapper
    return decorator

class LocalLLMClient:
    """本地部署LLM 客户端"""
    def __init__(self, api_key, model_name, endpoint=None):
        if not endpoint:
            raise ValueError("Configure the local LLM endpoint before using it")
        self.client = OpenAI(
            api_key=api_key,
            base_url=endpoint
        )
        self.model_name = model_name
    
    @execute_with_retries(max_retries=3, initial_delay=2.0, backoff_factor=2.0)
    def generate_content(self, prompt: str, temperature: float = 0.7, max_tokens: int = 8192, timeout: int = 120) -> str:
        """
        调用本地 LLM API 生成内容
        
        带自动重试机制：最多重试3次，延迟2秒起步，指数退避
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            stream=False,
            n=1,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        return content if content else ""

class GeminiClient:
    """Gemini API客户端"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or GEMINI_CONFIG["api_key"]
        self.url = GEMINI_CONFIG["url"]
        self.headers = {
            'api-key': self.api_key,
            'Content-Type': 'application/json'
        }

    @execute_with_retries(
        max_retries=3, 
        initial_delay=2.0, 
        backoff_factor=2.0,
        exceptions=(requests.exceptions.RequestException, KeyError, IndexError, ValueError)
    )
    def generate_content(self, prompt: str, temperature: float = 0.7, max_tokens: int = 8192, timeout: int = 120) -> str:
        """
        调用 Gemini API 生成内容
        
        带自动重试机制：最多重试3次，延迟2秒起步，指数退避
        """
        if not self.url or not self.api_key:
            raise ValueError("Configure GEMINI_ENDPOINT and GEMINI_API_KEY before using Gemini")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "topP": 0.8,
                "seed": random.randint(0, 1000)
            }
        }
        
        response = requests.post(self.url, headers=self.headers, json=payload, timeout=timeout)
        response.raise_for_status()
        
        response_json = response.json()
        if "candidates" in response_json and len(response_json["candidates"]) > 0:
            content = response_json["candidates"][0]["content"]["parts"][0]["text"]
            return content.strip()
        else:
            # 如果没有 candidates，抛出异常触发重试
            raise ValueError(f"API响应中没有candidates: {response_json}")

from config import STORAGE_CONFIG, QA_GENERATION_CONFIG, LLM_CONFIG, GEMINI_CONFIG

class MultiHopQuestionGenerator:
    """多跳问题生成器"""
    
    def __init__(self):
        self.dag_dir = STORAGE_CONFIG["dag_storage_dir"]
        self.wiki_dir = STORAGE_CONFIG["wikipedia_storage_dir"]
        self.description_dir = STORAGE_CONFIG["item_description_dir"]
        self.base_query_dir = STORAGE_CONFIG["base_query_dir"]
        self.fuzzy_query_dir = STORAGE_CONFIG["fuzzy_query_dir"]
        
        # 确保输出目录存在
        os.makedirs(self.description_dir, exist_ok=True)
        os.makedirs(self.base_query_dir, exist_ok=True)
        os.makedirs(self.fuzzy_query_dir, exist_ok=True)
        
        self.gemini_client = GeminiClient()

        self._init_local_llm_client()
    
    def _init_local_llm_client(self):
        self.desc_use_gemini = QA_GENERATION_CONFIG["description_use_gemini"]
        self.fuzzy_use_gemini = QA_GENERATION_CONFIG["fuzzy_use_gemini"]
        self.description_llm_client = None
        self.fuzzy_llm_client = None
        if not self.desc_use_gemini:
            self.description_llm_client = self._create_local_client("description")
        if not self.fuzzy_use_gemini:
            self._get_fuzzy_client()

    @staticmethod
    def _create_local_client(stage):
        settings = LLM_CONFIG[stage]
        prefix = stage.upper() + "_LLM_"
        return LocalLLMClient(
            api_key=settings.get("token") or os.getenv(prefix + "TOKEN"),
            endpoint=settings.get("endpoint") or os.getenv(prefix + "ENDPOINT"),
            model_name=settings.get("name") or os.getenv(prefix + "NAME"),
        )

    def _get_fuzzy_client(self):
        if self.fuzzy_llm_client is None:
            self.fuzzy_llm_client = self._create_local_client("fuzzy")
        return self.fuzzy_llm_client

    def load_dag(self, dag_file: str) -> Dict:
        """加载DAG文件"""
        # 如果dag_file是完整路径，直接使用；否则与dag_dir组合
        if os.path.isabs(dag_file):
            dag_path = dag_file
        else:
            dag_path = os.path.join(self.dag_dir, dag_file)
            
        try:
            with open(dag_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"加载DAG文件失败 {dag_file}: {e}")
            return {}
    
    def load_wikipedia_text(self, qid: str) -> str:
        """加载Wikipedia文本"""
        wiki_path = os.path.join(self.wiki_dir, f"{qid}.text")
        try:
            if os.path.exists(wiki_path):
                with open(wiki_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    return content if content else ""
            return ""
        except Exception as e:
            print(f"加载Wikipedia文本失败 {qid}: {e}")
            return ""
    
    def load_item_description(self, seed_qid: str, cur_qid: str) -> Optional[str]:
        """加载已生成的实体描述"""
        desc_path = os.path.join(self.description_dir, f"{seed_qid}_{cur_qid}.json")
        try:
            if os.path.exists(desc_path):
                with open(desc_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get("descriptions")
            return None
        except Exception as e:
            print(f"加载实体描述失败 {seed_qid}_{cur_qid}: {e}")
            return None
    
    def save_item_description(self, seed_qid: str, cur_qid: str, description: str):
        """保存实体描述"""
        desc_path = os.path.join(self.description_dir, f"{seed_qid}_{cur_qid}.json")
        
        # 检查文件是否已存在
        if os.path.exists(desc_path):
            print(f"✅ {seed_qid}_{cur_qid} 描述文件已存在，跳过保存")
            return
            
        try:
            with open(desc_path, 'w', encoding='utf-8') as f:
                json.dump({"descriptions": description}, f, ensure_ascii=False, indent=2)
            print(f"✅ 已保存描述: {seed_qid}_{cur_qid}")
        except Exception as e:
            print(f"保存实体描述失败 {seed_qid}_{cur_qid}: {e}")
    
    def extract_seed_qid_from_dag_file(self, dag_file: str) -> str:
        """从DAG文件名中提取seed QID"""
        # 从完整路径中提取QID，支持格式：Q123.json 或 dag_Q123.json
        import os
        filename = os.path.basename(dag_file)
        
        if filename.startswith("dag_") and filename.endswith(".json"):
            return filename[4:-5]  # 去掉 "dag_" 前缀和 ".json" 后缀
        elif filename.endswith(".json"):
            return filename[:-5]   # 去掉 ".json" 后缀
        else:
            # 兜底处理
            return filename.replace("dag_", "").replace(".json", "")
    
    def collect_ancestors_for_node(self, node_id: str, edges: Dict, all_nodes: set) -> List[str]:
        """
        收集节点的所有祖先节点（在识别集链中），包括expanded nodes和leaf nodes
        
        Args:
            node_id: 目标节点ID
            edges: DAG边集合
            all_nodes: 所有节点集合（用于验证节点存在）
            
        Returns:
            List[str]: 祖先节点ID列表（包括expanded和leaf节点）
        """
        ancestors = []
        visited = set()
        
        # BFS收集所有祖先（包括叶子节点）
        queue = deque([node_id])
        visited.add(node_id)
        
        while queue:
            current = queue.popleft()
            
            # 查找指向当前节点的所有边
            for edge in edges.get("distinguish", []):
                if edge["to"] == current:
                    from_node = edge["from"]
                    # 收集所有祖先节点（不再限制只收集expanded_nodes）
                    if from_node in all_nodes and from_node not in visited:
                        ancestors.append(from_node)
                        visited.add(from_node)
                        queue.append(from_node)
        
        return ancestors
    
    def topological_sort_dag(self, dag_data: Dict) -> tuple:
        """
        对DAG进行拓扑排序，返回扩展节点的处理顺序和每个节点的祖先映射
        
        Returns:
            Tuple[List[str], Dict[str, List[str]]]: (排序后的节点列表, 节点到祖先列表的映射)
        """
        dag = dag_data.get("dag", {})
        nodes = dag.get("nodes", {})
        edges = dag.get("edges", {})
        
        # 找出所有有识别集的节点（需要生成描述的节点）
        expanded_nodes = set()
        for node_id, node_data in nodes.items():
            if node_data.get("distinguish_set", []):
                expanded_nodes.add(node_id)
        
        if not expanded_nodes:
            return [], {}
        
        # 构建依赖图：如果A指向B，则A需要在B之前处理
        in_degree = {node: 0 for node in expanded_nodes}
        graph = defaultdict(list)

        # 处理识别集边
        for edge in edges.get("distinguish", []):
            from_node = edge["from"]
            to_node = edge["to"]
            if from_node in expanded_nodes and to_node in expanded_nodes:
                graph[from_node].append(to_node)
                in_degree[to_node] += 1
        
        # 拓扑排序
        queue = deque([node for node in expanded_nodes if in_degree[node] == 0])
        result = []
        
        while queue:
            current = queue.popleft()
            result.append(current)
            
            for neighbor in graph[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        # 检查是否有环
        if len(result) != len(expanded_nodes):
            print(f"⚠️ 检测到环形依赖，使用备用排序")
            # 使用节点ID排序作为备用
            result = sorted(list(expanded_nodes))
        
        # 获取所有节点集合（用于祖先收集）
        all_nodes = set(nodes.keys())
        
        # 为每个节点收集祖先（包括expanded和leaf节点）
        ancestors_map = {}
        for node in result:
            ancestors_map[node] = self.collect_ancestors_for_node(node, edges, all_nodes)
        
        return result, ancestors_map
    
    # 三元组方向有bug，这里只有reasoning方向的，但是reasoning方向对应实际wikipedia的三元组可能是反的
    def extract_incoming_triples(self, target_node: str, dag_data: Dict) -> List[List[str]]:
        """
        提取指向目标节点的三元组
        
        edges['distinguish'] 样例:
        [
            {
                "from": "Q100437179",
                "to": "Q60",
                "relation": "P915",
                "relation_label": "filming location",
                "type": "distinguish",
                "reasoning_direction": "forward",
                "wikidata_direction": "reverse",
                "wikidata_edge_description": "Q60 --[filming location]--> Q100437179"
            },
            {
                "from": "Q685038",
                "to": "Q100437179",
                "relation": "P195",
                "relation_label": "collection",
                "type": "distinguish",
                "reasoning_direction": "forward",
                "wikidata_direction": "forward",
                "wikidata_edge_description": "Q685038 --[collection]--> Q100437179"
            },
        ]
        对于“wikidata_direction” 是 forward 的, 对应实际wikipedia的三元组应该是 (from, relation, to)
        对于“wikidata_direction” 是 reverse 的, 对应实际wikipedia的三元组应该是 (to, relation, from)
        """
        dag = dag_data.get("dag", {})
        edges = dag.get("edges", {})
        labels = dag.get("labels", {})
        node_labels = labels.get("nodes", {})
        relation_labels = labels.get("relations", {})
        
        triples = []

        # 处理识别集边
        for edge in edges.get("distinguish", []):
            if edge["to"] == target_node:
                # 根据 wikidata_direction 确定三元组的正确方向
                if edge.get("wikidata_direction") == "forward":
                    # forward: 实际三元组是 (from, relation, to)
                    head = node_labels.get(edge["from"], edge["from"])
                    relation = relation_labels.get(edge["relation"], edge["relation"])
                    tail = node_labels.get(edge["to"], edge["to"])
                else:
                    # reverse: 实际三元组是 (to, relation, from)
                    head = node_labels.get(edge["to"], edge["to"])
                    relation = relation_labels.get(edge["relation"], edge["relation"])
                    tail = node_labels.get(edge["from"], edge["from"])
                triples.append([head, relation, tail])
        
        return triples
    
    def generate_item_description(self, seed_qid: str, qid: str, dag_data: Dict, 
                                 ancestors: Optional[List[str]] = None) -> Optional[str]:
        """
        为单个实体生成描述
        
        Args:
            seed_qid: 种子实体ID
            qid: 当前实体ID
            dag_data: DAG数据
            ancestors: 祖先节点ID列表（用于强制包含祖先信息）
        """
        # 检查是否已经存在描述
        existing_desc = self.load_item_description(seed_qid, qid)
        if existing_desc is not None:
            print(f"✅ {seed_qid}_{qid} 描述已存在")
            return existing_desc
        
        print(f"🔄 生成 {qid} 的描述...")
        
        # 获取实体名称
        dag = dag_data.get("dag", {})
        node_labels = dag.get("labels", {}).get("nodes", {})
        entity_name = node_labels.get(qid, qid)
        
        # 提取指向该节点的三元组
        triples = self.extract_incoming_triples(qid, dag_data)
        
        # 构建已有实体的描述信息（增强版）
        item_descriptions = []
        for triple in triples:
            # head_entity 应该是 related_entity, 不一定是第一个
            if triple[0] == entity_name:
                related_entity_name = triple[2]
            else:
                related_entity_name = triple[0]
            # 查找对应的QID
            related_qid = None
            for node_qid, label in node_labels.items():
                if label == related_entity_name:
                    related_qid = node_qid
                    break
            
            if related_qid:
                # 尝试加载已生成的描述
                head_desc = self.load_item_description(seed_qid, related_qid)
                
                if head_desc:
                    # 如果有生成的描述，直接使用
                    item_descriptions.append(f"{related_entity_name}: {head_desc}")
                else:
                    # 如果没有生成的描述，尝试使用Wikipedia信息作为替代
                    related_wiki = self.load_wikipedia_text(related_qid)
                    if related_wiki:
                        # 使用Wikipedia前500字符作为上下文
                        wiki_summary = related_wiki[:1000].strip()
                        item_descriptions.append(f"{related_entity_name}: {wiki_summary}")
                    else:
                        item_descriptions.append(f"{related_entity_name}: [No description available]")
        
        # 收集祖先节点的描述信息（包括expanded和leaf节点）
        ancestor_descriptions = []
        if ancestors:
            for ancestor_qid in ancestors:
                ancestor_label = node_labels.get(ancestor_qid, ancestor_qid)
                ancestor_desc = self.load_item_description(seed_qid, ancestor_qid)
                
                if ancestor_desc:
                    # Expanded节点有生成的描述
                    ancestor_descriptions.append(f"{ancestor_label}: {ancestor_desc}")
                else:
                    # 叶子节点没有生成的描述，使用Wikipedia信息
                    ancestor_wiki = self.load_wikipedia_text(ancestor_qid)
                    if ancestor_wiki:
                        wiki_summary = ancestor_wiki[:800].strip()
                        ancestor_descriptions.append(f"{ancestor_label} (leaf context): {wiki_summary}")
                    # 如果连Wikipedia都没有，跳过（避免"No description available"噪音）
        
        # 加载Wikipedia文本
        wiki_text = self.load_wikipedia_text(qid)
        
        # 构造prompt
        triples_str = json.dumps(triples, ensure_ascii=False, indent=2)
        
        # 构建完整的 item descriptions：直接依赖 + 祖先上下文
        all_item_descriptions = item_descriptions.copy()
        
        # 添加祖先描述（如果有）- 祖先描述已经是综合的，包含了所有传递信息
        if ancestor_descriptions:
            all_item_descriptions.append("\n--- Ancestor Context (MUST BE INCLUDED) ---")
            all_item_descriptions.extend(ancestor_descriptions)
        
        item_desc_str = "\n".join(all_item_descriptions) if all_item_descriptions else "No item descriptions available."
        wiki_snippet = wiki_text[:8000] if wiki_text else "No Wikipedia information available."
        
        prompt = ITEM_DESCRIPTION_PROMPT % (entity_name, triples_str, item_desc_str, wiki_snippet)

        if qid in ["Q95"]:
            print("Last node!")
        
        max_retries = 5

        for i in range(max_retries):
            # 调用API生成描述
            if self.desc_use_gemini:
                response = self.gemini_client.generate_content(prompt, temperature=0.3)
            else:
                response = self.description_llm_client.generate_content(prompt, temperature=0.3)
        
            if response:
                try:
                    # 尝试解析JSON响应
                    response_clean = response.strip()
                    if response_clean.startswith("```json"):
                        response_clean = response_clean[7:]
                    if response_clean.endswith("```"):
                        response_clean = response_clean[:-3]
                    response_clean = response_clean.strip()
                    
                    result = json.loads(response_clean)
                    if "description" in result:
                        description = result.get("description")
                    elif "descriptions" in result:
                        description = result.get("descriptions")
                    else:
                        description = ''
                    
                    if description and description.lower() != "null":
                        self.save_item_description(seed_qid, qid, description)
                        return description
                    else:
                        print(f"⚠️ {seed_qid}_{qid} 生成的描述为空或null")
                        self.save_item_description(seed_qid, qid, "")
                        return ""
                        
                except json.JSONDecodeError as e:
                    print(f"❌ 解析{qid}描述响应失败: {e}, 重试 {i+1}/{max_retries}")
                    print(f"原始响应: {response[:200]}...")
                    time.sleep(3)
                    continue
        
        print(f"❌ {qid} 描述生成失败")
        return None
    
    def process_dag_descriptions(self, dag_file: str) -> bool:
        """处理单个DAG文件的所有实体描述"""
        print(f"\n🔄 处理DAG文件: {dag_file}")
        
        # 提取seed QID
        seed_qid = self.extract_seed_qid_from_dag_file(dag_file)
        print(f"📍 Seed QID: {seed_qid}")
        
        # 加载DAG
        dag_data = self.load_dag(dag_file)
        if not dag_data:
            return False
        
        # 拓扑排序，获取节点顺序和祖先映射
        sorted_nodes, ancestors_map = self.topological_sort_dag(dag_data)
        
        if not sorted_nodes:
            print(f"⚠️ {dag_file} 没有需要生成描述的节点")
            return True
        
        print(f"📋 需要处理的节点顺序: {sorted_nodes}")
        print(f"🔗 祖先关系:")
        for node in sorted_nodes:
            ancestors = ancestors_map.get(node, [])
            print(f"   {node}: {len(ancestors)} 个祖先 {ancestors[:3]}...")
        
        # 按拓扑顺序生成描述，传入祖先信息
        success_count = 0
        for qid in sorted_nodes:
            ancestors = ancestors_map.get(qid, [])
            result = self.generate_item_description(seed_qid, qid, dag_data, ancestors=ancestors)
            if result is not None:
                success_count += 1
            
            # 添加延迟避免API限制
            # time.sleep(2)
        
        print(f"✅ {dag_file} 处理完成: {success_count}/{len(sorted_nodes)} 个描述生成成功")
        return success_count > 0
    
    def construct_multi_hop_question(self, dag_data: Dict, seed_qid: str) -> Optional[Dict]:
        """构造多跳问题"""
        dag = dag_data.get("dag", {})
        
        # 获取答案（种子实体）
        answer_qid = seed_qid
        node_labels = dag.get("labels", {}).get("nodes", {})
        answer_entity = node_labels.get(answer_qid, answer_qid)
        
        # 识别哪些节点是被扩展的（有识别集）和叶子节点（没有识别集）
        nodes = dag.get("nodes", {})
        expanded_nodes = set()
        leaf_nodes = set()
        
        for node_id, node_data in nodes.items():
            distinguish_set = node_data.get("distinguish_set", [])
            if distinguish_set:
                expanded_nodes.add(node_id)
            else:
                # 叶子节点：没有识别集的节点（推理起点）
                leaf_nodes.add(node_id)
        
        if len(expanded_nodes) < 2:
            print("⚠️ 扩展节点不足，无法构造多跳问题")
            return None
        
        print(f"📊 节点分类: {len(expanded_nodes)} 个扩展节点, {len(leaf_nodes)} 个叶子节点")
        print(f"   扩展节点(需mask名称): {list(expanded_nodes)[:5]}")
        print(f"   叶子节点(可用名称): {list(leaf_nodes)[:5]}")
        
        # 构建推理路径（从识别集边中提取）
        edges = dag.get("edges", {})
        relation_labels = dag.get("labels", {}).get("relations", {})
        
        reasoning_path = []
        for edge in edges.get("distinguish", []):
            head = node_labels.get(edge["from"], edge["from"])
            relation = relation_labels.get(edge["relation"], edge["relation"])
            tail = node_labels.get(edge["to"], edge["to"])
            reasoning_path.append([head, relation, tail])
        
        # 收集所有相关实体的详细信息
        entity_info = {}
        all_entities = set()
        
        # 收集主链中的实体
        for triple in reasoning_path:
            all_entities.add(triple[0])  # head
            all_entities.add(triple[2])  # tail
        
        # 为每个实体收集详细信息
        for entity in all_entities:
            # 找到对应的QID
            entity_qid = None
            for qid, label in node_labels.items():
                if label == entity:
                    entity_qid = qid
                    break
            
            if entity_qid:
                # 检查是否为扩展节点或叶子节点
                is_expanded = entity_qid in expanded_nodes
                is_leaf = entity_qid in leaf_nodes
                
                # 获取生成的描述
                generated_description = self.load_item_description(seed_qid, entity_qid)
                
                # 获取Wikipedia文本
                wiki_text = self.load_wikipedia_text(entity_qid)
                # TODO, wiki 数据 snippet 不必要（或许应该按照 words，设置一个最大阈值，而不是字符数）
                wiki_snippet = wiki_text[:1000] if wiki_text else ""
                
                # 构建实体信息
                entity_info[entity] = {
                    "qid": entity_qid,
                    "is_expanded": is_expanded,
                    "is_leaf": is_leaf,  # 叶子节点可以使用名称
                    "generated_description": generated_description,
                    "wikipedia_snippet": wiki_snippet,
                    "label": entity
                }
            else:
                # 如果找不到QID，标记为非扩展
                entity_info[entity] = {
                    "qid": None,
                    "is_expanded": False,
                    "generated_description": None,
                    "wikipedia_snippet": "",
                    "label": entity
                }
        
        return {
            "reasoning_path": reasoning_path,
            "entity_info": entity_info,
            "answer_entity": answer_entity,
            "answer_qid": answer_qid,
            "expanded_nodes": list(expanded_nodes),
            "leaf_nodes": list(leaf_nodes)
        }
    
    def generate_base_query(self, multi_hop_data: Dict, seed_qid: str) -> Optional[Dict]:
        """
        生成base query（使用QUERY_GENERATE_PROMPT）
        
        根据新的prompt设计：
        - Target Answer: 答案实体名称
        - Graph Serialization: 答案节点的entity_desc_str（描述整个KG结构）
        - Wiki Snippets: expanded_nodes的wikipedia信息
        
        Args:
            multi_hop_data: 多跳数据，包含reasoning_path, entity_info等
            seed_qid: 种子实体QID（答案）
            
        Returns:
            包含thought_process和final_query的字典
        """
        # 构建输入数据
        answer_entity = multi_hop_data["answer_entity"]
        answer_qid = multi_hop_data["answer_qid"]
        entity_info = multi_hop_data.get("entity_info", {})
        expanded_nodes = multi_hop_data.get("expanded_nodes", [])
        
        # 1. Target Answer
        target_answer = answer_entity
        
        # 2. Graph Serialization - 使用答案节点的generated_description作为图的序列化表示
        answer_info = entity_info.get(answer_entity, {})
        graph_serialization = answer_info.get("generated_description", "")
        
        if not graph_serialization:
            print(f"⚠️  答案节点 {answer_entity} 没有generated_description")
            return None
        
        # 3. Wiki Snippets - 收集expanded_nodes的wikipedia信息
        wiki_snippets = {}

        # for node_name in expanded_nodes:
        #     node_info = entity_info.get(node_name, {})
        #     wiki_snippet = node_info.get("wikipedia_snippet", "")
        #     if wiki_snippet:
        #         wiki_snippets[node_name] = wiki_snippet

        for node_qid in expanded_nodes:
            # expanded_nodes 中存储的是 QID，但 entity_info 的 key 是 label
            # 需要找到 QID 对应的 label
            node_label = None
            for label, info in entity_info.items():
                if info.get("qid") == node_qid:
                    node_label = label
                    break
            
            if node_label:
                node_info = entity_info.get(node_label, {})
                wiki_snippet = node_info.get("wikipedia_snippet", "")
                if wiki_snippet:
                    wiki_snippets[node_label] = wiki_snippet
        
        wiki_snippets_str = json.dumps(wiki_snippets, ensure_ascii=False, indent=2)
        
        # 构建prompt
        prompt = QUERY_GENERATE_PROMPT % (target_answer, graph_serialization, wiki_snippets_str)
        
        response = None
        used_fallback = False
        
        # 首先尝试使用配置的 LLM
        if self.fuzzy_use_gemini:
            print("🔷 使用 Gemini 生成base query...")
            response = self.gemini_client.generate_content(prompt, temperature=0.7)
            
            # 如果 Gemini 失败，fallback 到本地 LLM
            if not response or response.strip() == "":
                print("⚠️  Gemini 调用失败，fallback 到本地 LLM")
                used_fallback = True
                response = self._get_fuzzy_client().generate_content(prompt, temperature=0.7)
        else:
            print("🔶 使用本地 LLM 生成base query...")
            response = self._get_fuzzy_client().generate_content(prompt, temperature=0.7)
        
        if response:
            try:
                # 清理响应
                response_clean = response.strip()
                if response_clean.startswith("```json"):
                    response_clean = response_clean[7:]
                if response_clean.endswith("```"):
                    response_clean = response_clean[:-3]
                response_clean = response_clean.strip()
                
                result = json.loads(response_clean)
                
                if used_fallback:
                    print("✅ Fallback 成功：本地 LLM 生成base query成功")
                else:
                    print("✅ Base query生成成功")
                
                return result
                
            except json.JSONDecodeError as e:
                print(f"❌ 解析base query响应失败: {e}")
                print(f"原始响应: {response[:200]}...")
                
                # 如果使用 Gemini 时解析失败，尝试 fallback
                if self.fuzzy_use_gemini and not used_fallback:
                    print("⚠️  Gemini 响应解析失败，尝试 fallback 到本地 LLM")
                    try:
                        response = self._get_fuzzy_client().generate_content(prompt, temperature=0.7)
                        if response:
                            response_clean = response.strip()
                            if response_clean.startswith("```json"):
                                response_clean = response_clean[7:]
                            if response_clean.endswith("```"):
                                response_clean = response_clean[:-3]
                            response_clean = response_clean.strip()
                            
                            result = json.loads(response_clean)
                            print("✅ Fallback 成功：本地 LLM 生成base query成功")
                            return result
                    except Exception as fallback_e:
                        print(f"❌ Fallback 也失败: {fallback_e}")
                
                return None
        
        print("❌ 所有尝试都失败，无法生成base query")
        return None
    
    def generate_fuzzy_question_from_base(self, base_query_data: Dict, answer_entity: str) -> Optional[Dict]:
        """
        从base query生成最终的fuzzy query（使用QUERY_FUZZY_PROMPT）
        
        Args:
            base_query_data: base query的数据，包含final_query
            answer_entity: 答案实体
            
        Returns:
            包含final_complex_query的字典
        """
        # 提取base query中的final_query作为Simple Query
        simple_query = base_query_data.get("final_query", "")
        
        if not simple_query:
            print("⚠️  base query中没有找到final_query")
            return None
        
        # 构建prompt
        prompt = QUERY_FUZZY_PROMPT % (simple_query, answer_entity)
        
        response = None
        used_fallback = False
        
        # 首先尝试使用配置的 LLM
        if self.fuzzy_use_gemini:
            print("🔷 使用 Gemini 生成fuzzy query...")
            response = self.gemini_client.generate_content(prompt, temperature=0.7)
            
            # 如果 Gemini 失败，fallback 到本地 LLM
            if not response or response.strip() == "":
                print("⚠️  Gemini 调用失败，fallback 到本地 LLM")
                used_fallback = True
                response = self._get_fuzzy_client().generate_content(prompt, temperature=0.7)
        else:
            print("🔶 使用本地 LLM 生成fuzzy query...")
            response = self._get_fuzzy_client().generate_content(prompt, temperature=0.7)
        
        if response:
            try:
                # 清理响应
                response_clean = response.strip()
                if response_clean.startswith("```json"):
                    response_clean = response_clean[7:]
                if response_clean.endswith("```"):
                    response_clean = response_clean[:-3]
                response_clean = response_clean.strip()
                
                result = json.loads(response_clean)
                
                if used_fallback:
                    print("✅ Fallback 成功：本地 LLM 生成fuzzy query成功")
                else:
                    print("✅ Fuzzy query生成成功")
                
                return result
                
            except json.JSONDecodeError as e:
                print(f"❌ 解析fuzzy query响应失败: {e}")
                print(f"原始响应: {response[:200]}...")
                
                # 如果使用 Gemini 时解析失败，尝试 fallback
                if self.fuzzy_use_gemini and not used_fallback:
                    print("⚠️  Gemini 响应解析失败，尝试 fallback 到本地 LLM")
                    try:
                        response = self._get_fuzzy_client().generate_content(prompt, temperature=0.7)
                        if response:
                            response_clean = response.strip()
                            if response_clean.startswith("```json"):
                                response_clean = response_clean[7:]
                            if response_clean.endswith("```"):
                                response_clean = response_clean[:-3]
                            response_clean = response_clean.strip()
                            
                            result = json.loads(response_clean)
                            print("✅ Fallback 成功：本地 LLM 生成fuzzy query成功")
                            return result
                    except Exception as fallback_e:
                        print(f"❌ Fallback 也失败: {fallback_e}")
                
                return None
        
        print("❌ 所有尝试都失败，无法生成fuzzy query")
        return None
    
    def save_base_query(self, dag_file: str, query_data: Dict):
        """保存base query"""
        qid = os.path.basename(dag_file).replace(".json", "")
        query_path = os.path.join(self.base_query_dir, f"{qid}.json")
        
        try:
            with open(query_path, 'w', encoding='utf-8') as f:
                json.dump(query_data, f, ensure_ascii=False, indent=2)
            print(f"✅ Base query已保存: {query_path}")
        except Exception as e:
            print(f"❌ 保存base query失败: {e}")
    
    def save_fuzzy_query(self, dag_file: str, query_data: Dict):
        """保存fuzzy query"""
        qid = os.path.basename(dag_file).replace(".json", "")
        query_path = os.path.join(self.fuzzy_query_dir, f"{qid}.json")
        
        try:
            with open(query_path, 'w', encoding='utf-8') as f:
                json.dump(query_data, f, ensure_ascii=False, indent=2)
            print(f"✅ Fuzzy query已保存: {query_path}")
        except Exception as e:
            print(f"❌ 保存fuzzy query失败: {e}")
    
    def process_single_dag(self, dag_file: str) -> bool:
        """处理单个DAG文件的完整流程（新版本：三阶段）"""
        print(f"\n{'='*60}")
        print(f"🚀 开始处理: {dag_file}")
        
        # 步骤1: 生成实体描述（保持不变）
        if not self.process_dag_descriptions(dag_file):
            print(f"❌ {dag_file} 实体描述生成失败")
            return False
        
        # 步骤2: 加载DAG并构造多跳问题数据
        dag_data = self.load_dag(dag_file)
        if not dag_data:
            return False
        
        # 提取seed QID
        seed_qid = self.extract_seed_qid_from_dag_file(dag_file)
        
        multi_hop_data = self.construct_multi_hop_question(dag_data, seed_qid)
        if not multi_hop_data:
            print(f"❌ {dag_file} 多跳问题构造失败")
            return False
        
        # 步骤3: 生成base query（使用QUERY_GENERATE_PROMPT）
        time.sleep(2)  # API延迟
        base_query = self.generate_base_query(multi_hop_data, seed_qid)
        if not base_query:
            print(f"❌ {dag_file} base query生成失败")
            return False
        
        print(f"✅ Base query生成成功")
        
        # 保存base query
        base_query_data = {
            "dag_file": dag_file,
            "reasoning_path": multi_hop_data["reasoning_path"],
            "entity_info": multi_hop_data["entity_info"],
            "expanded_nodes": multi_hop_data["expanded_nodes"],
            "leaf_nodes": multi_hop_data.get("leaf_nodes", []),
            "answer_entity": multi_hop_data["answer_entity"],
            "answer_qid": multi_hop_data["answer_qid"],
            "thought_process": base_query.get("thought_process", {}),
            "final_query": base_query.get("final_query", "")
        }
        
        # 从DAG数据中提取DOT格式（如果存在）
        if "dot_format" in dag_data:
            base_query_data["dot_format"] = dag_data["dot_format"]
        elif "dag" in dag_data and "dot_format" in dag_data["dag"]:
            base_query_data["dot_format"] = dag_data["dag"]["dot_format"]
        
        # 为向后兼容性，添加简化的entity_descriptions字段
        entity_descriptions = {}
        for entity, info in multi_hop_data["entity_info"].items():
            entity_descriptions[entity] = info.get("generated_description")
        base_query_data["entity_descriptions"] = entity_descriptions
        
        self.save_base_query(dag_file, base_query_data)
        
        # 步骤4: 生成fuzzy query（使用QUERY_FUZZY_PROMPT）
        time.sleep(2)  # API延迟
        fuzzy_query = self.generate_fuzzy_question_from_base(base_query, multi_hop_data["answer_entity"])
        if not fuzzy_query:
            print(f"❌ {dag_file} fuzzy query生成失败")
            return False
        
        print(f"✅ Fuzzy query生成成功")
        
        # 保存fuzzy query
        fuzzy_query_data = {
            "dag_file": dag_file,
            "reasoning_path": multi_hop_data["reasoning_path"],
            "entity_info": multi_hop_data["entity_info"],
            "expanded_nodes": multi_hop_data["expanded_nodes"],
            "leaf_nodes": multi_hop_data.get("leaf_nodes", []),
            "answer_entity": multi_hop_data["answer_entity"],
            "answer_qid": multi_hop_data["answer_qid"],
            "final_complex_query": fuzzy_query.get("final_complex_query", ""),
            "base_query_reference": base_query.get("final_query", "")
        }
        
        # 从DAG数据中提取DOT格式（如果存在）
        if "dot_format" in dag_data:
            fuzzy_query_data["dot_format"] = dag_data["dot_format"]
        elif "dag" in dag_data and "dot_format" in dag_data["dag"]:
            fuzzy_query_data["dot_format"] = dag_data["dag"]["dot_format"]
        
        # 为向后兼容性，添加简化的entity_descriptions字段
        fuzzy_query_data["entity_descriptions"] = entity_descriptions
        
        self.save_fuzzy_query(dag_file, fuzzy_query_data)
        
        print(f"🎉 {dag_file} 处理完成!")
        return True
