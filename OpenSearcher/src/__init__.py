"""
KG_v3 模块
提供知识图谱构建和推理DAG生成功能
"""

from graph import Graph, Node
from utils.wikidata_utils import (
    WikidataClient,
    DistinguishingSetCalculator,
    LLMDistinguishingSetCalculator,
    create_wikidata_interface,
    SAMPLE_ENTITIES
)
from graph_builder import (
    build_reasoning_dag_with_retries,
    GraphBuildResult,
)
from dag import (
    ReasoningDAG,
    DAGNode,
    DAGEdge
)

# 版本信息
__version__ = "2.0.0"

# 公开的API
__all__ = [
    # 核心构建功能
    'build_reasoning_dag_with_retries', 
    
    # 结果类
    'GraphBuildResult',
    
    # DAG数据结构
    'ReasoningDAG',
    'DAGNode', 
    'DAGEdge',
    
    # 构建过程相关
    'Graph',
    'Node',
    'WikidataClient',
    'DistinguishingSetCalculator',
    'LLMDistinguishingSetCalculator',
    'create_wikidata_interface',
    
    # 示例数据
    'SAMPLE_ENTITIES',
] 