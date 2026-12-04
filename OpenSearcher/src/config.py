#!/usr/bin/env python3
"""
项目统一配置文件 - 从YAML文件加载配置
"""

import os
import yaml
from pathlib import Path

# ===== 配置文件路径 =====
def find_default_config():
    """查找默认配置文件"""
    # 优先使用环境变量 CONFIG_PATH
    if env_config := os.getenv("CONFIG_PATH"):
        return Path(env_config)
    
    # 其次使用项目根目录的 config.yaml
    root_config = Path(__file__).parent.parent / "config.yaml"
    if root_config.exists():
        return root_config
    
    # 最后查找 config/ 目录下的第一个 yaml 文件
    config_dir = Path(__file__).parent.parent / "config"
    if config_dir.exists():
        yaml_files = list(config_dir.glob("*.yaml"))
        if yaml_files:
            print(f"⚠️  未找到 config.yaml，使用: {yaml_files[0]}")
            return yaml_files[0]
    
    return root_config  # 返回默认路径，即使不存在（后续会报错）

CONFIG_FILE = find_default_config()

def load_yaml_config(config_path=None):
    """
    从YAML文件加载配置
    
    Args:
        config_path: 配置文件路径，如果为None则使用 CONFIG_FILE
    """
    global CONFIG_FILE
    if config_path:
        CONFIG_FILE = Path(config_path)
    
    if not CONFIG_FILE.exists():
        # 提供友好的错误提示
        config_dir = Path(__file__).parent.parent / "config"
        available_configs = list(config_dir.glob("*.yaml")) if config_dir.exists() else []
        
        error_msg = f"配置文件不存在: {CONFIG_FILE}\n"
        if available_configs:
            error_msg += f"\n可用的配置文件:\n"
            for cfg in available_configs:
                error_msg += f"  - {cfg}\n"
            error_msg += f"\n使用方法: python src/engine.py --config_path {available_configs[0]}\n"
        else:
            error_msg += "\n请创建配置文件或使用 --config_path 参数指定配置文件路径"
        
        raise FileNotFoundError(error_msg)
    
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

# 加载配置
_config = load_yaml_config()

# ===== 基础路径配置 =====
PROJECT_ROOT = Path(_config['project_root'])
LOGS_DIR = PROJECT_ROOT / "logs"
PROJECT_ROOT.mkdir(exist_ok=True, parents=True)
# 确保目录存在
for dir_path in [LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)

# ===== 网络配置 =====
PROXY_CONFIG = {
    "enabled": _config['proxy']['enabled'],
    "url": _config['proxy']['url'],
    "timeout": _config['proxy']['timeout']
}

def get_proxy_config():
    """
    获取代理配置字典，用于requests库
    
    Returns:
        dict: 如果代理启用则返回代理配置，否则返回空字典
    """
    if PROXY_CONFIG["enabled"]:
        return {
            'http': PROXY_CONFIG["url"],
            'https': PROXY_CONFIG["url"]
        }
    return {}


# ----- Local LLM配置------
def _local_llm_config(config):
    qa = config.get("qa_generation", {})
    return {stage: qa.get(stage + "_llm", {}) for stage in ("description", "fuzzy")}


LLM_CONFIG = _local_llm_config(_config)


# ===== Wikidata配置 =====
WIKIDATA_CONFIG = {
    "endpoint_url": _config['wikidata']['endpoint_url'],
    "public_endpoint": _config['wikidata']['public_endpoint'],
    "timeout": _config['wikidata']['timeout'],
    "max_retries": _config['wikidata']['max_retries'],
    "retry_delay": _config['wikidata']['retry_delay'],
    "retry_backoff": _config['wikidata']['retry_backoff'],
    "user_agent": _config['wikidata']['user_agent'],
    "request_interval": _config['wikidata']['request_interval']
}

# ===== DAG构建配置 =====
DAG_CONFIG = {
    "min_chain_length": _config['dag']['min_chain_length'],
    "default_max_chain_length": _config['dag']['default_max_chain_length'],
    "expand_prob_max": _config['dag']['expand_prob_max'],
    "expand_prob_min": _config['dag']['expand_prob_min'],
    "max_nodes_with_distinguish_set": _config['dag']['max_nodes_with_distinguish_set'],
    "min_nodes_with_distinguish_set": _config['dag']['min_nodes_with_distinguish_set'],
    "min_distinguish_set_size": _config['dag']['min_distinguish_set_size'],
    "max_attempts_per_node": _config['dag']['max_attempts_per_node'],
    "max_attempts_dag_retries": _config['dag']['max_attempts_dag_retries'],
    "strict_mode": _config['dag']['strict_mode'],
    "search_strategy": _config['dag']['search_strategy'],
    "hybrid_bfs_limit": _config['dag']['hybrid_bfs_limit']
}

# ===== 并发配置 =====
CONCURRENCY_CONFIG = {
    "dag_generation_workers": _config['concurrency']['dag_generation_workers'],
    "wikipedia_workers": _config['concurrency']['wikipedia_workers'],
    "qa_generation_workers": _config['concurrency']['qa_generation_workers'],
    "sparql_semaphore_size": _config['concurrency']['sparql_semaphore_size'],
    "api_semaphore_size": _config['concurrency']['api_semaphore_size']
}

# ===== Gemini API配置 =====
GEMINI_CONFIG = {
    "api_key": _config['gemini']['api_key'],
    "url": _config['gemini']['url'],
    "temperature": _config['gemini']['temperature'],
    "max_tokens": _config['gemini']['max_tokens'],
    "max_retries": _config['gemini']['max_retries'],
    "retry_delay": _config['gemini']['retry_delay']
}

# ===== QA生成配置 =====
QA_GENERATION_CONFIG = {
    "description_use_gemini": _config['qa_generation']['description_use_gemini'],
    "fuzzy_use_gemini": _config['qa_generation']['fuzzy_use_gemini']
}

# ===== 日志配置 =====
LOG_CONFIG = {
    "level": _config['logging']['level'],
    "format": _config['logging']['format'],
    "dag_log_file": LOGS_DIR / "dag_generation.log",
    "wikipedia_log_file": LOGS_DIR / "wikipedia_fetch.log",
    "qa_log_file": LOGS_DIR / "qa_generation.log",
    "engine_log_file": LOGS_DIR / "engine.log",
    "max_file_size": _config['logging']['max_file_size'],
    "backup_count": _config['logging']['backup_count']
}

# ===== Wikipedia配置 =====
WIKIPEDIA_CONFIG = {
    "language": _config['wikipedia']['language'],
    "max_content_length": _config['wikipedia']['max_content_length'],
    "timeout": _config['wikipedia']['timeout'],
    "max_retries": _config['wikipedia']['max_retries'],
    "retry_delay": _config['wikipedia']['retry_delay'],
    "retry_backoff": _config['wikipedia']['retry_backoff'],
    "request_interval": _config['wikipedia']['request_interval'],
    "user_agent": _config['wikipedia']['user_agent']
}

# ===== 任务监控配置 =====
TASK_CONFIG = {
    "check_interval": _config['task']['check_interval'],
    "batch_size": _config['task']['batch_size'],
    "max_queue_size": _config['task']['max_queue_size'],
    "task_timeout": _config['task']['task_timeout'],
    "health_check_interval": _config['task']['health_check_interval']
}

# ===== 文件存储配置 =====
STORAGE_CONFIG = {
    # QA生成器兼容的目录结构
    "dag_storage_dir": PROJECT_ROOT / "dag",
    "wikipedia_storage_dir": PROJECT_ROOT / "wiki_pedia", 
    "item_description_dir": PROJECT_ROOT / "item_description",
    "base_query_dir": PROJECT_ROOT / "base_query",  # 基础问题（entity模糊化后）
    "fuzzy_query_dir": PROJECT_ROOT / "fuzzy_query",  # 最终模糊化问题
    "temp_dir": PROJECT_ROOT / "temp"
}

# ===== 质量控制配置 =====
QUALITY_CONFIG = {
    "min_question_length": _config['quality']['min_question_length'],
    "max_question_length": _config['quality']['max_question_length'],
    "min_chain_uniqueness": _config['quality']['min_chain_uniqueness'],
    "forbidden_relations": _config['quality']['forbidden_relations'],
    "high_risk_combinations": [tuple(combo) for combo in _config['quality']['high_risk_combinations']]
}

# ===== 示例实体 =====
SAMPLE_ENTITIES = _config['sample_entities']

# ===== 环境变量覆盖 =====
def load_env_overrides():
    """从环境变量加载配置覆盖（优先级高于YAML）"""
    
    # API Keys
    if gemini_url := os.getenv("GEMINI_ENDPOINT"):
        GEMINI_CONFIG["url"] = gemini_url
    if api_key := os.getenv("GEMINI_API_KEY"):
        GEMINI_CONFIG["api_key"] = api_key
    
    # 代理配置
    if proxy_url := os.getenv("PROXY_URL"):
        PROXY_CONFIG["url"] = proxy_url
    
    if proxy_enabled := os.getenv("PROXY_ENABLED"):
        PROXY_CONFIG["enabled"] = proxy_enabled.lower() in ('true', '1', 'yes')
    
    # Wikidata端点
    if endpoint := os.getenv("WIKIDATA_ENDPOINT"):
        WIKIDATA_CONFIG["endpoint_url"] = endpoint
    
    # 并发数
    if dag_workers := os.getenv("DAG_WORKERS"):
        CONCURRENCY_CONFIG["dag_generation_workers"] = int(dag_workers)
    
    if wiki_workers := os.getenv("WIKI_WORKERS"):
        CONCURRENCY_CONFIG["wikipedia_workers"] = int(wiki_workers)
    
    if qa_workers := os.getenv("QA_WORKERS"):
        CONCURRENCY_CONFIG["qa_generation_workers"] = int(qa_workers)
    
    # 日志级别
    if log_level := os.getenv("LOG_LEVEL"):
        LOG_CONFIG["level"] = log_level

# 启动时加载环境变量覆盖
load_env_overrides()

# ===== 配置验证 =====
def validate_config():
    """验证配置的完整性和正确性"""
    errors = []
    
    # 检查必要目录
    for name, path in [("LOGS_DIR", LOGS_DIR)]:
        if not path.exists():
            errors.append(f"{name} 目录不存在: {path}")
    
    # 检查API密钥
    if not GEMINI_CONFIG["api_key"]:
        errors.append("GEMINI_API_KEY 未设置")
    
    # 检查并发配置
    for worker_type, count in CONCURRENCY_CONFIG.items():
        if not isinstance(count, int) or count <= 0:
            errors.append(f"无效的并发配置 {worker_type}: {count}")
    
    if errors:
        raise ValueError(f"配置验证失败:\n" + "\n".join(f"  - {error}" for error in errors))
    
    return True

# ===== 配置信息打印 =====
def print_config_summary():
    """打印配置摘要"""
    print("🔧 系统配置摘要:")
    print(f"  📋 配置文件: {CONFIG_FILE}")
    print(f"  📂 项目根目录: {PROJECT_ROOT}")
    print(f"  📋 日志目录: {LOGS_DIR}")
    print(f"  🌐 Wikidata端点: {WIKIDATA_CONFIG['endpoint_url']}")
    print(f"  🔄 DAG并发数: {CONCURRENCY_CONFIG['dag_generation_workers']}")
    print(f"  📖 Wiki并发数: {CONCURRENCY_CONFIG['wikipedia_workers']}")
    print(f"  ❓ QA并发数: {CONCURRENCY_CONFIG['qa_generation_workers']}")
    print(f"  🎯 代理状态: {'启用' if PROXY_CONFIG['enabled'] else '禁用'}")
    print(f"  📊 搜索策略: {DAG_CONFIG['search_strategy']}")
    print(f"  📏 日志级别: {LOG_CONFIG['level']}")

# ===== 动态重新加载配置 =====
def reload_config(config_path):
    """
    重新加载配置文件
    
    Args:
        config_path: 新的配置文件路径
        
    Usage:
        # 在程序启动时，导入config后立即重新加载
        from src import config
        config.reload_config('/path/to/custom/config.yaml')
    """
    global _config, PROJECT_ROOT, LOGS_DIR
    global PROXY_CONFIG, WIKIDATA_CONFIG, DAG_CONFIG, CONCURRENCY_CONFIG
    global GEMINI_CONFIG, QA_GENERATION_CONFIG, LOG_CONFIG, WIKIPEDIA_CONFIG, TASK_CONFIG
    global STORAGE_CONFIG, QUALITY_CONFIG, SAMPLE_ENTITIES, CONFIG_FILE
    
    # 重新加载 YAML
    _config = load_yaml_config(config_path)
    
    # 重新设置基础路径
    PROJECT_ROOT = Path(_config['project_root'])
    LOGS_DIR = PROJECT_ROOT / "logs"
    PROJECT_ROOT.mkdir(exist_ok=True, parents=True)
    LOGS_DIR.mkdir(exist_ok=True)
    
    # 重新设置所有配置
    PROXY_CONFIG.update({
        "enabled": _config['proxy']['enabled'],
        "url": _config['proxy']['url'],
        "timeout": _config['proxy']['timeout']
    })
    
    WIKIDATA_CONFIG.update({
        "endpoint_url": _config['wikidata']['endpoint_url'],
        "public_endpoint": _config['wikidata']['public_endpoint'],
        "timeout": _config['wikidata']['timeout'],
        "max_retries": _config['wikidata']['max_retries'],
        "retry_delay": _config['wikidata']['retry_delay'],
        "retry_backoff": _config['wikidata']['retry_backoff'],
        "user_agent": _config['wikidata']['user_agent'],
        "request_interval": _config['wikidata']['request_interval']
    })
    
    DAG_CONFIG.update({
        "min_chain_length": _config['dag']['min_chain_length'],
        "default_max_chain_length": _config['dag']['default_max_chain_length'],
        "expand_prob_max": _config['dag']['expand_prob_max'],
        "expand_prob_min": _config['dag']['expand_prob_min'],
        "max_nodes_with_distinguish_set": _config['dag']['max_nodes_with_distinguish_set'],
        "min_nodes_with_distinguish_set": _config['dag']['min_nodes_with_distinguish_set'],
        "min_distinguish_set_size": _config['dag']['min_distinguish_set_size'],
        "max_attempts_per_node": _config['dag']['max_attempts_per_node'],
        "max_attempts_dag_retries": _config['dag']['max_attempts_dag_retries'],
        "strict_mode": _config['dag']['strict_mode'],
        "search_strategy": _config['dag']['search_strategy'],
        "hybrid_bfs_limit": _config['dag']['hybrid_bfs_limit']
    })
    
    CONCURRENCY_CONFIG.update({
        "dag_generation_workers": _config['concurrency']['dag_generation_workers'],
        "wikipedia_workers": _config['concurrency']['wikipedia_workers'],
        "qa_generation_workers": _config['concurrency']['qa_generation_workers'],
        "sparql_semaphore_size": _config['concurrency']['sparql_semaphore_size'],
        "api_semaphore_size": _config['concurrency']['api_semaphore_size']
    })
    
    GEMINI_CONFIG.update({
        "api_key": _config['gemini']['api_key'],
        "url": _config['gemini']['url'],
        "temperature": _config['gemini']['temperature'],
        "max_tokens": _config['gemini']['max_tokens'],
        "max_retries": _config['gemini']['max_retries'],
        "retry_delay": _config['gemini']['retry_delay']
    })
    
    LLM_CONFIG.update(_local_llm_config(_config))
    QA_GENERATION_CONFIG.update({
        "description_use_gemini": _config['qa_generation']['description_use_gemini'],
        "fuzzy_use_gemini": _config['qa_generation']['fuzzy_use_gemini']
    })
    
    LOG_CONFIG.update({
        "level": _config['logging']['level'],
        "format": _config['logging']['format'],
        "dag_log_file": LOGS_DIR / "dag_generation.log",
        "wikipedia_log_file": LOGS_DIR / "wikipedia_fetch.log",
        "qa_log_file": LOGS_DIR / "qa_generation.log",
        "engine_log_file": LOGS_DIR / "engine.log",
        "max_file_size": _config['logging']['max_file_size'],
        "backup_count": _config['logging']['backup_count']
    })
    
    WIKIPEDIA_CONFIG.update({
        "language": _config['wikipedia']['language'],
        "max_content_length": _config['wikipedia']['max_content_length'],
        "timeout": _config['wikipedia']['timeout'],
        "max_retries": _config['wikipedia']['max_retries'],
        "retry_delay": _config['wikipedia']['retry_delay'],
        "retry_backoff": _config['wikipedia']['retry_backoff'],
        "request_interval": _config['wikipedia']['request_interval'],
        "user_agent": _config['wikipedia']['user_agent']
    })
    
    TASK_CONFIG.update({
        "check_interval": _config['task']['check_interval'],
        "batch_size": _config['task']['batch_size'],
        "max_queue_size": _config['task']['max_queue_size'],
        "task_timeout": _config['task']['task_timeout'],
        "health_check_interval": _config['task']['health_check_interval']
    })
    
    STORAGE_CONFIG.update({
        "dag_storage_dir": PROJECT_ROOT / "dag",
        "wikipedia_storage_dir": PROJECT_ROOT / "wiki_pedia",
        "item_description_dir": PROJECT_ROOT / "item_description",
        "base_query_dir": PROJECT_ROOT / "base_query",
        "fuzzy_query_dir": PROJECT_ROOT / "fuzzy_query",
        "temp_dir": PROJECT_ROOT / "temp"
    })
    
    QUALITY_CONFIG.update({
        "min_question_length": _config['quality']['min_question_length'],
        "max_question_length": _config['quality']['max_question_length'],
        "min_chain_uniqueness": _config['quality']['min_chain_uniqueness'],
        "forbidden_relations": _config['quality']['forbidden_relations'],
        "high_risk_combinations": [tuple(combo) for combo in _config['quality']['high_risk_combinations']]
    })
    
    SAMPLE_ENTITIES = _config['sample_entities']
    
    # 重新应用环境变量覆盖
    load_env_overrides()
    
    print(f"✅ 配置已从 {CONFIG_FILE} 重新加载")

if __name__ == "__main__":
    validate_config()
    print_config_summary()
