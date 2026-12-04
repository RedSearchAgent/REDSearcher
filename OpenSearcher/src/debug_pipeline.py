#!/usr/bin/env python3
"""
多跳QA生成流水线调试脚本

此脚本将原始引擎拆分为独立的调试函数，方便逐步调试每个阶段：
1. debug_generate_dag - 生成DAG
2. debug_fetch_wikipedia - 获取Wikipedia内容
3. debug_generate_qa - 生成QA对

每个函数都可以单独运行，假设前序步骤已经完成。
"""

import argparse
import json
import shutil
import sys
import os
import time
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Union
from dotenv import load_dotenv

# 添加项目路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ===== 早期配置加载 =====
def _parse_config_args():
    """早期解析：只获取 config_path 参数"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config_path", "-c", type=str, default=None)
    args, _ = parser.parse_known_args()
    return args.config_path

def _load_dotenv_from_config(config_path: Optional[str] = None):
    """从配置文件加载 .env 路径并加载环境变量"""
    dot_env_path = None
    
    # 如果指定了配置文件，尝试读取其中的 dot_env 配置
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                dot_env_path = config.get('dot_env')
        except Exception as e:
            print(f"警告: 无法从配置文件读取 dot_env: {e}")
    
    # 加载 .env 文件
    if dot_env_path:
        # 使用配置文件中指定的路径
        if os.path.exists(dot_env_path):
            load_dotenv(dot_env_path)
            print(f"✅ 已加载环境变量: {dot_env_path}")
        else:
            print(f"⚠️  指定的 .env 文件不存在: {dot_env_path}，使用默认路径")
            load_dotenv()  # 回退到默认
    else:
        # 默认加载根目录的 .env
        load_dotenv()

config_path = _parse_config_args()
if config_path:
    os.environ['CONFIG_PATH'] = config_path

# 加载环境变量
_load_dotenv_from_config(config_path)

from config import (
    DAG_CONFIG, STORAGE_CONFIG, validate_config, print_config_summary
)
from utils.logger import get_engine_logger

# 条件导入 - 处理缺失依赖
try:
    from wikipedia_fetcher import get_wikipedia_fetcher
    WIKIPEDIA_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  Wikipedia fetcher不可用: {e}")
    WIKIPEDIA_AVAILABLE = False

try:
    from graph_builder import build_reasoning_dag_with_retries
    DAG_BUILDER_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  DAG builder不可用: {e}")
    DAG_BUILDER_AVAILABLE = False

try:
    from qa_generate import MultiHopQuestionGenerator
    QA_GENERATOR_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  QA generator不可用: {e}")
    QA_GENERATOR_AVAILABLE = False


class DebugPipeline:
    """调试流水线类"""
    
    def __init__(self):
        # 验证配置
        validate_config()
        
        # 日志器
        self.logger = get_engine_logger()

        # 存储目录
        self.dag_dir = './data/debug/dag'
        self.wikipedia_dir = './data/debug/wiki_pedia'
        self.item_description_dir = './data/debug/item_description'
        self.base_query_dir = './data/debug/base_query'
        self.fuzzy_query_dir = './data/debug/fuzzy_query'

        # 确保目录存在
        for dir_path in [self.dag_dir, self.wikipedia_dir, self.item_description_dir, 
                         self.base_query_dir, self.fuzzy_query_dir]:
            # 如果是字符串路径，先转为Path对象
            if isinstance(dir_path, str):
                dir_path = Path(dir_path)
            dir_path.mkdir(exist_ok=True, parents=True)
        
        # 组件 - 条件初始化
        self.wikipedia_fetcher = None
        self.qa_generator = None
        
        if WIKIPEDIA_AVAILABLE:
            self.wikipedia_fetcher = get_wikipedia_fetcher()
        
        if QA_GENERATOR_AVAILABLE:
            self.qa_generator = MultiHopQuestionGenerator()
        
        self.logger.info("🔧 调试流水线初始化完成")
    
    # ===== 工具函数 =====
    
    def load_qids_from_jsonl(self, file_path: str) -> Dict[str, str]:
        """从JSONL文件加载QID和标签字典"""
        qid_label_map = {}
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"JSONL文件不存在: {file_path}")
        
        self.logger.info(f"📖 加载QID文件: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    data = json.loads(line)
                    if 'qid' in data:
                        qid = data['qid']
                        label = data.get('label', qid)
                        qid_label_map[qid] = label
                    else:
                        self.logger.warning(f"第{line_no}行缺少qid字段: {line}")
                except json.JSONDecodeError as e:
                    self.logger.error(f"第{line_no}行JSON解析失败: {e}")
        
        self.logger.info(f"✅ 成功加载 {len(qid_label_map)} 个QID和标签")
        return qid_label_map
    
    def check_existing_files(self, qid: str) -> Dict[str, bool]:
        """检查某个QID的各阶段文件是否存在"""
        return {
            'dag': Path(self.dag_dir, f"{qid}.json").exists(),
            'wikipedia': len(list(Path(self.wikipedia_dir).glob(f"*{qid}*"))) > 0,
            'item_description': Path(self.item_description_dir, f"{qid}.json").exists(),
            'base_query': Path(self.base_query_dir, f"{qid}.json").exists(),
            'fuzzy_query': Path(self.fuzzy_query_dir, f"{qid}.json").exists()
        }
    
    def list_files_by_stage(self, stage: str) -> List[Path]:
        """列出某个阶段的所有文件"""
        stage_dirs = {
            'dag': Path(self.dag_dir),
            'wikipedia': Path(self.wikipedia_dir),
            'item_description': Path(self.item_description_dir),
            'base_query': Path(self.base_query_dir),
            'fuzzy_query': Path(self.fuzzy_query_dir)
        }
        
        if stage not in stage_dirs:
            raise ValueError(f"未知阶段: {stage}，支持的阶段: {list(stage_dirs.keys())}")
        
        return list(stage_dirs[stage].glob("*.json"))
    
    def get_processing_stats(self, qids: List[str]) -> Dict:
        """获取处理统计信息"""
        stats = {
            'total': len(qids),
            'dag_exists': 0,
            'wikipedia_exists': 0,
            'item_description_exists': 0,
            'base_query_exists': 0,
            'fuzzy_query_exists': 0,
            'completed_pipeline': 0
        }
        
        for qid in qids:
            file_status = self.check_existing_files(qid)
            if file_status['dag']:
                stats['dag_exists'] += 1
            if file_status['wikipedia']:
                stats['wikipedia_exists'] += 1
            if file_status['item_description']:
                stats['item_description_exists'] += 1
            if file_status['base_query']:
                stats['base_query_exists'] += 1
            if file_status['fuzzy_query']:
                stats['fuzzy_query_exists'] += 1
            if all(file_status.values()):
                stats['completed_pipeline'] += 1
        
        return stats
    
    # ===== 调试函数 =====
    
    def debug_generate_dag(self, qids: Union[str, List[str]], labels: Optional[Union[str, Dict[str, str]]] = None,
                          force_regenerate: bool = False, max_chain_length: Optional[int] = None) -> Dict[str, bool]:
        """
        调试DAG生成阶段
        
        Args:
            qids: 单个QID字符串或QID列表
            labels: 对应的标签（字符串或字典）
            force_regenerate: 是否强制重新生成（跳过已存在的文件）
            max_chain_length: 覆盖默认的最大链长度
            
        Returns:
            Dict[str, bool]: QID到成功状态的映射
        """
        if not DAG_BUILDER_AVAILABLE:
            self.logger.error("❌ DAG builder不可用，无法生成DAG")
            return {qid: False for qid in (qids if isinstance(qids, list) else [qids])}
        # 标准化输入
        if isinstance(qids, str):
            qids = [qids]
            if isinstance(labels, str):
                labels = {qids[0]: labels}
            elif labels is None:
                labels = {qids[0]: qids[0]}
        
        if labels is None:
            labels = {qid: qid for qid in qids}
        elif isinstance(labels, str):
            labels = {qid: labels for qid in qids}
        
        self.logger.info(f"🎯 开始DAG生成调试，处理 {len(qids)} 个QID")
        
        results = {}
        chain_length = max_chain_length or DAG_CONFIG["default_max_chain_length"]
        
        for qid in qids:
            label = labels.get(qid, qid)
            dag_file = Path(self.dag_dir, f"{qid}.json")
            
            # 检查是否已存在
            if dag_file.exists() and not force_regenerate:
                self.logger.info(f"⏭️  {qid} DAG已存在，跳过")
                results[qid] = True
                continue
            
            self.logger.info(f"🔧 生成DAG: {qid} ({label})")
            start_time = time.time()
            
            try:
                result = build_reasoning_dag_with_retries(
                    seed_entity=qid,
                    seed_label=label,
                    min_chain_length=DAG_CONFIG["min_chain_length"],
                    max_chain_length=chain_length,
                    expand_prob_max=DAG_CONFIG["expand_prob_max"],
                    expand_prob_min=DAG_CONFIG["expand_prob_min"],
                    max_nodes_with_distinguish_set=DAG_CONFIG["max_nodes_with_distinguish_set"],
                    min_nodes_with_distinguish_set=DAG_CONFIG["min_nodes_with_distinguish_set"],
                    min_distinguish_set_size=DAG_CONFIG["min_distinguish_set_size"],
                    max_attempts_per_node=4,
                    max_attempts_dag_retries=2
                )
                
                if result.success:
                    result.save_dag_to_file(str(dag_file))
                    duration = time.time() - start_time
                    self.logger.info(f"✅ {qid} DAG生成成功 ({duration:.2f}s，链长度: {result.max_chain_length})")
                    results[qid] = True
                else:
                    self.logger.error(f"❌ {qid} DAG生成失败: {result.error_msg}")
                    results[qid] = False
                    
            except Exception as e:
                self.logger.error(f"💥 {qid} DAG生成异常: {e}")
                results[qid] = False
        
        # 打印统计信息
        success_count = sum(1 for success in results.values() if success)
        self.logger.info(f"📊 DAG生成完成: {success_count}/{len(qids)} 成功")
        
        return results
    
    def debug_fetch_wikipedia(self, qids: Union[str, List[str]], force_refetch: bool = False) -> Dict[str, bool]:
        """
        调试Wikipedia获取阶段
        
        Args:
            qids: 单个QID字符串或QID列表
            force_refetch: 是否强制重新获取
            
        Returns:
            Dict[str, bool]: QID到成功状态的映射
        """
        if not WIKIPEDIA_AVAILABLE or self.wikipedia_fetcher is None:
            self.logger.error("❌ Wikipedia fetcher不可用，无法获取Wikipedia内容")
            return {qid: False for qid in (qids if isinstance(qids, list) else [qids])}
        # 标准化输入
        if isinstance(qids, str):
            qids = [qids]
        
        self.logger.info(f"📖 开始Wikipedia获取调试，处理 {len(qids)} 个QID")
        
        results = {}
        
        for qid in qids:
            dag_file = Path(self.dag_dir, f"{qid}.json")
            
            # 检查依赖
            if not dag_file.exists():
                self.logger.error(f"❌ {qid} DAG文件不存在，请先运行DAG生成")
                results[qid] = False
                continue
            
            self.logger.info(f"📝 获取Wikipedia: {qid}")
            start_time = time.time()
            
            try:
                # 使用Wikipedia获取器 - 内部已处理文件存在检查和跳过逻辑
                fetch_results = self.wikipedia_fetcher.fetch_wikipedia_for_dag_files_local(
                    [str(dag_file)], 
                    str(self.wikipedia_dir)
                )
                
                success_count = sum(1 for success in fetch_results.values() if success)
                total_count = len(fetch_results)
                
                if total_count == 0:
                    self.logger.info(f"ℹ️  {qid} 所有实体的Wikipedia文件都已存在或没有需要获取的实体")
                    results[qid] = True
                else:
                    success_rate = success_count / total_count
                    duration = time.time() - start_time
                    
                    if success_rate > 0.5:  # 成功率超过50%
                        self.logger.info(f"✅ {qid} Wikipedia获取成功 ({duration:.2f}s，{success_count}/{total_count} 成功)")
                        results[qid] = True
                    else:
                        self.logger.error(f"❌ {qid} Wikipedia获取失败，成功率过低: {success_rate:.1%}")
                        results[qid] = False
                        
            except Exception as e:
                self.logger.error(f"💥 {qid} Wikipedia获取异常: {e}")
                results[qid] = False
        
        # 打印统计信息
        success_count = sum(1 for success in results.values() if success)
        self.logger.info(f"📊 Wikipedia获取完成: {success_count}/{len(qids)} 成功")
        
        return results
    
    def debug_generate_qa(self, qids: Union[str, List[str]], force_regenerate: bool = False) -> Dict[str, bool]:
        """
        调试QA生成阶段（三阶段：item_description + base_query + fuzzy_query）
        
        Args:
            qids: 单个QID字符串或QID列表
            force_regenerate: 是否强制重新生成
            
        Returns:
            Dict[str, bool]: QID到成功状态的映射
        """
        if not QA_GENERATOR_AVAILABLE or self.qa_generator is None:
            self.logger.error("❌ QA generator不可用，无法生成QA")
            return {qid: False for qid in (qids if isinstance(qids, list) else [qids])}
        # 标准化输入
        if isinstance(qids, str):
            qids = [qids]
        
        self.logger.info(f"❓ 开始QA生成调试（三阶段流程），处理 {len(qids)} 个QID")
        
        results = {}
        
        for qid in qids:
            dag_file = Path(self.dag_dir, f"{qid}.json")
            base_query_file = Path(self.base_query_dir, f"{qid}.json")
            fuzzy_query_file = Path(self.fuzzy_query_dir, f"{qid}.json")
            
            # 检查依赖
            if not dag_file.exists():
                self.logger.error(f"❌ {qid} DAG文件不存在，请先运行DAG生成")
                results[qid] = False
                continue
            
            # 检查是否已存在（检查最终输出fuzzy_query）
            if fuzzy_query_file.exists() and not force_regenerate:
                self.logger.info(f"⏭️  {qid} Fuzzy query已存在，跳过")
                results[qid] = True
                continue
            
            self.logger.info(f"🧠 生成QA（三阶段）: {qid}")
            self.logger.info(f"   - 阶段1: Item descriptions")
            self.logger.info(f"   - 阶段2: Base query (entity模糊化)")
            self.logger.info(f"   - 阶段3: Fuzzy query (问题模糊化)")
            start_time = time.time()
            
            try:
                # 使用QA生成器（会运行完整的三阶段流程）
                success = self.qa_generator.process_single_dag(str(dag_file))
                duration = time.time() - start_time
                
                # 检查所有输出文件
                base_exists = base_query_file.exists()
                fuzzy_exists = fuzzy_query_file.exists()
                
                if success and base_exists and fuzzy_exists:
                    self.logger.info(f"✅ {qid} QA生成成功 ({duration:.2f}s)")
                    self.logger.info(f"   ✅ Base query: {base_query_file}")
                    self.logger.info(f"   ✅ Fuzzy query: {fuzzy_query_file}")
                    results[qid] = True
                else:
                    error_parts = []
                    if not base_exists:
                        error_parts.append("Base query未生成")
                    if not fuzzy_exists:
                        error_parts.append("Fuzzy query未生成")
                    if not success:
                        error_parts.append("QA生成器返回失败")
                    
                    error_msg = ", ".join(error_parts)
                    self.logger.error(f"❌ {qid} QA生成失败: {error_msg}")
                    results[qid] = False
                    
            except Exception as e:
                self.logger.error(f"💥 {qid} QA生成异常: {e}")
                import traceback
                traceback.print_exc()
                results[qid] = False
        
        # 打印统计信息
        success_count = sum(1 for success in results.values() if success)
        self.logger.info(f"📊 QA生成完成: {success_count}/{len(qids)} 成功")
        
        return results
    
    # ===== 综合调试函数 =====
    
    def debug_full_pipeline(self, qids: Union[str, List[str]], labels: Optional[Union[str, Dict[str, str]]] = None,
                           force_all: bool = False, skip_existing: bool = True) -> Dict[str, Dict[str, bool]]:
        """
        调试完整流水线
        
        Args:
            qids: 单个QID字符串或QID列表
            labels: 对应的标签
            force_all: 是否强制重新生成所有阶段
            skip_existing: 是否跳过已完成的QID
            
        Returns:
            Dict[str, Dict[str, bool]]: 每个QID每个阶段的成功状态
        """
        if isinstance(qids, str):
            qids = [qids]
        
        self.logger.info(f"🚀 开始完整流水线调试，处理 {len(qids)} 个QID")
        
        # 过滤已完成的QID
        if skip_existing and not force_all:
            remaining_qids = []
            for qid in qids:
                file_status = self.check_existing_files(qid)
                if not all(file_status.values()):
                    remaining_qids.append(qid)
                else:
                    self.logger.info(f"⏭️  {qid} 已完成所有阶段，跳过")
            qids = remaining_qids
        
        if not qids:
            self.logger.info("✅ 所有QID已完成，无需处理")
            return {}
        
        results = {}
        
        # 阶段1: DAG生成
        self.logger.info(f"\n{'='*60}")
        self.logger.info("🎯 阶段1: DAG生成")
        dag_results = self.debug_generate_dag(qids, labels, force_regenerate=force_all)
        
        # 阶段2: Wikipedia获取
        self.logger.info(f"\n{'='*60}")
        self.logger.info("📖 阶段2: Wikipedia获取")
        successful_dag_qids = [qid for qid, success in dag_results.items() if success]
        wiki_results = self.debug_fetch_wikipedia(successful_dag_qids, force_refetch=force_all)
        
        # 阶段3: QA生成
        self.logger.info(f"\n{'='*60}")
        self.logger.info("❓ 阶段3: QA生成")
        successful_wiki_qids = [qid for qid, success in wiki_results.items() if success]
        qa_results = self.debug_generate_qa(successful_wiki_qids, force_regenerate=force_all)
        
        # 整合结果
        for qid in qids:
            results[qid] = {
                'dag': dag_results.get(qid, False),
                'wikipedia': wiki_results.get(qid, False),
                'qa': qa_results.get(qid, False)
            }
        
        # 打印最终统计
        self.logger.info(f"\n{'='*60}")
        self.logger.info("📊 完整流水线统计:")
        completed_count = sum(1 for r in results.values() if all(r.values()))
        self.logger.info(f"  完成流水线: {completed_count}/{len(qids)}")
        self.logger.info(f"  DAG成功: {sum(1 for r in results.values() if r['dag'])}/{len(qids)}")
        self.logger.info(f"  Wikipedia成功: {sum(1 for r in results.values() if r['wikipedia'])}/{len(qids)}")
        self.logger.info(f"  QA成功: {sum(1 for r in results.values() if r['qa'])}/{len(qids)}")
        
        return results


def main():
    """主函数 - 命令行接口"""
    parser = argparse.ArgumentParser(description="多跳QA生成流水线调试工具")
    
    # 输入文件
    parser.add_argument("--input", "-i", type=str, 
                       default='./data/seed_test.jsonl',
                       help="输入JSONL文件路径")
    
    # 单个QID调试
    parser.add_argument("--qid", type=str, default='Q937', help="调试单个QID")
    parser.add_argument("--label", type=str, default='Einstein', help="单个QID的标签")
    # add debug mode
    parser.add_argument("--debug", default=False, help="调试模式")
    
    # 阶段选择
    parser.add_argument("--stage", default='qa', help="要调试的阶段")
    
    # 控制选项
    parser.add_argument("--force", action='store_true', help="强制重新生成")
    parser.add_argument("--max-chain-length", type=int, default=10, help="覆盖默认最大链长度")
    parser.add_argument("--limit", type=int, default=10, help="限制处理的QID数量")
    
    # 信息查看
    parser.add_argument("--stats", default=True,  help="显示处理统计信息")
    parser.add_argument("--list-files", default='dag',
                       help="列出某个阶段的所有文件")
    
    args = parser.parse_args()
    
    # 打印配置
    print_config_summary()
    
    # 初始化调试器
    pipeline = DebugPipeline()
    
    try:        
        # 确定要处理的QID
        if args.qid and args.debug:
            qids = [args.qid]
            labels = {args.qid: args.label or args.qid}
        else:
            qid_label_map = pipeline.load_qids_from_jsonl(args.input)
            qids = list(qid_label_map.keys())
            labels = qid_label_map
            
            if args.limit:
                qids = qids[:args.limit]
                labels = {qid: labels[qid] for qid in qids}
        
        # 显示统计信息
        if args.stats:
            stats = pipeline.get_processing_stats(qids)
            print(f"\n📊 处理统计信息:")
            print(f"  总QID数: {stats['total']}")
            print(f"  DAG已存在: {stats['dag_exists']} ({stats['dag_exists']/stats['total']*100:.1f}%)")
            print(f"  Wikipedia已存在: {stats['wikipedia_exists']} ({stats['wikipedia_exists']/stats['total']*100:.1f}%)")
            print(f"  描述已存在: {stats['item_description_exists']} ({stats['item_description_exists']/stats['total']*100:.1f}%)")
            print(f"  Base query已存在: {stats['base_query_exists']} ({stats['base_query_exists']/stats['total']*100:.1f}%)")
            print(f"  Fuzzy query已存在: {stats['fuzzy_query_exists']} ({stats['fuzzy_query_exists']/stats['total']*100:.1f}%)")
            print(f"  完整流水线: {stats['completed_pipeline']} ({stats['completed_pipeline']/stats['total']*100:.1f}%)")
            
            if args.stage == 'stats':
                return
        
        print(f"\n🚀 开始调试 {args.stage} 阶段，处理 {len(qids)} 个QID")
        
        # 根据阶段执行相应的调试函数
        if args.stage == 'dag':
            results = pipeline.debug_generate_dag(
                qids, labels, 
                force_regenerate=args.force,
                max_chain_length=args.max_chain_length
            )
        elif args.stage == 'wikipedia':
            results = pipeline.debug_fetch_wikipedia(qids, force_refetch=args.force)
        elif args.stage == 'qa':
            results = pipeline.debug_generate_qa(qids, force_regenerate=args.force)
        elif args.stage == 'full':
            results = pipeline.debug_full_pipeline(qids, labels, force_all=args.force)
        
        print(f"\n✅ 调试完成!")
        
    except KeyboardInterrupt:
        print(f"\n🛑 用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
