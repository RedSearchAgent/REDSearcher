#!/usr/bin/env python3
"""
多跳QA生成引擎 - 多进程版本

使用进程池替代线程池，充分利用多核CPU
"""

import argparse
import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Optional, Set
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Queue, Manager
from dotenv import load_dotenv
import signal
import yaml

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

import config
from config import (
    DAG_CONFIG, CONCURRENCY_CONFIG, TASK_CONFIG, STORAGE_CONFIG,
    validate_config, print_config_summary
)
from utils.logger import get_engine_logger
from wikipedia_fetcher import get_wikipedia_fetcher
from graph_builder import build_reasoning_dag_with_retries
from qa_generate import MultiHopQuestionGenerator


@dataclass
class TaskResult:
    """任务结果"""
    task_id: str
    stage: str
    success: bool
    data: Optional[Dict] = None
    error: Optional[str] = None
    duration_ms: float = 0.0


# ===== 模块级函数（用于进程池） =====

def _generate_single_dag_worker(qid: str, label: str, dag_dir: Path) -> TaskResult:
    """生成单个DAG（进程池worker函数）"""
    start_time = time.time()
    try:
        dag_file = dag_dir / f"{qid}.json"
        if dag_file.exists():
            return TaskResult(qid, 'dag', True, {'cached': True}, duration_ms=(time.time() - start_time) * 1000)
        
        result = build_reasoning_dag_with_retries(
            seed_entity=qid,
            seed_label=label,
            min_chain_length=DAG_CONFIG["min_chain_length"],
            max_chain_length=DAG_CONFIG["default_max_chain_length"],
            expand_prob_max=DAG_CONFIG["expand_prob_max"],
            expand_prob_min=DAG_CONFIG["expand_prob_min"],
            max_nodes_with_distinguish_set=DAG_CONFIG["max_nodes_with_distinguish_set"],
            min_nodes_with_distinguish_set=DAG_CONFIG["min_nodes_with_distinguish_set"],
            min_distinguish_set_size=DAG_CONFIG["min_distinguish_set_size"],
            max_attempts_per_node=DAG_CONFIG["max_attempts_per_node"],
            max_attempts_dag_retries=DAG_CONFIG["max_attempts_dag_retries"],
            strict_mode=DAG_CONFIG.get("strict_mode", True),
            search_strategy=DAG_CONFIG.get("search_strategy", "dfs"),
            hybrid_bfs_limit=DAG_CONFIG.get("hybrid_bfs_limit", 1)
        )
        
        if result.success:
            result.save_dag_to_file(str(dag_file))
            return TaskResult(
                qid, 'dag', True, 
                {'dag_file': str(dag_file), 'chain_length': result.max_chain_length},
                duration_ms=(time.time() - start_time) * 1000
            )
        else:
            return TaskResult(qid, 'dag', False, error=result.error_msg)
            
    except Exception as e:
        return TaskResult(qid, 'dag', False, error=str(e))


def _fetch_wikipedia_worker(qid: str, dag_dir: Path, wikipedia_dir: Path) -> TaskResult:
    """为DAG获取Wikipedia内容（进程池worker函数）"""
    start_time = time.time()
    
    try:
        dag_file = dag_dir / f"{qid}.json"
        if not dag_file.exists():
            return TaskResult(qid, 'wikipedia', False, error="DAG文件不存在")
        
        wikipedia_fetcher = get_wikipedia_fetcher()
        wikipedia_output_dir = str(wikipedia_dir)
        results = wikipedia_fetcher.fetch_wikipedia_for_dag_files_local(
            [str(dag_file)], 
            wikipedia_output_dir
        )
        
        success_count = sum(1 for success in results.values() if success)
        total_count = len(results)
        
        if total_count == 0:
            return TaskResult(qid, 'wikipedia', True, {'message': 'no entities to fetch'})
        
        overall_success = success_count / total_count > 0.5
        
        return TaskResult(
            qid, 'wikipedia', overall_success,
            {
                'success_count': success_count,
                'total_count': total_count,
                'success_rate': success_count / total_count * 100
            },
            duration_ms=(time.time() - start_time) * 1000
        )
        
    except Exception as e:
        return TaskResult(qid, 'wikipedia', False, error=str(e))


def _generate_qa_worker(qid: str, dag_dir: Path, fuzzy_query_dir: Path) -> TaskResult:
    """为DAG生成QA对（进程池worker函数）- 完整的三阶段流程"""
    start_time = time.time()
    
    try:
        # 检查fuzzy query是否已存在（最终输出）
        fuzzy_query_file = fuzzy_query_dir / f"{qid}.json"
        if fuzzy_query_file.exists():
            skip_completed = TASK_CONFIG.get("skip_completed", True)
            if skip_completed:
                return TaskResult(
                    qid, 'qa', True, 
                    {'cached': True, 'qa_file': str(fuzzy_query_file)}, 
                    duration_ms=(time.time() - start_time) * 1000
                )
        
        dag_file = dag_dir / f"{qid}.json"
        if not dag_file.exists():
            return TaskResult(qid, 'qa', False, error="DAG文件不存在")
        
        qa_generator = MultiHopQuestionGenerator()
        success = qa_generator.process_single_dag(str(dag_file))
        
        if success:
            # 检查最终输出文件（fuzzy_query）是否生成
            if fuzzy_query_file.exists():
                return TaskResult(
                    qid, 'qa', True,
                    {'qa_file': str(fuzzy_query_file)},
                    duration_ms=(time.time() - start_time) * 1000
                )
            else:
                return TaskResult(qid, 'qa', False, error=f"Fuzzy query文件未生成，期望路径: {fuzzy_query_file}")
        else:
            return TaskResult(qid, 'qa', False, error="QA生成失败")
            
    except Exception as e:
        return TaskResult(qid, 'qa', False, error=str(e))


class MultiHopQAEngineMP:
    """多跳QA生成引擎 - 多进程版本"""
    
    def __init__(self):
        validate_config()
        
        self.logger = get_engine_logger()
        
        self.dag_dir = STORAGE_CONFIG["dag_storage_dir"]
        self.wikipedia_dir = STORAGE_CONFIG["wikipedia_storage_dir"]
        self.item_description_dir = STORAGE_CONFIG["item_description_dir"]
        self.base_query_dir = STORAGE_CONFIG["base_query_dir"]
        self.fuzzy_query_dir = STORAGE_CONFIG["fuzzy_query_dir"]
        
        for dir_path in [self.dag_dir, self.wikipedia_dir, self.item_description_dir, 
                         self.base_query_dir, self.fuzzy_query_dir]:
            dir_path.mkdir(exist_ok=True, parents=True)
        
        self.wikipedia_fetcher = get_wikipedia_fetcher()
        self.running = False
        
        self.manager = Manager()
        self.stats = self.manager.dict({
            'total_qids': 0,
            'dag_success': 0,
            'dag_failed': 0,
            'wikipedia_success': 0,
            'wikipedia_failed': 0,
            'qa_success': 0,
            'qa_failed': 0,
            'start_time': 0.0
        })
        
        self.logger.info("🚀 多跳QA生成引擎（多进程版）初始化完成")
    
    def load_qids_from_jsonl(self, file_path: str) -> Dict[str, str]:
        """从JSONL文件加载QID和标签字典"""
        qid_label_map = {}
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"JSONL文件不存在: {file_path}")
        
        self.logger.info(f"📖 开始加载QID文件: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                        if 'qid' in data:
                            qid = data['qid']
                            if 'label' in data:
                                label = data['label']
                            elif "wikipedia_title" in data:
                                label = data['wikipedia_title']
                            else:
                                label = qid
                            qid_label_map[qid] = label
                        else:
                            self.logger.warning(f"第{line_no}行缺少qid字段: {line}")
                    except json.JSONDecodeError as e:
                        self.logger.error(f"第{line_no}行JSON解析失败: {e}")
            
            self.logger.info(f"✅ 成功加载 {len(qid_label_map)} 个QID和标签")
            return qid_label_map
            
        except Exception as e:
            self.logger.error(f"❌ 加载QID文件失败: {e}")
            raise
    
    def _filter_existing_dags(self, qid_label_map: Dict[str, str]) -> Dict[str, str]:
        """过滤已存在DAG的 QID（提前扫描dag目录）"""
        original_count = len(qid_label_map)
        
        self.logger.info(f"🔍 扫描 dag 目录以获取已存在的 DAG...")
        start_time = time.time()
        
        # 快速扫描目录，获取所有已存在的 DAG
        existing_dag_qids = set()
        try:
            for filename in os.listdir(self.dag_dir):
                if filename.endswith('.json'):
                    qid = filename[:-5]  # 去掉 .json 后缀
                    existing_dag_qids.add(qid)
        except FileNotFoundError:
            self.logger.warning(f"dag 目录不存在: {self.dag_dir}")
        
        scan_time = time.time() - start_time
        self.logger.info(f"✅ 目录扫描完成，耗时 {scan_time:.1f} 秒，找到 {len(existing_dag_qids)} 个已存在的 DAG")
        
        # 快速过滤（集合查找是 O(1)）
        self.logger.info(f"🔍 开始过滤 {original_count} 个 QID...")
        filter_start = time.time()
        
        filtered_map = {}
        skipped_qids = []
        
        for qid, label in qid_label_map.items():
            if qid in existing_dag_qids:
                skipped_qids.append(qid)
            else:
                filtered_map[qid] = label
        
        filter_time = time.time() - filter_start
        skipped_count = len(skipped_qids)
        remaining_count = len(filtered_map)
        total_time = time.time() - start_time
        
        self.logger.info(f"✅ 过滤完成，耗时 {filter_time:.1f} 秒（总耗时 {total_time:.1f} 秒）")
        
        if skipped_count > 0:
            self.logger.info(f"📊 DAG过滤结果: 总计 {original_count} 个 QID，跳过 {skipped_count} 个已有DAG，剩余 {remaining_count} 个待处理")
            if skipped_count <= 10:
                self.logger.info(f"   跳过的 QID: {', '.join(skipped_qids[:10])}")
            else:
                self.logger.info(f"   跳过的 QID (前10个): {', '.join(skipped_qids[:10])}...")
        else:
            self.logger.info(f"📊 所有 {original_count} 个 QID 都需要生成 DAG")
        
        return filtered_map
    
    def _filter_completed_qids(self, qid_label_map: Dict[str, str]) -> Dict[str, str]:
        """过滤已完成的 QID（优化版：先扫描目录）- 检查fuzzy_query目录"""
        skip_completed = TASK_CONFIG.get("skip_completed", True)
        
        if not skip_completed:
            self.logger.info("⚠️  跳过已完成数据功能已禁用，将重新处理所有 QID")
            return qid_label_map
        
        original_count = len(qid_label_map)
        
        self.logger.info(f"🔍 扫描 fuzzy_query 目录以获取已完成的 QID...")
        start_time = time.time()
        
        # 快速扫描目录，获取所有已完成的 QID（检查fuzzy_query作为最终输出）
        completed_qids = set()
        try:
            for filename in os.listdir(self.fuzzy_query_dir):
                if filename.endswith('.json'):
                    qid = filename[:-5]  # 去掉 .json 后缀
                    completed_qids.add(qid)
        except FileNotFoundError:
            self.logger.warning(f"fuzzy_query 目录不存在: {self.fuzzy_query_dir}")
        
        scan_time = time.time() - start_time
        self.logger.info(f"✅ 目录扫描完成，耗时 {scan_time:.1f} 秒，找到 {len(completed_qids)} 个已完成的 QID")
        
        # 快速过滤（集合查找是 O(1)）
        self.logger.info(f"🔍 开始过滤 {original_count} 个 QID...")
        filter_start = time.time()
        
        filtered_map = {}
        skipped_qids = []
        
        for qid, label in qid_label_map.items():
            if qid in completed_qids:
                skipped_qids.append(qid)
            else:
                filtered_map[qid] = label
        
        filter_time = time.time() - filter_start
        skipped_count = len(skipped_qids)
        remaining_count = len(filtered_map)
        total_time = time.time() - start_time
        
        self.logger.info(f"✅ 过滤完成，耗时 {filter_time:.1f} 秒（总耗时 {total_time:.1f} 秒）")
        
        if skipped_count > 0:
            self.logger.info(f"📊 QA过滤结果: 总计 {original_count} 个 QID，跳过 {skipped_count} 个已完成，剩余 {remaining_count} 个待处理")
            if skipped_count <= 10:
                self.logger.info(f"   跳过的 QID: {', '.join(skipped_qids[:10])}")
            else:
                self.logger.info(f"   跳过的 QID (前10个): {', '.join(skipped_qids[:10])}...")
        else:
            self.logger.info(f"📊 所有 {original_count} 个 QID 都需要处理")
        
        return filtered_map
    
    def start_pipeline_mode(self, qid_label_map: Dict[str, str]):
        """启动流水线模式（使用进程池）- 完整流程：DAG -> Wikipedia -> QA"""
        self.running = True
        
        # 只过滤已完成QA的QID（整个流程的终点）
        filtered_qid_label_map = self._filter_completed_qids(qid_label_map)
        
        if not filtered_qid_label_map:
            self.logger.info("✅ 所有 QID 都已处理完成，无需重新处理")
            return
        
        # 对于DAG生成阶段，只处理没有DAG文件的QID
        qids_need_dag = self._filter_existing_dags(filtered_qid_label_map)
        
        qids = list(filtered_qid_label_map.keys())
        self.logger.info(f"🚀 启动多进程流水线模式，处理 {len(qids)} 个QID")
        
        try:
            # 阶段1: DAG生成（只处理需要生成DAG的QID）
            if qids_need_dag:
                self.logger.info(f"🎯 阶段1: DAG生成 ({len(qids_need_dag)} QIDs 需要生成)")
                with ProcessPoolExecutor(max_workers=CONCURRENCY_CONFIG["dag_generation_workers"]) as executor:
                    futures = []
                    for qid, label in qids_need_dag.items():
                        future = executor.submit(_generate_single_dag_worker, qid, label, self.dag_dir)
                        futures.append((qid, future))
                
                    for qid, future in futures:
                        try:
                            result = future.result()
                            if result.success:
                                self.stats['dag_success'] += 1
                                self.logger.info(f"✅ DAG生成成功: {qid}")
                            else:
                                self.stats['dag_failed'] += 1
                                self.logger.error(f"❌ DAG生成失败: {qid} - {result.error}")
                        except Exception as e:
                            self.stats['dag_failed'] += 1
                            self.logger.error(f"💥 DAG生成异常: {qid} - {e}")
                
                self.logger.info("✅ DAG生成阶段完成")
            else:
                self.logger.info("✅ 所有需要的 DAG 都已存在，跳过 DAG 生成阶段")
            
            # 阶段2: Wikipedia获取
            self.logger.info(f"🎯 阶段2: Wikipedia获取")
            successful_qids = [qid for qid in qids if (self.dag_dir / f"{qid}.json").exists()]
            
            with ProcessPoolExecutor(max_workers=CONCURRENCY_CONFIG["wikipedia_workers"]) as executor:
                futures = []
                for qid in successful_qids:
                    future = executor.submit(_fetch_wikipedia_worker, qid, self.dag_dir, self.wikipedia_dir)
                    futures.append((qid, future))
                
                for qid, future in futures:
                    try:
                        result = future.result()
                        if result.success:
                            self.stats['wikipedia_success'] += 1
                            self.logger.info(f"✅ Wikipedia获取成功: {qid}")
                        else:
                            self.stats['wikipedia_failed'] += 1
                            self.logger.error(f"❌ Wikipedia获取失败: {qid} - {result.error}")
                    except Exception as e:
                        self.stats['wikipedia_failed'] += 1
                        self.logger.error(f"💥 Wikipedia获取异常: {qid} - {e}")
            
            self.logger.info("✅ Wikipedia获取阶段完成")
            
            # 阶段3: QA生成
            self.logger.info(f"🎯 阶段3: QA生成")
            
            with ProcessPoolExecutor(max_workers=CONCURRENCY_CONFIG["qa_generation_workers"]) as executor:
                futures = []
                for qid in successful_qids:
                    future = executor.submit(_generate_qa_worker, qid, self.dag_dir, self.fuzzy_query_dir)
                    futures.append((qid, future))
                
                for qid, future in futures:
                    try:
                        result = future.result()
                        if result.success:
                            self.stats['qa_success'] += 1
                            self.logger.info(f"🎉 QA生成成功: {qid}")
                        else:
                            self.stats['qa_failed'] += 1
                            self.logger.error(f"❌ QA生成失败: {qid} - {result.error}")
                    except Exception as e:
                        self.stats['qa_failed'] += 1
                        self.logger.error(f"💥 QA生成异常: {qid} - {e}")
            
            self.logger.info("✅ QA生成阶段完成")
                
        except KeyboardInterrupt:
            self.logger.info("🛑 接收到中断信号，正在停止...")
        finally:
            self.running = False
            self.logger.info("✅ 流水线已停止")
    
    def start_dag_only_mode(self, qid_label_map: Dict[str, str]):
        """仅DAG生成模式 - 只生成DAG，不进行后续处理"""
        self.running = True
        
        # 过滤已存在DAG的QID
        filtered_qid_label_map = self._filter_existing_dags(qid_label_map)
        
        if not filtered_qid_label_map:
            self.logger.info("✅ 所有 QID 的 DAG 都已存在，无需重新生成")
            return
        
        self.logger.info(f"🚀 启动DAG生成模式，处理 {len(filtered_qid_label_map)} 个QID")
        
        try:
            # 只执行DAG生成阶段
            self.logger.info(f"🎯 DAG生成 ({len(filtered_qid_label_map)} QIDs)")
            with ProcessPoolExecutor(max_workers=CONCURRENCY_CONFIG["dag_generation_workers"]) as executor:
                futures = []
                for qid, label in filtered_qid_label_map.items():
                    future = executor.submit(_generate_single_dag_worker, qid, label, self.dag_dir)
                    futures.append((qid, future))
                
                for qid, future in futures:
                    try:
                        result = future.result()
                        if result.success:
                            self.stats['dag_success'] += 1
                            self.logger.info(f"✅ DAG生成成功: {qid}")
                        else:
                            self.stats['dag_failed'] += 1
                            self.logger.error(f"❌ DAG生成失败: {qid} - {result.error}")
                    except Exception as e:
                        self.stats['dag_failed'] += 1
                        self.logger.error(f"💥 DAG生成异常: {qid} - {e}")
            
            self.logger.info("✅ DAG生成完成")
                
        except KeyboardInterrupt:
            self.logger.info("🛑 接收到中断信号，正在停止...")
        finally:
            self.running = False
            self.logger.info("✅ DAG生成已停止")
    
    def start_qa_mode(self, dag_input_dir: Optional[str] = None):
        """从已有DAG开始的QA生成模式 - Wikipedia -> QA"""
        self.running = True
        
        # 确定DAG输入目录
        if dag_input_dir:
            dag_dir = Path(dag_input_dir)
            if not dag_dir.exists():
                self.logger.error(f"❌ 指定的DAG目录不存在: {dag_dir}")
                return
        else:
            dag_dir = self.dag_dir
        
        self.logger.info(f"🚀 启动QA生成模式，从DAG目录: {dag_dir}")
        
        # 扫描DAG目录，获取所有DAG文件
        self.logger.info(f"🔍 扫描DAG目录...")
        dag_qids = []
        try:
            for filename in os.listdir(dag_dir):
                if filename.endswith('.json'):
                    qid = filename[:-5]  # 去掉 .json 后缀
                    dag_qids.append(qid)
        except FileNotFoundError:
            self.logger.error(f"❌ DAG目录不存在: {dag_dir}")
            return
        
        self.logger.info(f"✅ 找到 {len(dag_qids)} 个DAG文件")
        
        if not dag_qids:
            self.logger.info("⚠️  DAG目录为空，无需处理")
            return
        
        # 扫描fuzzy_query目录，获取已完成的QID（最终输出）
        self.logger.info(f"🔍 扫描fuzzy_query目录以过滤已完成的QID...")
        completed_qids = set()
        try:
            for filename in os.listdir(self.fuzzy_query_dir):
                if filename.endswith('.json'):
                    qid = filename[:-5]  # 去掉 .json 后缀
                    completed_qids.add(qid)
        except FileNotFoundError:
            self.logger.warning(f"fuzzy_query 目录不存在: {self.fuzzy_query_dir}")
        
        self.logger.info(f"✅ 找到 {len(completed_qids)} 个已完成的QID")
        
        # 过滤：只处理未完成的QID
        qids_to_process = [qid for qid in dag_qids if qid not in completed_qids]
        
        skipped_count = len(dag_qids) - len(qids_to_process)
        self.logger.info(f"📊 过滤结果: 总计 {len(dag_qids)} 个DAG，跳过 {skipped_count} 个已完成，剩余 {len(qids_to_process)} 个待处理")
        
        if not qids_to_process:
            self.logger.info("✅ 所有DAG对应的QA都已生成，无需重新处理")
            return
        
        try:
            # 阶段1: Wikipedia获取
            self.logger.info(f"🎯 阶段1: Wikipedia获取 ({len(qids_to_process)} QIDs)")
            with ProcessPoolExecutor(max_workers=CONCURRENCY_CONFIG["wikipedia_workers"]) as executor:
                futures = []
                for qid in qids_to_process:
                    future = executor.submit(_fetch_wikipedia_worker, qid, dag_dir, self.wikipedia_dir)
                    futures.append((qid, future))
                
                for qid, future in futures:
                    try:
                        result = future.result()
                        if result.success:
                            self.stats['wikipedia_success'] += 1
                            self.logger.info(f"✅ Wikipedia获取成功: {qid}")
                        else:
                            self.stats['wikipedia_failed'] += 1
                            self.logger.error(f"❌ Wikipedia获取失败: {qid} - {result.error}")
                    except Exception as e:
                        self.stats['wikipedia_failed'] += 1
                        self.logger.error(f"💥 Wikipedia获取异常: {qid} - {e}")
            
            self.logger.info("✅ Wikipedia获取阶段完成")
            
            # 阶段2: QA生成
            self.logger.info(f"🎯 阶段2: QA生成 ({len(qids_to_process)} QIDs)")
            with ProcessPoolExecutor(max_workers=CONCURRENCY_CONFIG["qa_generation_workers"]) as executor:
                futures = []
                for qid in qids_to_process:
                    future = executor.submit(_generate_qa_worker, qid, dag_dir, self.fuzzy_query_dir)
                    futures.append((qid, future))
                
                for qid, future in futures:
                    try:
                        result = future.result()
                        if result.success:
                            self.stats['qa_success'] += 1
                            self.logger.info(f"🎉 QA生成成功: {qid}")
                        else:
                            self.stats['qa_failed'] += 1
                            self.logger.error(f"❌ QA生成失败: {qid} - {result.error}")
                    except Exception as e:
                        self.stats['qa_failed'] += 1
                        self.logger.error(f"💥 QA生成异常: {qid} - {e}")
            
            self.logger.info("✅ QA生成阶段完成")
                
        except KeyboardInterrupt:
            self.logger.info("🛑 接收到中断信号，正在停止...")
        finally:
            self.running = False
            self.logger.info("✅ QA生成已停止")
    
    def stop_daemon(self):
        """停止引擎"""
        self.running = False
    
    def print_final_stats(self):
        """打印最终统计信息"""
        self.logger.info("📊 最终统计信息:")
        self.logger.info(f"  总QID数: {self.stats['total_qids']}")
        self.logger.info(f"  DAG成功: {self.stats['dag_success']}")
        self.logger.info(f"  DAG失败: {self.stats['dag_failed']}")
        self.logger.info(f"  Wikipedia成功: {self.stats['wikipedia_success']}")
        self.logger.info(f"  Wikipedia失败: {self.stats['wikipedia_failed']}")
        self.logger.info(f"  QA成功: {self.stats['qa_success']}")
        self.logger.info(f"  QA失败: {self.stats['qa_failed']}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="多跳QA生成引擎（多进程版）")
    
    parser.add_argument("--mode", type=str, default='full', choices=['full', 'dag', 'qa'],
                       help="运行模式: full=完整流程(DAG+Wikipedia+QA), dag=仅生成DAG, qa=从已有DAG生成QA (默认: full)")
    parser.add_argument("--input", "-i", type=str, default='./data/v4/seed_test.jsonl',
                       help="输入JSONL文件路径 (用于 full 和 dag 模式)")
    parser.add_argument("--dag-dir", type=str, default=None,
                       help="DAG目录路径 (用于 qa 模式，默认使用配置文件中的dag_storage_dir)")
    parser.add_argument("--config_path", "-c", type=str, default=None,
                       help="配置文件路径 (默认: 自动查找)")

    args = parser.parse_args()
    
    print_config_summary()
    
    engine = MultiHopQAEngineMP()
    
    def signal_handler(signum, frame):
        print(f"\n接收到信号 {signum}，正在优雅关闭...")
        engine.stop_daemon()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        if args.mode == 'full':
            # 完整流程模式
            qid_label_map = engine.load_qids_from_jsonl(args.input)
            
            print(f"🚀 使用完整流水线模式处理 {len(qid_label_map)} 个QID")
            print("📝 模式说明:")
            print("  • 阶段1: DAG生成（批量并行）")
            print("  • 阶段2: Wikipedia获取（批量并行）")
            print("  • 阶段3: QA生成（批量并行）")
            print("  • 使用进程池，充分利用多核CPU")
            print()
            
            engine.start_pipeline_mode(qid_label_map)
            
        elif args.mode == 'dag':
            # 仅DAG生成模式
            qid_label_map = engine.load_qids_from_jsonl(args.input)
            
            print(f"🚀 使用DAG生成模式处理 {len(qid_label_map)} 个QID")
            print("📝 模式说明:")
            print("  • 仅生成DAG，不进行后续处理")
            print("  • 使用进程池，充分利用多核CPU")
            print()
            
            engine.start_dag_only_mode(qid_label_map)
            
        elif args.mode == 'qa':
            # 从已有DAG生成QA模式
            print(f"🚀 使用QA生成模式")
            print("📝 模式说明:")
            print("  • 从已有DAG文件开始")
            print("  • 阶段1: Wikipedia获取（批量并行）")
            print("  • 阶段2: QA生成（批量并行）")
            print("  • 自动跳过已完成的QID")
            print()
            
            engine.start_qa_mode(args.dag_dir)
        
        engine.print_final_stats()
    
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

