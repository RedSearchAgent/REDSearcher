#!/usr/bin/env python3
"""
多跳QA生成引擎 - 一键化处理DAG生成、Wikipedia获取和QA生成

功能：
1. 从JSONL文件加载QID列表
2. 并发生成DAG（16个worker）
3. 并发获取Wikipedia内容（16个worker）  
4. 并发生成多跳QA（4个worker）
5. 支持常驻任务模式，增量处理新数据
6. 完整的日志记录和错误处理
"""

import argparse
import sys
import os
import json
import time
import threading
from pathlib import Path
from typing import Dict, Optional, Set
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from dotenv import load_dotenv
import signal
import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ===== 早期配置加载：在导入其他模块前先处理配置 =====
# 解析配置相关的命令行参数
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

# 如果指定了配置文件，通过环境变量传递给 config 模块
config_path = _parse_config_args()
if config_path:
    os.environ['CONFIG_PATH'] = config_path

# 加载环境变量
_load_dotenv_from_config(config_path)

# 现在导入配置和其他模块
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

@dataclass
class QIDTask:
    """QID处理任务"""
    qid: str
    source_file: str
    priority: int = 0
    created_time: float = 0.0
    
    def __post_init__(self):
        if self.created_time == 0.0:
            self.created_time = time.time()

class MultiHopQAEngine:
    """多跳QA生成引擎"""
    
    def __init__(self):
        # 验证配置
        validate_config()
        
        # 日志器
        self.logger = get_engine_logger()
        
        # 存储目录
        self.dag_dir = STORAGE_CONFIG["dag_storage_dir"]
        self.wikipedia_dir = STORAGE_CONFIG["wikipedia_storage_dir"]
        self.item_description_dir = STORAGE_CONFIG["item_description_dir"]
        self.base_query_dir = STORAGE_CONFIG["base_query_dir"]
        self.fuzzy_query_dir = STORAGE_CONFIG["fuzzy_query_dir"]
        
        # 确保目录存在
        for dir_path in [self.dag_dir, self.wikipedia_dir, self.item_description_dir, 
                         self.base_query_dir, self.fuzzy_query_dir]:
            dir_path.mkdir(exist_ok=True, parents=True)
        
        # 组件
        self.wikipedia_fetcher = get_wikipedia_fetcher()
        self.qa_generator = MultiHopQuestionGenerator()
        
        
        # 状态跟踪
        self.processed_qids: Set[str] = set()
        self.failed_qids: Set[str] = set()
        self.running = False
        
        # 线程锁
        self._lock = threading.Lock()
        
        # 统计信息
        self.stats = {
            'total_qids': 0,
            'dag_success': 0,
            'dag_failed': 0,
            'wikipedia_success': 0,
            'wikipedia_failed': 0,
            'qa_success': 0,
            'qa_failed': 0,
            'start_time': 0.0
        }
        
        self.logger.info("🚀 多跳QA生成引擎初始化完成")
    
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
    
    def _generate_single_dag(self, qid: str, label: str = "") -> TaskResult:
        """生成单个DAG"""
        start_time = time.time()
        # 使用配置中的默认最大链长度
        try:
            # 检查是否已存在
            dag_file = self.dag_dir / f"{qid}.json"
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
                    {'dag_file': str(dag_file), 'chain_length': result.max_chain_length, 'max_chain_length': DAG_CONFIG["default_max_chain_length"]},
                    duration_ms=(time.time() - start_time) * 1000
                )
            else:
                return TaskResult(qid, 'dag', False, error=result.error_msg)
                
        except Exception as e:
            return TaskResult(qid, 'dag', False, error=str(e))
    
    def _fetch_wikipedia_for_dag(self, qid: str) -> TaskResult:
        """为DAG获取Wikipedia内容"""
        start_time = time.time()
        
        try:
            # 检查DAG文件
            dag_file = self.dag_dir / f"{qid}.json"
            if not dag_file.exists():
                return TaskResult(qid, 'wikipedia', False, error="DAG文件不存在")
            
            # 使用封装的Wikipedia获取器
            wikipedia_output_dir = str(self.wikipedia_dir)
            results = self.wikipedia_fetcher.fetch_wikipedia_for_dag_files_local(
                [str(dag_file)], 
                wikipedia_output_dir
            )
            
            success_count = sum(1 for success in results.values() if success)
            total_count = len(results)
            
            if total_count == 0:
                return TaskResult(qid, 'wikipedia', True, {'message': 'no entities to fetch'})
            
            # 认为成功率超过50%就算成功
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
    
    def _generate_qa_for_dag(self, qid: str) -> TaskResult:
        """为DAG生成QA对"""
        start_time = time.time()
        
        try:
            # 检查是否已存在 fuzzy_query 文件（最终输出）
            fuzzy_query_file = self.fuzzy_query_dir / f"{qid}.json"
            if fuzzy_query_file.exists():
                skip_completed = TASK_CONFIG.get("skip_completed", True)
                if skip_completed:
                    return TaskResult(
                        qid, 'qa', True, 
                        {'cached': True, 'qa_file': str(fuzzy_query_file)}, 
                        duration_ms=(time.time() - start_time) * 1000
                    )
            
            # 检查依赖文件
            dag_file = self.dag_dir / f"{qid}.json"
            if not dag_file.exists():
                return TaskResult(qid, 'qa', False, error="DAG文件不存在")
            
            # 使用QA生成器 - process_single_dag返回bool值
            success = self.qa_generator.process_single_dag(str(dag_file))
            
            if success:
                # 检查生成的QA文件 - QA生成器保存为 {qid}.json 在 fuzzy_query 目录（最终输出）
                expected_output_file = self.fuzzy_query_dir / f"{qid}.json"
                
                if expected_output_file.exists():
                    return TaskResult(
                        qid, 'qa', True,
                        {'qa_file': str(expected_output_file)},
                        duration_ms=(time.time() - start_time) * 1000
                    )
                else:
                    return TaskResult(qid, 'qa', False, error=f"QA文件未生成，期望路径: {expected_output_file}")
            else:
                return TaskResult(qid, 'qa', False, error="QA生成失败")
                
        except Exception as e:
            return TaskResult(qid, 'qa', False, error=str(e))
    
    def start_async_pipeline_mode(self, qid_label_map: Dict[str, str]):
        """启动异步流水线模式 - 一次性输入，动态处理"""
        self.running = True
        qids = list(qid_label_map.keys())
        self.logger.info(f"🚀 启动异步流水线模式，处理 {len(qids)} 个QID")
        
        # 使用新的异步处理模式
        self._start_async_pipeline_with_timeout(qid_label_map)
    
    def _filter_completed_qids(self, qid_label_map: Dict[str, str]) -> Dict[str, str]:
        """
        过滤已完成的 QID（优化版：先扫描目录）
        
        检查策略：
        1. 先扫描 fuzzy_query 目录，获取所有已完成的 QID
        2. 使用集合查找（O(1)）快速过滤
        
        返回：过滤后的 qid_label_map
        """
        skip_completed = TASK_CONFIG.get("skip_completed", True)
        
        if not skip_completed:
            self.logger.info("⚠️  跳过已完成数据功能已禁用，将重新处理所有 QID")
            return qid_label_map
        
        original_count = len(qid_label_map)
        
        self.logger.info(f"🔍 扫描 fuzzy_query 目录以获取已完成的 QID...")
        start_time = time.time()
        
        # 快速扫描目录，获取所有已完成的 QID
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
            self.logger.info(f"📊 过滤结果: 总计 {original_count} 个 QID，跳过 {skipped_count} 个已完成，剩余 {remaining_count} 个待处理")
            if skipped_count <= 10:
                self.logger.info(f"   跳过的 QID: {', '.join(skipped_qids[:10])}")
            else:
                self.logger.info(f"   跳过的 QID (前10个): {', '.join(skipped_qids[:10])}...")
        else:
            self.logger.info(f"📊 所有 {original_count} 个 QID 都需要处理")
        
        return filtered_map
    
    def _start_async_pipeline_with_timeout(self, qid_label_map: Dict[str, str]):
        """启动带超时的异步流水线模式"""
        # 过滤已完成的 QID
        filtered_qid_label_map = self._filter_completed_qids(qid_label_map)
        
        if not filtered_qid_label_map:
            self.logger.info("✅ 所有 QID 都已处理完成，无需重新处理")
            return
        
        qids = list(filtered_qid_label_map.keys())
        # 启动三个阶段的线程池
        dag_executor = ThreadPoolExecutor(max_workers=CONCURRENCY_CONFIG["dag_generation_workers"], thread_name_prefix="DAG")
        wikipedia_executor = ThreadPoolExecutor(max_workers=CONCURRENCY_CONFIG["wikipedia_workers"], thread_name_prefix="Wikipedia")
        qa_executor = ThreadPoolExecutor(max_workers=CONCURRENCY_CONFIG["qa_generation_workers"], thread_name_prefix="QA")
        
        # 阶段间的任务队列
        wikipedia_queue = Queue(maxsize=TASK_CONFIG["max_queue_size"])
        qa_queue = Queue(maxsize=TASK_CONFIG["max_queue_size"])
        
        # 启动监控线程（带超时）
        wikipedia_thread = threading.Thread(
            target=self._wikipedia_stage_worker_with_timeout, 
            args=(wikipedia_queue, qa_queue, wikipedia_executor), 
            daemon=True
        )
        qa_thread = threading.Thread(
            target=self._qa_stage_worker_with_timeout, 
            args=(qa_queue, qa_executor), 
            daemon=True
        )
        
        wikipedia_thread.start()
        qa_thread.start()
        
        self.logger.info("🚀 异步流水线已启动，后两个阶段将动态监控前一阶段输出")
        
        try:
            # 阶段1: 一次性启动所有DAG生成任务
            self.logger.info(f"🎯 启动DAG生成阶段: ({len(qids)} QIDs)")
            self._start_dag_generation_async(filtered_qid_label_map, dag_executor, wikipedia_queue)
            
            # 等待DAG生成完成
            dag_executor.shutdown(wait=True)
            self.logger.info("✅ DAG生成阶段完成")
            
            # 等待后续阶段完成或超时
            wikipedia_thread.join()
            qa_thread.join()
                
        except KeyboardInterrupt:
            self.logger.info("🛑 接收到中断信号，正在停止...")
        finally:
            self.running = False
            
            # 优雅关闭所有线程池
            for executor in [dag_executor, wikipedia_executor, qa_executor]:
                if not executor._shutdown:
                    executor.shutdown(wait=True)
            
            self.logger.info("✅ 异步流水线已停止")
    
    def _start_dag_generation_async(self, qid_label_map: Dict[str, str], executor: ThreadPoolExecutor, wikipedia_queue: Queue):
        """异步启动DAG生成阶段"""
        
        # 提交DAG生成任务
        for qid, label in qid_label_map.items():
            future = executor.submit(self._generate_single_dag, qid, label)
            # 设置回调，DAG生成完成后推送到Wikipedia队列
            future.add_done_callback(lambda f, q=qid: self._on_dag_complete(f, q, wikipedia_queue))
    
    def _on_dag_complete(self, future, qid: str, wikipedia_queue: Queue):
        """DAG生成完成回调"""
        try:
            result = future.result()
            if result.success:
                self.stats['dag_success'] += 1
                self.logger.info(f"✅ DAG生成成功: {qid}")
                
                # 推送到Wikipedia队列
                try:
                    wikipedia_queue.put(qid, timeout=5)
                    self.logger.debug(f"➡️  {qid} 已推送到Wikipedia队列")
                except:
                    self.logger.error(f"❌ 推送到Wikipedia队列失败: {qid}")
            else:
                self.stats['dag_failed'] += 1
                self.logger.error(f"❌ DAG生成失败: {qid} - {result.error}")
                
        except Exception as e:
            self.stats['dag_failed'] += 1
            self.logger.error(f"💥 DAG生成异常: {qid} - {e}")
    
    def _wikipedia_stage_worker_with_timeout(self, input_queue: Queue, output_queue: Queue, executor: ThreadPoolExecutor):
        """Wikipedia获取阶段工作线程（带超时）"""
        self.logger.info("📖 Wikipedia获取阶段工作线程已启动（1小时超时）")
        
        last_task_time = time.time()
        timeout_seconds = 3600  # 1小时
        check_interval = 5  # 5秒检查一次
        
        while self.running:
            try:
                # 从队列获取任务
                qid = input_queue.get(timeout=check_interval)
                
                # 更新最后任务时间
                last_task_time = time.time()
                
                # 提交Wikipedia获取任务
                future = executor.submit(self._fetch_wikipedia_for_dag, qid)
                # 设置回调
                future.add_done_callback(lambda f, q=qid: self._on_wikipedia_complete(f, q, output_queue))
                
                input_queue.task_done()
                
            except:
                # 超时或其他异常，检查是否应该退出
                current_time = time.time()
                if current_time - last_task_time > timeout_seconds:
                    self.logger.info(f"⏰ Wikipedia阶段超时（{timeout_seconds/60:.1f}分钟无新任务），正在退出...")
                    break
                continue
        
        # 等待所有提交的任务完成
        executor.shutdown(wait=True)
        self.logger.info("📖 Wikipedia获取阶段工作线程已停止")
    
    def _on_wikipedia_complete(self, future, qid: str, qa_queue: Queue):
        """Wikipedia获取完成回调"""
        try:
            result = future.result()
            if result.success:
                self.stats['wikipedia_success'] += 1
                self.logger.info(f"✅ Wikipedia获取成功: {qid}")
            else:
                self.stats['wikipedia_failed'] += 1
                self.logger.error(f"❌ Wikipedia获取失败: {qid} - {result.error}")
            
            # 无论成功还是失败都推送到QA队列
            # 失败时会有空文件，QA生成器可以处理空内容
            try:
                qa_queue.put(qid, timeout=5)
                self.logger.debug(f"➡️  {qid} 已推送到QA队列")
            except:
                self.logger.error(f"❌ 推送到QA队列失败: {qid}")
                
        except Exception as e:
            self.stats['wikipedia_failed'] += 1
            self.logger.error(f"💥 Wikipedia获取异常: {qid} - {e}")
            
            # 即使异常也要推送到QA队列
            try:
                qa_queue.put(qid, timeout=5)
                self.logger.debug(f"➡️  {qid} (异常后) 已推送到QA队列")
            except:
                self.logger.error(f"❌ 异常后推送到QA队列失败: {qid}")
    
    def _qa_stage_worker_with_timeout(self, input_queue: Queue, executor: ThreadPoolExecutor):
        """QA生成阶段工作线程（带超时）"""
        self.logger.info("❓ QA生成阶段工作线程已启动（1小时超时）")
        
        last_task_time = time.time()
        timeout_seconds = 3600  # 1小时
        check_interval = 5  # 5秒检查一次
        
        while self.running:
            try:
                # 从队列获取任务
                qid = input_queue.get(timeout=check_interval)
                
                # 更新最后任务时间
                last_task_time = time.time()
                
                # 提交QA生成任务
                future = executor.submit(self._generate_qa_for_dag, qid)
                # 设置回调
                future.add_done_callback(lambda f, q=qid: self._on_qa_complete(f, q))
                
                input_queue.task_done()
                
            except:
                # 超时或其他异常，检查是否应该退出
                current_time = time.time()
                if current_time - last_task_time > timeout_seconds:
                    self.logger.info(f"⏰ QA阶段超时（{timeout_seconds/60:.1f}分钟无新任务），正在退出...")
                    break
                continue
        
        # 等待所有提交的任务完成
        executor.shutdown(wait=True)
        self.logger.info("❓ QA生成阶段工作线程已停止")
    
    def _on_qa_complete(self, future, qid: str):
        """QA生成完成回调"""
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
    
    def stop_daemon(self):
        """停止常驻模式"""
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
        
        # 打印组件统计
        self.wikipedia_fetcher.print_stats()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="多跳QA生成引擎")
    
    parser.add_argument("--input", "-i", type=str, default='./data/v4/seed_test.jsonl',
                       help="输入JSONL文件路径")
    parser.add_argument("--config_path", "-c", type=str, default=None,
                       help="配置文件路径 (默认: 自动查找)")

    args = parser.parse_args()
    
    # 配置已在模块导入时加载（通过环境变量 CONFIG_PATH）
    print_config_summary()
    
    engine = MultiHopQAEngine()
    
    def signal_handler(signum, frame):
        print(f"\n接收到信号 {signum}，正在优雅关闭...")
        engine.stop_daemon()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # 加载QID和标签字典
        qid_label_map = engine.load_qids_from_jsonl(args.input)
        
        # 异步流水线模式（一次性输入，动态处理）
        print(f"🚀 使用异步流水线模式处理 {len(qid_label_map)} 个QID")
        print("📝 模式说明:")
        print("  • DAG生成：一次性批量处理")
        print("  • Wikipedia获取：动态监控DAG输出")
        print("  • QA生成：动态监控Wikipedia输出")
        print("  • 后两阶段如果1小时无新输入将自动终止")
        print()
        
        engine.start_async_pipeline_mode(qid_label_map)
    
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    

if __name__ == "__main__":
    main()
