#!/usr/bin/env python3
"""
统一日志系统 - 支持分阶段日志记录
"""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional, Dict
import threading
from datetime import datetime

# 导入配置
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LOG_CONFIG

class MultiStageLogger:
    """多阶段日志管理器"""
    
    _instances: Dict[str, logging.Logger] = {}
    _lock = threading.Lock()
    
    @classmethod
    def get_logger(cls, stage: str, logger_name: Optional[str] = None) -> logging.Logger:
        """获取指定阶段的日志器
        
        Args:
            stage: 阶段名称 ('dag', 'wikipedia', 'qa', 'engine')
            logger_name: 自定义日志器名称
        """
        if logger_name is None:
            logger_name = f"{stage}_logger"
        
        # 使用双重检查锁定确保线程安全
        if logger_name not in cls._instances:
            with cls._lock:
                if logger_name not in cls._instances:
                    cls._instances[logger_name] = cls._create_logger(stage, logger_name)
        
        return cls._instances[logger_name]
    
    @classmethod
    def _create_logger(cls, stage: str, logger_name: str) -> logging.Logger:
        """创建日志器"""
        logger = logging.getLogger(logger_name)
        
        # 避免重复添加处理器
        if logger.handlers:
            return logger
        
        logger.setLevel(getattr(logging, LOG_CONFIG["level"]))
        
        # 文件映射
        log_file_map = {
            'dag': LOG_CONFIG["dag_log_file"],
            'wikipedia': LOG_CONFIG["wikipedia_log_file"],
            'qa': LOG_CONFIG["qa_log_file"],
            'engine': LOG_CONFIG["engine_log_file"]
        }
        
        # 确保日志目录存在
        log_file = log_file_map.get(stage, LOG_CONFIG["engine_log_file"])
        log_file.parent.mkdir(exist_ok=True)
        
        # 创建格式器
        formatter = logging.Formatter(LOG_CONFIG["format"])
        
        # 文件处理器（带轮转）
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=LOG_CONFIG["max_file_size"],
            backupCount=LOG_CONFIG["backup_count"],
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        
        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        # 为控制台创建彩色格式器
        console_formatter = ColoredFormatter(LOG_CONFIG["format"])
        console_handler.setFormatter(console_formatter)
        
        # 添加处理器
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        # 防止向上传播到根日志器
        logger.propagate = False
        
        return logger

class ColoredFormatter(logging.Formatter):
    """彩色日志格式器"""
    
    COLORS = {
        'DEBUG': '\033[36m',    # 青色
        'INFO': '\033[32m',     # 绿色
        'WARNING': '\033[33m',  # 黄色
        'ERROR': '\033[31m',    # 红色
        'CRITICAL': '\033[41m', # 红色背景
        'RESET': '\033[0m'      # 重置
    }
    
    def format(self, record):
        log_color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset_color = self.COLORS['RESET']
        
        # 为日志级别添加颜色
        record.levelname = f"{log_color}{record.levelname}{reset_color}"
        
        return super().format(record)

class PerformanceLogger:
    """性能监控日志器"""
    
    def __init__(self, stage: str):
        self.logger = MultiStageLogger.get_logger(stage, f"{stage}_performance")
        self.start_times = {}
    
    def start_timer(self, operation: str):
        """开始计时"""
        self.start_times[operation] = datetime.now()
        self.logger.info(f"⏱️  开始执行: {operation}")
    
    def end_timer(self, operation: str, details: Optional[str] = None):
        """结束计时"""
        if operation in self.start_times:
            duration = datetime.now() - self.start_times[operation]
            duration_ms = duration.total_seconds() * 1000
            
            extra_info = f" - {details}" if details else ""
            self.logger.info(f"✅ 完成执行: {operation} (耗时: {duration_ms:.2f}ms){extra_info}")
            
            del self.start_times[operation]
        else:
            self.logger.warning(f"⚠️  未找到操作的开始时间: {operation}")

class ProgressLogger:
    """进度追踪日志器"""
    
    def __init__(self, stage: str, total_items: int):
        self.logger = MultiStageLogger.get_logger(stage)
        self.total_items = total_items
        self.completed_items = 0
        self.failed_items = 0
        self.start_time = datetime.now()
    
    def log_progress(self, increment: int = 1, details: Optional[str] = None):
        """记录进度"""
        self.completed_items += increment
        progress_pct = (self.completed_items / self.total_items) * 100
        
        # 估算剩余时间
        elapsed = datetime.now() - self.start_time
        if self.completed_items > 0:
            avg_time_per_item = elapsed.total_seconds() / self.completed_items
            remaining_items = self.total_items - self.completed_items
            eta_seconds = avg_time_per_item * remaining_items
            eta_str = f"预计剩余: {eta_seconds:.0f}秒"
        else:
            eta_str = "预计剩余: 计算中..."
        
        extra_info = f" - {details}" if details else ""
        self.logger.info(
            f"📊 进度: {self.completed_items}/{self.total_items} "
            f"({progress_pct:.1f}%) | {eta_str}{extra_info}"
        )
    
    def log_failure(self, error_msg: str, increment: int = 1):
        """记录失败"""
        self.failed_items += increment
        self.logger.error(f"❌ 任务失败: {error_msg} (总失败数: {self.failed_items})")
    
    def log_completion(self):
        """记录完成"""
        total_time = datetime.now() - self.start_time
        success_rate = ((self.total_items - self.failed_items) / self.total_items) * 100
        
        self.logger.info(
            f"🎉 阶段完成! 总耗时: {total_time.total_seconds():.2f}秒 | "
            f"成功率: {success_rate:.1f}% ({self.total_items - self.failed_items}/{self.total_items})"
        )

class RetryLogger:
    """重试机制日志器"""
    
    def __init__(self, stage: str):
        self.logger = MultiStageLogger.get_logger(stage)
    
    def log_retry_attempt(self, operation: str, attempt: int, max_attempts: int, error: str):
        """记录重试尝试"""
        self.logger.warning(
            f"🔄 重试操作: {operation} (第{attempt}/{max_attempts}次) - 错误: {error}"
        )
    
    def log_retry_success(self, operation: str, attempt: int):
        """记录重试成功"""
        self.logger.info(f"✅ 重试成功: {operation} (第{attempt}次尝试)")
    
    def log_retry_failure(self, operation: str, max_attempts: int, final_error: str):
        """记录重试最终失败"""
        self.logger.error(
            f"💥 重试失败: {operation} (已尝试{max_attempts}次) - 最终错误: {final_error}"
        )

# 便捷函数
def get_dag_logger() -> logging.Logger:
    """获取DAG生成日志器"""
    return MultiStageLogger.get_logger('dag')

def get_wikipedia_logger() -> logging.Logger:
    """获取Wikipedia获取日志器"""
    return MultiStageLogger.get_logger('wikipedia')

def get_qa_logger() -> logging.Logger:
    """获取QA生成日志器"""
    return MultiStageLogger.get_logger('qa')

def get_engine_logger() -> logging.Logger:
    """获取引擎日志器"""
    return MultiStageLogger.get_logger('engine')

# 示例用法
if __name__ == "__main__":
    # 测试日志系统
    dag_logger = get_dag_logger()
    dag_logger.info("DAG日志系统测试")
    
    # 测试性能日志
    perf_logger = PerformanceLogger('dag')
    perf_logger.start_timer("test_operation")
    import time
    time.sleep(0.1)
    perf_logger.end_timer("test_operation", "测试详情")
    
    # 测试进度日志
    progress_logger = ProgressLogger('dag', 10)
    for i in range(10):
        time.sleep(0.01)
        progress_logger.log_progress(details=f"处理项目{i}")
    progress_logger.log_completion()
    
    print("日志系统测试完成！") 