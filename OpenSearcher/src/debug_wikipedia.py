#!/usr/bin/env python3
"""
Wikipedia获取阶段独立调试脚本

此脚本专门用于调试Wikipedia内容获取阶段。
使用方法：
  python debug_wikipedia.py --dag_file /path/to/dag_file.json
"""

import argparse
import json
import sys
import os
import time
from pathlib import Path

# 添加项目路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.logger import get_engine_logger
from wikipedia_fetcher import get_wikipedia_fetcher


class WikipediaDebugger:
    """Wikipedia获取调试器"""
    
    def __init__(self, output_dir: str = None):
        """
        初始化调试器
        
        Args:
            output_dir: Wikipedia文件输出目录，默认为 data/v5_debug/wikipedia
        """
        self.logger = get_engine_logger()
        
        # 设置输出目录
        if output_dir is None:
            output_dir = './data/v5_debug/wikipedia'
        
        self.wikipedia_dir = Path(output_dir)
        self.wikipedia_dir.mkdir(exist_ok=True, parents=True)
        
        # 初始化Wikipedia获取器
        self.wikipedia_fetcher = get_wikipedia_fetcher()
        
        self.logger.info(f"🔧 Wikipedia调试器初始化完成")
        self.logger.info(f"📁 输出目录: {self.wikipedia_dir}")
    
    def debug_single_dag(self, dag_file: str, force_refetch: bool = False) -> bool:
        """
        调试单个DAG文件的Wikipedia获取
        
        Args:
            dag_file: DAG文件路径
            force_refetch: 是否强制重新获取（暂不支持，由fetcher内部控制）
            
        Returns:
            bool: 是否成功
        """
        dag_path = Path(dag_file)
        
        # 检查DAG文件是否存在
        if not dag_path.exists():
            self.logger.error(f"❌ DAG文件不存在: {dag_file}")
            return False
        
        # 读取DAG文件以显示基本信息
        try:
            with open(dag_path, 'r', encoding='utf-8') as f:
                dag_data = json.load(f)
            
            seed_entity = dag_data['build_info'].get('seed_entity', 'Unknown')
            nodes =  dag_data['dag']['labels']['nodes']
            seed_label = nodes.get(seed_entity)
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"📊 DAG信息:")
            self.logger.info(f"  文件: {dag_path.name}")
            self.logger.info(f"  种子实体: {seed_entity} ({seed_label})")
            self.logger.info(f"  节点数量: {len(nodes)}")
            
            # 统计需要获取的实体
            entities_to_fetch = set()
            for node in nodes:
                if 'qid' in node:
                    entities_to_fetch.add(node['qid'])
                if 'distinguish_set' in node:
                    for item in node['distinguish_set']:
                        if 'qid' in item:
                            entities_to_fetch.add(item['qid'])
            
            self.logger.info(f"  待获取实体数: {len(entities_to_fetch)}")
            self.logger.info(f"{'='*60}\n")
            
        except json.JSONDecodeError as e:
            self.logger.error(f"❌ DAG文件JSON解析失败: {e}")
            return False
        except Exception as e:
            self.logger.error(f"❌ 读取DAG文件失败: {e}")
            return False
        
        # 开始获取Wikipedia内容
        self.logger.info(f"📖 开始获取Wikipedia内容...")
        start_time = time.time()
        
        try:
            # 调用Wikipedia获取器
            fetch_results = self.wikipedia_fetcher.fetch_wikipedia_for_dag_files(
                [str(dag_path)], 
                str(self.wikipedia_dir)
            )
            
            duration = time.time() - start_time
            
            # 分析结果
            success_count = sum(1 for success in fetch_results.values() if success)
            failed_count = len(fetch_results) - success_count
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"📊 Wikipedia获取结果:")
            self.logger.info(f"  总实体数: {len(fetch_results)}")
            self.logger.info(f"  成功: {success_count}")
            self.logger.info(f"  失败: {failed_count}")
            self.logger.info(f"  耗时: {duration:.2f}s")
            
            if failed_count > 0:
                self.logger.warning(f"\n⚠️  失败的实体:")
                for qid, success in fetch_results.items():
                    if not success:
                        self.logger.warning(f"  - {qid}")
            
            # 判断整体是否成功（成功率 > 50%）
            if len(fetch_results) == 0:
                self.logger.info(f"ℹ️  所有实体的Wikipedia文件都已存在，无需重新获取")
                return True
            
            success_rate = success_count / len(fetch_results)
            
            if success_rate > 0.5:
                self.logger.info(f"\n✅ Wikipedia获取成功 (成功率: {success_rate:.1%})")
                return True
            else:
                self.logger.error(f"\n❌ Wikipedia获取失败，成功率过低: {success_rate:.1%}")
                return False
                
        except Exception as e:
            self.logger.error(f"💥 Wikipedia获取异常: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数 - 命令行接口"""
    parser = argparse.ArgumentParser(
        description="Wikipedia获取阶段独立调试工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 调试单个DAG文件
  python debug_wikipedia.py --dag_file /path/to/Q937.json
  
  # 指定输出目录
  python debug_wikipedia.py --dag_file /path/to/Q937.json --output_dir /custom/output/dir
        """
    )
    
    # 必需参数：DAG文件路径
    parser.add_argument(
        "--dag_file", 
        type=str, 
        default='./data/v5_debug/dag/Q937.json',
        help="DAG文件路径（必需）"
    )
    
    # 可选参数：输出目录
    parser.add_argument(
        "--output_dir", 
        type=str,
        default='./data/v5_debug/wikipedia',
        help="Wikipedia文件输出目录（默认: data/v5_debug/wikipedia）"
    )
    
    # 可选参数：强制重新获取（暂时保留，但功能由fetcher内部控制）
    parser.add_argument(
        "--force", 
        action='store_true',
        help="强制重新获取（注意：具体行为由fetcher内部控制）"
    )
    
    args = parser.parse_args()
    
    print(f"\n🔍 Wikipedia获取调试工具")
    print(f"{'='*60}\n")
    
    # 初始化调试器
    debugger = WikipediaDebugger(output_dir=args.output_dir)
    
    try:
        # 执行调试
        success = debugger.debug_single_dag(
            dag_file=args.dag_file,
            force_refetch=args.force
        )
        
        if success:
            print(f"\n✅ 调试完成!")
            sys.exit(0)
        else:
            print(f"\n❌ 调试失败!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print(f"\n🛑 用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
