#!/usr/bin/env python3
"""
简洁的Wikipedia内容获取器
"""

import json
import requests
import wikipedia
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import unquote, urljoin
import time
import random
import sys
import os
import logging
from lxml import html
# 导入配置
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import WIKIPEDIA_CONFIG, PROXY_CONFIG, CONCURRENCY_CONFIG, get_proxy_config
# 获取logger
logger = logging.getLogger(__name__)


import requests

# 保存原始函数
_original_get = requests.get

# 防止 wikipedia 库没有timeout设置，卡死
def _patched_get(*args, **kwargs):
    timeout = kwargs.get("timeout", None)
    # 只有在 timeout 缺失或无效时才使用默认值
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        kwargs["timeout"] = 30
    return _original_get(*args, **kwargs)

requests.get = _patched_get
wikipedia.set_lang("en")


def get_wikipedia_url_from_wikidata_by_xpath(wikidata_url):
    """
    从 Wikidata 页面提取英文 Wikipedia 链接（改进版）
    """
    qid = wikidata_url.split('/')[-1]
    retry = 4
    
    for i in range(retry):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.get(wikidata_url, headers=headers, proxies=get_proxy_config(), timeout=30)
            response.raise_for_status()
            
            tree = html.fromstring(response.content)
            xpath_query = '//div[@id="wb-item-{qid}"]/div[2]/div[2]//span[@class="wikibase-sitelinkview-page" and @lang="en"]'.format(qid=qid)  
            span_elements = tree.xpath(xpath_query)
            
            if not span_elements:
                return None
            
            span_element = span_elements[0]
            link_elements = span_element.xpath('.//a')
            
            if not link_elements:
                logger.warning(f"{qid}: ❌ 在span元素中未找到链接")
                return None
            
            wikipedia_url = link_elements[0].get('href')
            
            if wikipedia_url and not wikipedia_url.startswith('http'):
                wikipedia_url = urljoin('https://en.wikipedia.org', wikipedia_url)
            
            logger.debug(f"{qid}: 通过XPath成功获取Wikipedia链接")
            return wikipedia_url
            
        except Exception as e:
            if i == retry - 1:
                logger.warning(f"{qid}: XPath方法失败 - {type(e).__name__}: {e}")
            continue
    logger.warning(f"[XPath方法] {qid} ❌ 所有重试均失败")
    return None

from utils.wikidata_utils import create_wikidata_interface
wikidata_client, _ = create_wikidata_interface()

def get_wikipedia_url_from_wikidata_by_api(wikidata_id):
    query = f"""
        PREFIX schema: <http://schema.org/>
        PREFIX wd: <http://www.wikidata.org/entity/>
        SELECT ?article WHERE {{
            VALUES ?item {{ wd:{wikidata_id} }}
            ?article schema:about ?item ;
                    schema:isPartOf <https://en.wikipedia.org/> ;
                    schema:inLanguage "en" .
        }}
    """
    result = wikidata_client.execute_sparql(query)
    
    if not result or 'results' not in result or 'bindings' not in result['results']:
        raise ValueError(f"Empty or invalid SPARQL result for {wikidata_id}")
    
    bindings = result['results']['bindings']
    if not bindings:
        raise IndexError(f"No Wikipedia article found for {wikidata_id}")
    
    wikipedia_url = bindings[0]['article']['value']
    logger.debug(f"{wikidata_id}: 通过API成功获取Wikipedia链接")
    return wikipedia_url



def get_wikipedia_url_from_wikidata_id(wikidata_id):
    """
    通过 Wikidata ID 获取英文 Wikipedia 链接
    
    Args:
        wikidata_id (str): Wikidata ID (例如: "Q21188155")
        
    Returns:
        str: Wikipedia 页面的 URL，如果未找到则返回 None
    """
    try:
        url = get_wikipedia_url_from_wikidata_by_api(wikidata_id)
        return url
    except Exception as e:
        logger.debug(f"{wikidata_id}: API方法失败，切换到XPath方法 - {type(e).__name__}")
        wikidata_url = f"https://www.wikidata.org/wiki/{wikidata_id}"
        result = get_wikipedia_url_from_wikidata_by_xpath(wikidata_url)
        if not result:
            logger.warning(f"{wikidata_id}: 无法获取Wikipedia链接")
        return result



class WikipediaFetcher:
    """简洁的Wikipedia内容获取器"""
    
    def __init__(self):
        self.session = requests.Session()
        
        # 设置完整的浏览器级Headers
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0',
        })
        
        if PROXY_CONFIG["enabled"]:
            self.session.proxies.update(get_proxy_config())
        
        # 配置wikipedia库使用我们的session和UA
        wikipedia.requests = self.session
        wikipedia.set_user_agent('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
        
        # # 启用速率限制，避免被封禁
        # wikipedia.set_rate_limiting(True, min_wait=0.5)
    
    def fetch_wikipedia_for_dag_files(self, dag_files: List[str], output_dir: str) -> Dict[str, bool]:
        """为DAG文件批量获取Wikipedia内容"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # 提取需要获取的QID
        origin_qids = self._extract_qids_from_dags(dag_files)
        target_qids = self._skip_wikipedia_files_exists(origin_qids, output_dir)
        
        skipped = len(origin_qids) - len(target_qids)
        if skipped > 0:
            logger.info(f"跳过 {skipped} 个已存在的Wikipedia文件")

        if not target_qids:
            return {}
        
        logger.info(f"开始获取 {len(target_qids)} 个QID的Wikipedia内容")
        
        # 并发获取
        results = {}
        max_workers = CONCURRENCY_CONFIG["wikipedia_workers"]
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_qid = {
                executor.submit(self._fetch_single_content, qid, output_path): qid
                for qid in target_qids
            }
            
            completed = 0
            for future in as_completed(future_to_qid):
                qid = future_to_qid[future]
                try:
                    success = future.result()
                    results[qid] = success
                    completed += 1
                    
                    status = "✅" if success else "❌"
                    logger.info(f"{status} [{completed}/{len(target_qids)}] {qid}")
                    
                except Exception as e:
                    results[qid] = False
                    completed += 1
                    logger.info(f"❌ [{completed}/{len(target_qids)}] {qid} - 异常: {e}")
        
        success_count = sum(results.values())
        logger.info(f"Wikipedia获取完成: {success_count}/{len(results)} 成功")
        return results
    
    def _skip_wikipedia_files_exists(self, qids: List[str], output_dir: str) -> List[str]:
        """跳过已存在的Wikipedia文件"""
        return [qid for qid in qids if not self._check_wikipedia_file_exists(qid, output_dir)]

    def _check_wikipedia_file_exists(self, qid: str, output_dir: str) -> bool:
        """检查Wikipedia文件是否存在"""
        output_file = Path(output_dir) / f"{qid}.text"
        return output_file.exists() and output_file.stat().st_size > 0
    
    def _extract_qids_from_dags(self, dag_files: List[str]) -> List[str]:
        """从DAG文件提取QID"""
        qids = set()
        
        for dag_file in dag_files:
            try:
                with open(dag_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if 'dag' in data and 'nodes' in data['dag']:
                    for node in data['dag']['nodes'].values():
                        if node.get('distinguish_set'):
                            qids.add(node['id'])
                            
            except Exception as e:
                logger.error(f"读取DAG文件失败 {dag_file}: {e}")
        
        return list(qids)
    
    def _fetch_single_content(self, qid: str, output_dir: Path) -> bool:
        """获取单个QID的Wikipedia内容"""
        output_file = output_dir / f"{qid}.text"
        
        try:
            # 获取Wikipedia URL
            wikipedia_url = get_wikipedia_url_from_wikidata_id(qid)
            
            if not wikipedia_url:
                logger.debug(f"{qid}: 未能获取Wikipedia URL")
                self._write_empty_file(output_file)
                return False
             
            # 获取Wikipedia内容
            content = self._get_wikipedia_content(qid, wikipedia_url)
            
            if not content:
                logger.debug(f"{qid}: 获取到的内容为空")
                output_file.write_text('', encoding='utf-8')
                return False
            
            # 保存文件
            output_file.write_text(content, encoding='utf-8')
            logger.debug(f"{qid}: 成功获取并保存Wikipedia内容 ({len(content)}字符)")
            
            return True
            
        except Exception as e:
            logger.error(f"{qid}: 获取失败 - {type(e).__name__}: {e}")
            self._write_empty_file(output_file)
            return False

    def _fetch_single_content_local(self, qid: str, output_dir: Path) -> bool:
        """
        本地服务版本：获取单个QID的Wikipedia内容，不改动原始 _fetch_single_content
        """
        output_file = output_dir / f"{qid}.text"

        try:
            # 🔴 核心：通过本地服务取 text
            content, meta = self._get_content_from_local_service(qid)

            if not content:
                logger.debug(f"{qid}: 本地服务返回的内容为空")
                self._write_empty_file(output_file)
                return False

            # 保存内容
            output_file.write_text(content, encoding="utf-8")
            logger.debug(
                f"{qid}: 成功获取并保存本地服务的Wikipedia内容 "
                f"({len(content)}字符, title={meta.get('wikipedia_title')}, url={meta.get('wikipedia_url')})"
            )
            return True

        except Exception as e:
            logger.error(f"{qid}: 本地服务获取失败 - {type(e).__name__}: {e}")
            self._write_empty_file(output_file)
            return False
    
    def _get_content_from_local_service(self, qid: str) -> Tuple[str, Dict]:
        """
        使用本地 Wikidata/Wikipedia 服务，根据 wikidata_id 获取文本内容

        返回:
            text: str，Wikipedia 内容（可能为空串）
            meta: dict，接口返回的 result 部分（含 wikipedia_title/url 等）
        """
        url = os.environ["LOCAL_CRAWL_URL"]
        payload = {"wikidata_id": qid}

        try:
            # 显式关闭代理，避免再被 HTTP_PROXY / ALL_PROXY 劫持
            resp = requests.post(
                url,
                json=payload,
                timeout=30,
                proxies={},
            )
            resp.raise_for_status()
            data = resp.json()

            if not data.get("success"):
                logger.warning(
                    f"{qid}: 本地 wiki 服务返回 success=false, result={data.get('result')}"
                )
                return "", {}

            result = data.get("result") or {}
            text = result.get("text", "") or ""

            if not text:
                logger.warning(f"{qid}: 本地 wiki 服务返回空文本")

            return text, result

        except Exception as e:
            logger.error(f"{qid}: 调用本地 wiki 服务失败 - {type(e).__name__}: {e}")
            return "", {}


    def fetch_wikipedia_for_dag_files_local(self, dag_files: List[str], output_dir: str) -> Dict[str, bool]:
        """
        本地服务版本：为DAG文件批量获取Wikipedia内容
        （保留原来的 fetch_wikipedia_for_dag_files 不动）
        """
        if not os.getenv("LOCAL_CRAWL_URL"):
            return self.fetch_wikipedia_for_dag_files(dag_files, output_dir)

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # 提取需要获取的QID
        origin_qids = self._extract_qids_from_dags(dag_files)
        target_qids = self._skip_wikipedia_files_exists(origin_qids, output_dir)

        skipped = len(origin_qids) - len(target_qids)
        if skipped > 0:
            logger.info(f"[LOCAL] 跳过 {skipped} 个已存在的Wikipedia文件")

        if not target_qids:
            return {}

        logger.info(f"[LOCAL] 开始通过本地服务获取 {len(target_qids)} 个QID的Wikipedia内容")

        results = {}
        max_workers = CONCURRENCY_CONFIG["wikipedia_workers"]

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_qid = {
                executor.submit(self._fetch_single_content_local, qid, output_path): qid
                for qid in target_qids
            }

            completed = 0
            for future in as_completed(future_to_qid):
                qid = future_to_qid[future]
                try:
                    success = future.result()
                    results[qid] = success
                    completed += 1

                    status = "✅" if success else "❌"
                    logger.info(f"{status} [LOCAL {completed}/{len(target_qids)}] {qid}")

                except Exception as e:
                    results[qid] = False
                    completed += 1
                    logger.info(f"❌ [LOCAL {completed}/{len(target_qids)}] {qid} - 异常: {e}")

        success_count = sum(results.values())
        logger.info(f"[LOCAL] Wikipedia获取完成: {success_count}/{len(results)} 成功")
        return results
        
    def _get_wikipedia_content(self, qid: str, wikipedia_url: str) -> str:
        """获取Wikipedia内容（带重试）"""
        max_retries = WIKIPEDIA_CONFIG.get("max_retries", 4)
        retry_delay = WIKIPEDIA_CONFIG.get("retry_delay", 2.0)
        retry_backoff = WIKIPEDIA_CONFIG.get("retry_backoff", 2.0)
        
        page_name = wikipedia_url.split('/wiki/')[-1]
        page_name = unquote(page_name).replace('_', ' ')
        
        for attempt in range(max_retries):
            try:
                # 添加随机延迟，避免被识别为爬虫
                if attempt == 0:
                    time.sleep(random.uniform(0.1, 0.5))
                elif attempt > 0:
                    delay = retry_delay * (retry_backoff ** (attempt - 1))
                    jitter = delay * random.uniform(-0.2, 0.2)
                    time.sleep(delay + jitter)
                
                # 方法1: 通过页面名称
                try:
                    page = wikipedia.page(page_name, auto_suggest=False, redirect=True)
                    return page.content
                    
                except Exception as e1:
                    # 方法2: 通过页面ID
                    page_id = self._extract_page_id(wikipedia_url)
                    
                    if page_id:
                        try:
                            page = wikipedia.page(pageid=page_id, auto_suggest=False, redirect=True)
                            return page.content
                        except Exception as e2:
                            # 方法3: 直接使用MediaWiki API
                            content = self._get_content_via_api(page_name, page_id)
                            if content:
                                return content
                            raise e2
                    else:
                        # 方法3: 直接使用MediaWiki API（无PageID版本）
                        content = self._get_content_via_api(page_name, None)
                        if content:
                            return content
                        raise e1
                        
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.warning(f"{qid}: 内容获取失败 - {type(e).__name__}")
                    return ""
                time.sleep(retry_delay * (retry_backoff ** attempt))
        
        logger.info(f"❌ {qid} 达到最大重试次数，返回空内容")
        return ""
    
    def _get_content_via_api(self, page_title: str, page_id: Optional[str] = None) -> str:
        """
        直接使用MediaWiki API获取页面纯文本内容
        
        Args:
            page_title: 页面标题
            page_id: 页面ID（可选）
            
        Returns:
            页面纯文本内容
        """
        try:
            api_url = "https://en.wikipedia.org/w/api.php"
            
            # 优先使用pageids（更可靠），否则使用titles
            if page_id:
                params = {
                    'action': 'query',
                    'format': 'json',
                    'pageids': page_id,
                    'prop': 'extracts',
                    'explaintext': 1,
                    'exsectionformat': 'plain',
                }
            else:
                params = {
                    'action': 'query',
                    'format': 'json',
                    'titles': page_title,
                    'prop': 'extracts',
                    'explaintext': 1,
                    'exsectionformat': 'plain',
                    'redirects': 1,
                }
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Accept': 'application/json',
            }
            
            response = self.session.get(api_url, params=params, headers=headers, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            if 'query' in data and 'pages' in data['query']:
                pages = data['query']['pages']
                for pid, page_info in pages.items():
                    if pid != '-1' and 'extract' in page_info:
                        return page_info['extract']
            
            return ""
                
        except Exception as e:
            logger.debug(f"直接API获取失败: {type(e).__name__}")
            return ""
    
    def _extract_page_id(self, wikipedia_url: str) -> Optional[str]:
        """从HTML提取页面ID（优化版：使用API优先，HTML解析备用）"""
        
        # 方法1: 使用MediaWiki API（最可靠）
        try:
            page_title = wikipedia_url.split('/wiki/')[-1]
            page_title = unquote(page_title)
            
            api_url = "https://en.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'format': 'json',
                'titles': page_title,
                'redirects': 1
            }
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'application/json',
                'Accept-Language': 'en-US,en;q=0.9',
            }
            
            response = self.session.get(api_url, params=params, headers=headers, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            if 'query' in data and 'pages' in data['query']:
                pages = data['query']['pages']
                for page_id_str, page_info in pages.items():
                    if page_id_str != '-1':
                        return page_id_str
                
        except Exception as e:
            logger.debug(f"API提取PageID失败: {type(e).__name__}")
        
        # 方法2: 从HTML提取（备用方案）
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.9',
                'Accept-Encoding': 'gzip, deflate, br',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1',
                'Sec-Fetch-Dest': 'document',
                'Sec-Fetch-Mode': 'navigate',
                'Sec-Fetch-Site': 'none',
                'Cache-Control': 'max-age=0',
            }
            
            response = self.session.get(wikipedia_url, headers=headers, timeout=15)
            response.raise_for_status()
            
            content = response.text
            
            # 尝试从HTML提取
            # 子方法1: data-mw-articleid
            if 'data-mw-articleid=' in content:
                start = content.find('data-mw-articleid="') + 19
                end = content.find('"', start)
                if start > 18 and end > start:
                    return content[start:end]
            
            # 子方法2: wgArticleId
            if '"wgArticleId":' in content:
                start = content.find('"wgArticleId":') + 14
                end = content.find(',', start)
                if start > 13 and end > start:
                    page_id = content[start:end].strip()
                    if page_id.isdigit():
                        return page_id
            
        except Exception as e:
            logger.debug(f"HTML提取PageID失败: {type(e).__name__}")
        
        return None
    
    def _write_empty_file(self, file_path: Path):
        """写入空文件"""
        try:
            file_path.write_text('', encoding='utf-8')
        except:
            pass

# 单例
_fetcher_instance = None

def get_wikipedia_fetcher() -> WikipediaFetcher:
    """获取Wikipedia获取器单例"""
    global _fetcher_instance
    if _fetcher_instance is None:
        _fetcher_instance = WikipediaFetcher()
    return _fetcher_instance

if __name__ == "__main__":
    # 简单测试
    fetcher = get_wikipedia_fetcher()
    
    # 创建测试DAG
    test_dag = {
        "dag": {
            "nodes": {
                "Q937": {"id": "Q937", "distinguish_set": ["test"]}
            }
        }
    }
    
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(test_dag, f)
        dag_file = f.name
    
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            results = fetcher.fetch_wikipedia_for_dag_files([dag_file], temp_dir)
            print(f"测试结果: {results}")
    finally:
        Path(dag_file).unlink() 