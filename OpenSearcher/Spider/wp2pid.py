import os
import requests
from lxml import html
import time

proxy_url = os.getenv("PROXY_URL")

proxies = {
    'http': proxy_url,
    'https': proxy_url  # HTTPS请求也使用这个代理
}

delay = 0.8  # 请求间隔时间，单位为秒


def get_wikidata_url(wikipedia_url):
    """
    从Wikipedia页面获取对应的Wikidata URL
    
    Args:
        wikipedia_url (str): Wikipedia页面的URL
        
    Returns:
        str: Wikidata URL，如果找不到则返回None
    """
    retry_count = 3
    for _ in range(retry_count):
        try:
            # 发送请求获取页面内容
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(wikipedia_url, headers=headers, proxies=proxies)
            time.sleep(delay)
            response.raise_for_status()
            
            # 解析HTML
            tree = html.fromstring(response.content)
            
            # 使用XPath查找Wikidata链接
            wikidata_elements = tree.xpath('//*[@id="t-wikibase"]/a')
            
            if wikidata_elements:
                wikidata_url = wikidata_elements[0].get('href')
                return wikidata_url
            else:
                return None
        except requests.RequestException as e:
            print(f"请求错误: {e}, Retrying...")
        except Exception as e:
            print(f"解析错误: {e}, Retrying...")
    

def get_wikidata_id(wikipedia_url):
    """
    从Wikipedia页面获取对应的Wikidata ID
    
    Args:
        wikipedia_url (str): Wikipedia页面的URL
        
    Returns:
        str: Wikidata ID，如果找不到则返回None
    """
    wikidata_url = get_wikidata_url(wikipedia_url)
    if wikidata_url:
        # 提取Wikidata ID
        return wikidata_url.split('/')[-1]
    return None



# 使用示例
if __name__ == "__main__":
    import json
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import logging
    from tqdm import tqdm

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    input_file = './data/wikipedia_20231101_en_20w.jsonl'
    jsonl_data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            jsonl_data.append(json.loads(line.strip()))

    logging.info(f"Loaded {len(jsonl_data)} entries from {input_file}")
    
    # example
    # case = {
    #     "id": "12",
    #     "url": "https://en.wikipedia.org/wiki/Anarchism",
    #     "title": "Anarchism",
    #     "text": "xxxx"
    # }

    # for case in jsonl_data, extract wikidata id according to wikipedia url
    # multithreaded

    results = []

    with ThreadPoolExecutor(max_workers=28) as executor:
        futures = {executor.submit(get_wikidata_id, case['url']): case for case in jsonl_data}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            case = futures[future]
            try:
                wikidata_id = future.result()
                if wikidata_id:
                    results.append({
                        'id': case['id'],
                        'url': case['url'],
                        'title': case['title'],
                        'wikidata_id': wikidata_id
                    })
            except Exception as e:
                logging.error(f"Error processing {case['url']}: {e}")
    
    # Save results to a new JSONL file
    output_file = './data/wikipedia_20231101_en_20w_qid.jsonl'
    with open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    logging.info(f"Results saved to {output_file}")
    logging.info(f"Total {len(results)} results processed.")
