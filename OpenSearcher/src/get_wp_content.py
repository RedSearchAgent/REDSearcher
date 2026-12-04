import os
import json
import re
import urllib.parse
from bs4 import BeautifulSoup

import sys
import os


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from Spider.pid2wp import get_wikipedia_url_from_wikidata_id
from Spider.get_wp_page import get_wikidata_html_page

import wikipedia
import requests
from config import get_proxy_config

session = requests.Session()
session.proxies.update(get_proxy_config())
wikipedia.wikipedia.requests = session


def get_page_id_from_html(wikipedia_url):
    try:
        response = requests.get(wikipedia_url)
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # 方法1：从body标签的data-mw-articleid属性获取
        body = soup.find('body')
        if body and body.get('data-mw-articleid'):
            return body.get('data-mw-articleid')
        
        # 方法2：从JavaScript变量中提取
        scripts = soup.find_all('script')
        for script in scripts:
            if script.string and 'wgArticleId' in script.string:
                match = re.search(r'"wgArticleId":(\d+)', script.string)
                if match:
                    return match.group(1)
        
        # 方法3：从edit链接中提取
        edit_links = soup.find_all('a', href=re.compile(r'action=edit'))
        for link in edit_links:
            href = link.get('href')
            if 'pageid=' in href:
                match = re.search(r'pageid=(\d+)', href)
                if match:
                    return match.group(1)
                    
    except Exception as e:
        print(f"Error extracting page ID: {e}")
    
    return None



# 遍历  ./data/v2/dag 中的json， 如 dag_Q937.json
# 然后将 其 nodes 中 所有 distinguish_set 不为空的节点id 全部拿到
# 再获取 wiki_pedia 的url，再调用 get_wikidata_html_page 获取html内容，再保存到 ./data/v2/wiki_pedia 中

target_qids = []

for file in os.listdir("./data/v2/dag"):
    if file.endswith(".json"):
        with open(os.path.join("./data/v2/dag", file), "r") as f:
            data = json.load(f)
            for node in data['dag']["nodes"].values():
                if node["distinguish_set"]:
                    target_qids.append(node["id"])

print(target_qids)

for qid in target_qids:
    output_file = os.path.join("./data/v2/wiki_pedia", f"{qid}.text")
    if os.path.exists(output_file):
        print(f"✅ {qid} 已存在")
        # check if the file is not empty
        if os.path.getsize(output_file) == 0:
            print(f"❌ {qid} 为空, 重新获取内容")
        else:
            print(f"✅ {qid} 不为空")
            continue

    wikipedia_url = get_wikipedia_url_from_wikidata_id(qid)
    if wikipedia_url:
        html_content = get_wikidata_html_page(wikipedia_url)
        
        try:
            try:
                # 从URL提取页面名称
                wp_name = wikipedia_url.split('en.wikipedia.org/wiki/')[-1]
                wp_name = urllib.parse.unquote(wp_name)
                wp_name = wp_name.replace('_', ' ')
                
                # 尝试获取页面
                page = wikipedia.page(wp_name)
            except Exception as e:
                print('title error, try from id')
                page_id = get_page_id_from_html(wikipedia_url)
                page = wikipedia.page(pageid=page_id)
            
        except Exception as e:
            print(f"Error getting page content for {qid}: {e}")
            continue
        

        with open(os.path.join("./data/v2/wiki_pedia", f"{qid}.text"), "w") as f:
            if page:
                f.write(page.content)
            else:
                print(f"No page content found for {qid}")
                f.write('')
    else:
        print(f"No wikipedia url found for {qid}")
        with open(os.path.join("./data/v2/wiki_pedia", f"{qid}.text"), "w") as f:
            f.write('')






