import requests
from lxml import html
from urllib.parse import urljoin

def get_wikipedia_url_from_wikidata(wikidata_url):
    """
    从 Wikidata 页面提取英文 Wikipedia 链接（改进版）
    """

    retry = 5

    for i in range(retry):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.get(wikidata_url, headers=headers)
            response.raise_for_status()
            
            tree = html.fromstring(response.content)
            # 先定位到 Wikipedia 组节点，然后在其内部查找英文链接
            xpath_query = '//div[@id="wb-item-{qid}"]/div[2]/div[2]//span[@class="wikibase-sitelinkview-page" and @lang="en"]'.format(qid=wikidata_url.split('/')[-1])  
            
            span_elements = tree.xpath(xpath_query)
            
            if not span_elements:
                print("未找到英文 Wikipedia 链接")
                return None
            
            span_element = span_elements[0]
            link_elements = span_element.xpath('.//a')
            
            if not link_elements:
                print("在找到的 span 元素中未找到链接")
                return None
            
            wikipedia_url = link_elements[0].get('href')
            
            if wikipedia_url and not wikipedia_url.startswith('http'):
                wikipedia_url = urljoin('https://en.wikipedia.org', wikipedia_url)
            
            return wikipedia_url
            
        except Exception as e:
            print(f"错误: {e}")
            continue
    
    return None


def get_wikipedia_url_from_wikidata_id(wikidata_id):
    """
    通过 Wikidata ID 获取英文 Wikipedia 链接
    
    Args:
        wikidata_id (str): Wikidata ID (例如: "Q21188155")
        
    Returns:
        str: Wikipedia 页面的 URL，如果未找到则返回 None
    """
    wikidata_url = f"https://www.wikidata.org/wiki/{wikidata_id}"
    return get_wikipedia_url_from_wikidata(wikidata_url)


if __name__ == "__main__":
    # 直接传入完整的 Wikidata URL
    wikidata_url = "https://www.wikidata.org/wiki/Q21188155"
    wikipedia_url = get_wikipedia_url_from_wikidata(wikidata_url)
    
    if wikipedia_url:
        print(f"找到的 Wikipedia URL: {wikipedia_url}")
    else:
        print("未找到 Wikipedia URL")
    
    # 传入 Wikidata ID
    wikidata_ids = ["Q191838", "Q21188155", "Q780394", "Q21712134"]

    for wikidata_id in wikidata_ids:
        print(f"处理 Wikidata ID: {wikidata_id}")
        wikipedia_url = get_wikipedia_url_from_wikidata_id(wikidata_id)
        
        if wikipedia_url:
            print(f"找到的 Wikipedia URL: {wikipedia_url}")
        else:
            print("未找到 Wikipedia URL")
