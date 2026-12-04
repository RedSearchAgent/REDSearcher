import requests
import json
import os

SPARQL_ENDPOINT = os.getenv("SPARQL_ENDPOINT")

def query_single_qid_count_v2(qid, endpoint=SPARQL_ENDPOINT):
    """
    修正版本的单个QID查询
    """
    # 尝试最简单的查询格式
    sparql_query = f"""
    SELECT (COUNT(*) AS ?count) WHERE {{
        {{ <http://www.wikidata.org/entity/{qid}> ?p ?o }}
        UNION
        {{ ?s ?p <http://www.wikidata.org/entity/{qid}> }}
    }}
    """
    
    try:
        # 先尝试POST
        response = requests.post(
            endpoint,
            data={
                'query': sparql_query.strip(),
                'format': 'json'
            },
            headers={'Content-Type': 'application/x-www-form-urlencoded'}
        )
        
        if response.status_code != 200:
            # 如果POST失败，尝试GET
            response = requests.get(
                endpoint,
                params={
                    'query': sparql_query.strip(),
                    'format': 'json'
                }
            )
        
        response.raise_for_status()
        data = response.json()
        
        if 'results' in data and 'bindings' in data['results'] and len(data['results']['bindings']) > 0:
            count = int(data['results']['bindings'][0]['count']['value'])
            return qid, count
        else:
            return qid, 0
            
    except Exception as e:
        print(f"查询 {qid} 时出错: {e}")
        return qid, 0

def query_qid_counts_sequential(qid_list, endpoint=SPARQL_ENDPOINT):
    """
    顺序查询多个QID
    """
    results = {}
    
    for i, qid in enumerate(qid_list):
        print(f"查询进度: {i+1}/{len(qid_list)} - {qid}")
        qid_result, count = query_single_qid_count_v2(qid, endpoint)
        results[qid_result] = count
        
        # 添加小延迟避免服务器压力
        import time
        time.sleep(0.1)
    
    return results


# 使用示例
qid_list = ['Q7478116', 'Q92683385', 'Q113269433', 'Q45826189', 'Q29259839']  # 替换为您的QID列表

for qid in qid_list:
    print(query_single_qid_count_v2(qid))