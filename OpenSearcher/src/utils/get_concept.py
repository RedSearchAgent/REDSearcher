"""
查询 wiki data 所有子概念，将其 label 和 qid 保存到一个 json 文件中


PREFIX wd:  <http://www.wikidata.org/entity/>
    PREFIX wdt: <http://www.wikidata.org/prop/direct/>

    SELECT ?qid ?item WHERE {
      VALUES ?root { wd:Q151885  wd:Q7048977  wd:Q7184903 }
      ?item wdt:P279+ ?root .  # 直接查子类关系
      BIND(STRAFTER(STR(?item), "entity/") AS ?qid)
    }
"""

import json
from wikidata_utils import WikidataClient


query = """
  PREFIX wd:  <http://www.wikidata.org/entity/>
  PREFIX wdt: <http://www.wikidata.org/prop/direct/>
  PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

  SELECT ?qid ?item ?itemLabel WHERE {
    VALUES ?root { wd:Q151885  wd:Q7048977  wd:Q7184903 }
    ?item wdt:P279+ ?root .
    ?item rdfs:label ?itemLabel .
    BIND(STRAFTER(STR(?item), "entity/") AS ?qid)
  }
"""

client = WikidataClient()
results = client.execute_sparql(query)

out_json = {}
# 只保留有 qid 的 实体的 qid：itemLabel 映射
for result in results['results']['bindings']:
    qid = result['qid']['value']
    label = result['itemLabel']['value']
    out_json[qid] = label

# 保存到 json 文件
with open('concept.json', 'w') as f:
    json.dump(out_json, f, ensure_ascii=False, indent=4)