"""
查询 wiki data 的所有关系出现的频数，再排序保存为 json 文件

query:
PREFIX wikibase: <http://wikiba.se/ontology#>
      SELECT ?prop (COUNT(*) AS ?triples)
      WHERE {
        ?propEntity wikibase:directClaim ?prop .
        ?s ?prop ?o .
      }
      GROUP BY ?prop
"""

import json
from wikidata_utils import WikidataClient


query = """
    PREFIX wikibase: <http://wikiba.se/ontology#>
    SELECT ?prop (COUNT(*) AS ?triples)
    WHERE {
        ?propEntity wikibase:directClaim ?prop .
        ?s ?prop ?o .
    }
    GROUP BY ?prop
"""

query = """
SELECT ?prop (COUNT(*) AS ?triples)
WHERE {
  ?s ?prop ?o .
  FILTER(STRSTARTS(STR(?prop), "http://www.wikidata.org/prop/direct/"))
}
GROUP BY ?prop
"""

# client = WikidataClient()
# results = client.execute_sparql(query, timeout=120)

# out_json = {}

# for result in results['results']['bindings']:
#     prop = result['prop']['value']
#     # get prop id
#     prop_id = prop.split('/')[-1]
#     triples_num = result['triples']['value']
#     out_json[prop_id] = triples_num

# # save to json file
# with open('prop_freq.json', 'w') as f:
#     json.dump(out_json, f, indent=4)

# print(f"Saved {len(out_json)} properties to prop_freq.json")

# import matplotlib.pyplot as plt
# import numpy as np
# import json

# with open('prop_freq.json', 'r') as f:
#     out_json = json.load(f)

# # 对于边个数超过2000的，将其值设置为2000
# processed_out_json = {pid: min(int(num), 2000) for pid, num in out_json.items()}

# # 按值排序
# sorted_prop_freq = sorted(processed_out_json.items(), key=lambda x: x[1], reverse=True)

# # 只取频数部分
# freq_values = [v for _, v in sorted_prop_freq]

# # 计算 CDF
# sorted_freq = np.sort(freq_values)  # 升序
# cdf = np.arange(1, len(sorted_freq) + 1) / len(sorted_freq)

# # 绘图
# plt.figure(figsize=(8, 6))
# plt.xscale('log')
# plt.plot(sorted_freq, cdf, marker='.', linestyle='none')
# plt.xlabel('Triples per Property')
# plt.ylabel('Cumulative Probability')
# plt.title('CDF of Property Frequencies')
# plt.grid(True)
# plt.show()
# # save to png
# plt.savefig('prop_freq.png')


# # 仅仅保存出现次数小于 100 的 pid, 若大于它，那么移除
# processed_out_json = {}
# for pid, num in out_json.items():
#     if int(num) < 100:
#         processed_out_json[pid] = int(num)
#     else:
#         processed_out_json[pid] = 0

# # save to json file
# with open('prop_freq_less_than_100.json', 'w') as f:
#     json.dump(processed_out_json, f, indent=4)


# read text file each line , and save to json file
# From https://www.wikidata.org/wiki/Wikidata:Database_reports/List_of_properties/all#cite_note-2
# record property id which counts less than P12464
input_file = "./data/prop_count.text"
out_json = {}

with open(input_file, 'r') as f:
    for line in f:
        prop_id = line.strip()
        out_json[prop_id] = 0

with open('prop_freq_less_than_3M.json', 'w') as f:
    json.dump(out_json, f, indent=4)

print(f"Saved {len(out_json)} properties to prop_freq_less_than_3M.json")