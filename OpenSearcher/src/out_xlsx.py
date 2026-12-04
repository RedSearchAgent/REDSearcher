# 将生成的数据转成 xlsx 提供给标注人员
# 所有数据都在一个文件夹中，所有命名后缀为 json 的文件，每个文件对应一个样本
# 文件内容样例
"""
{
    "dag_file": "./data/v5/dag/Q4408608.json",
    "reasoning_path": [
        [
            "Ancient Greece",
            "culture",
            "sarissophoroi"
        ],
        [
            "Ancient Macedonian army",
            "part of",
            "sarissophoroi"
        ],
        [
            "VE / History of military art",
            "main subject",
            "Ancient Macedonian army"
        ],
        [
            "Parmenion",
            "military branch",
            "Ancient Macedonian army"
        ]
    ],
    "entity_info": {
        "Parmenion": {
            "qid": "Q296233",
            "is_expanded": false,
            "generated_description": null,
            "wikipedia_snippet": "",
            "label": "Parmenion"
        },
        "sarissophoroi": {
            "qid": "Q4408608",
            "is_expanded": true,
            "generated_description": "The sarissophoroi, also known as prodromoi, were a unit of light cavalry that formed part of the Ancient Macedonian army, a key element of the culture of Ancient Greece. Their name translates to \"sarissa bearers,\" and they were known for wielding a long cavalry lance (a type of sarissa) in their role as shock cavalry. This versatile unit was initially used for both scouting and battlefield shock tactics, but later specialized as shock cavalry during the campaigns of Alexander the Great.",
            "wikipedia_snippet": "The sarissophoroi (,  bearers; singular: sarissophoros ), also called prodromoi, were a unit of light cavalry in the ancient Macedonian army.\n\nOverview\nIn the primary sources Arrian mentions that the Macedonian officer Aretes commanded the prodromoi, in the same context Curtius says that Aretes commanded the sarissophoroi. It would appear that the same unit of cavalry was known by both names.\n\nScholarship is divided as to the ethnic composition of the sarissophoroi/prodromoi of the Macedonian army. Most authorities regard the sarissophoroi/prodromoi as being raised from Macedonians. This would parallel the composition of the Athenian prodromoi, who were raised from the thetes, the lowest census class of Athenian citizens. Sekunda, however, gives them an origin from Thrace. Arrian usually differentiates the prodromoi of the Macedonian army from the Paeonian light cavalry, which suggests a fixed ethnic composition. This uncertainty is probably due to the lack of a definite understanding ",
            "label": "sarissophoroi"
        },
        "VE / History of military art": {
            "qid": "Q25379283",
            "is_expanded": false,
            "generated_description": null,
            "wikipedia_snippet": "",
            "label": "VE / History of military art"
        },
        "Ancient Greece": {
            "qid": "Q11772",
            "is_expanded": false,
            "generated_description": null,
            "wikipedia_snippet": "Ancient Greece (Ancient Greek: Ἑλλάς, romanized: Hellás) was a northeastern Mediterranean civilization, existing from the Greek Dark Ages of the 12th–9th centuries BC to the end of classical antiquity (c. 600 AD), that comprised a loose collection of culturally and linguistically related city-states and communities. Prior to the Roman period, most of these regions were officially unified only once under the Kingdom of Macedon from 338 to 323 BC. In Western history, the era of classical antiquity was immediately followed by the Early Middle Ages and the Byzantine period.\nThree centuries after the decline of Mycenaean Greece during the Bronze Age collapse, Greek urban poleis began to form in the 8th century BC, ushering in the Archaic period and the colonization of the Mediterranean Basin. This was followed by the age of Classical Greece, from the Greco-Persian Wars to the death of Alexander the Great in 323 BC, and which included the Golden Age of Athens and the Peloponnesian War. The u",
            "label": "Ancient Greece"
        },
        "Ancient Macedonian army": {
            "qid": "Q2432315",
            "is_expanded": true,
            "generated_description": "The Ancient Macedonian army was one of the most formidable military forces of the ancient world and a key subject in the history of military art. Made into a professional, cohesive fighting force by Philip II, it was famously led by his son, Alexander the Great, in the conquest of the Achaemenid Empire. The army was renowned for its innovative combined arms tactics, which effectively coordinated its heavy infantry phalanx, decisive cavalry units, archers, and siege engines. A key innovation was the introduction of the sarissa, a long two-handed pike that gave its wielder significant advantages. Notable figures such as the general Parmenion served within its ranks.",
            "wikipedia_snippet": "The Kingdom of Macedon possessed one of the greatest armies in the ancient world. It is reputed for the speed and efficiency with which it emerged from Greece to conquer large swathes of territory stretching from Egypt in the west to India in the east. Initially of little account in the Greek world, it was widely regarded as a second-rate power before being made formidable by Philip II, whose son and successor Alexander the Great conquered the Achaemenid Empire in just over a decade's time.\nThe latest innovations in weapons and tactics were adopted and refined by Philip, and he created a uniquely flexible and effective army. By introducing military service as a full-time occupation, Philip was able to drill his men regularly, ensuring unity and cohesion in his ranks. In a remarkably short time, this led to the development of one of what was among the world's finest military machines for the era. Tactical improvements included the latest developments in the deployment of the traditional",
            "label": "Ancient Macedonian army"
        }
    },
    "relation_info": {
        "culture": {
            "label": "culture",
            "description": "The 'culture' relationship connects entities in the knowledge graph."
        },
        "part of": {
            "label": "part of",
            "description": "The 'part of' relationship connects entities in the knowledge graph."
        },
        "main subject": {
            "label": "main subject",
            "description": "The 'main subject' relationship connects entities in the knowledge graph."
        },
        "military branch": {
            "label": "military branch",
            "description": "The 'military branch' relationship connects entities in the knowledge graph."
        }
    },
    "expanded_nodes": [
        "Q2432315",
        "Q4408608"
    ],
    "multi_hop_question": "Within the study of military history, a particular ancient army stands out, having been forged into a professional force by a notable king and later led by his even more famous son to conquer a vast Persian empire. This military force, commanded in part by a distinguished general who served as second-in-command to both the father and son, was renowned for its innovative combined arms tactics. A central element of its infantry's success was the adoption of an exceptionally long, two-handed pike that offered a significant tactical advantage. This army also contained a specific unit of light cavalry, initially tasked with scouting and shock tactics, whose name translates to \"bearers\" of this same type of long pike. What is the name of this cavalry unit, which is also considered a cultural product of the broader northeastern Mediterranean civilization from which this kingdom originated?",
    "multi_hop_answer": "sarissophoroi",
    "answer_qid": "Q4408608",
    "dot_format": "digraph ReasoningDAG {\n  rankdir=TB;\n  node [shape=box, style=filled];\n\n  \"Q4408608\" [label=\"sarissophoroi\", fillcolor=lightgreen];\n  \"Q2432315\" [label=\"Ancient Macedonian army\", fillcolor=white];\n  \"Q11772\" [label=\"Ancient Greece\", fillcolor=lightgray];\n  \"Q25379283\" [label=\"VE / History of military art\", fillcolor=lightgray];\n  \"Q296233\" [label=\"Parmenion\", fillcolor=lightgray];\n\n  \"Q11772\" -> \"Q4408608\" [label=\"culture\"];\n  \"Q2432315\" -> \"Q4408608\" [label=\"part of\"];\n  \"Q25379283\" -> \"Q2432315\" [label=\"main subject\"];\n  \"Q296233\" -> \"Q2432315\" [label=\"military branch\"];\n}",
    "entity_descriptions": {
        "Parmenion": null,
        "sarissophoroi": "The sarissophoroi, also known as prodromoi, were a unit of light cavalry that formed part of the Ancient Macedonian army, a key element of the culture of Ancient Greece. Their name translates to \"sarissa bearers,\" and they were known for wielding a long cavalry lance (a type of sarissa) in their role as shock cavalry. This versatile unit was initially used for both scouting and battlefield shock tactics, but later specialized as shock cavalry during the campaigns of Alexander the Great.",
        "VE / History of military art": null,
        "Ancient Greece": null,
        "Ancient Macedonian army": "The Ancient Macedonian army was one of the most formidable military forces of the ancient world and a key subject in the history of military art. Made into a professional, cohesive fighting force by Philip II, it was famously led by his son, Alexander the Great, in the conquest of the Achaemenid Empire. The army was renowned for its innovative combined arms tactics, which effectively coordinated its heavy infantry phalanx, decisive cavalry units, archers, and siege engines. A key innovation was the introduction of the sarissa, a long two-handed pike that gave its wielder significant advantages. Notable figures such as the general Parmenion served within its ranks."
    }
}
"""
# 需要保存为几个 column, 分别是 dag_file, question, answer, reasoning_graph, entity_descriptions
# 对应原始内容的解析逻辑是， dot_format 是 reasoning_graph， entity_descriptions 用 k :v \n\n 拼接

import os
import json
import pandas as pd


query_dir = './data/v6/final_query'
old_output_path = './data/v6_1011_qa.xlsx'
output_path = './data/v6_1013_qa.xlsx'


def parse_query_dir(query_dir):
    output = []
    for fname in os.listdir(query_dir):
        if fname.endswith(".json"):
            with open(os.path.join(query_dir, fname), "r", encoding="utf-8") as f:
                data = json.load(f)
                output.append(data)
    return output


def map_data_to_xlsx(data):
    return {
        "dag_file": data["dag_file"],
        "question": data["multi_hop_question"],
        "answer": data["multi_hop_answer"],
        "reasoning_graph": data["dot_format"],
        "entity_descriptions": "\n\n".join([f"{k}: {v}" for k, v in data["entity_descriptions"].items()])
    }


def main():
    data = parse_query_dir(query_dir)
    xlsx_data = [map_data_to_xlsx(d) for d in data]
    
    # 如果 old_output_path 存在，按照旧文件的顺序排序
    if os.path.exists(old_output_path):
        old_df = pd.read_excel(old_output_path)
        old_dag_files = old_df['dag_file'].tolist()
        
        # 创建 dag_file 到数据的映射
        data_dict = {item['dag_file']: item for item in xlsx_data}
        
        # 先添加旧文件中已存在的样本（按旧文件顺序）
        ordered_data = []
        for dag_file in old_dag_files:
            assert dag_file in data_dict, f"dag_file {dag_file} not found in data_dict"
            if dag_file in data_dict:
                ordered_data.append(data_dict[dag_file])
        
        print(f"The length of old_df is {len(old_df)}")
        print(f"The length of xlsx_data is {len(xlsx_data)}")
        
        # 再添加新增的样本
        existing_dag_files = set(old_dag_files)
        for item in xlsx_data:
            if item['dag_file'] not in existing_dag_files:
                ordered_data.append(item)
        
        df = pd.DataFrame(ordered_data)
        print(f"The length of ordered_data is {len(ordered_data)}")
    else:
        df = pd.DataFrame(xlsx_data)
    
    df.to_excel(output_path, index=False)

main()






