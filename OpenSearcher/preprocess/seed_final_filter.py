"""
现在需要构造种子数据，数据来源有两处：
1. head -1 ./data/wikipedia_20231101_en_20w_qid.jsonl
{"id": "17213620", "url": "https://en.wikipedia.org/wiki/Cell%20Block%20Tango", "title": "Cell Block Tango", "wikidata_id": "Q17083080"}
2. head -1 ./data/seed_filter/wikipedia_20231101_en_20w_llmf.jsonl
{"id": "29764741", "url": "https://en.wikipedia.org/wiki/Michael%20Hemann", "title": "Michael Hemann", "text": "Michael Timotee Hemann (born 1971) is an American cancer geneticist and associate professor in the David H. Koch Institute for Integrated Cancer Research at the Massachusetts Institute of Technology. The research in Hemann's laboratory focuses on identification and characterization of genes involved in tumor formation, cancer progression, and chemotherapeutic response.\n\nMichael Hemann was born in Evanston, Illinois, in 1971, but grew up in Shaker Heights, Ohio. He attended Wesleyan University for college, eventually graduating with a bachelor’s degree in molecular biology and biochemistry in 1993. He went on to receive his Ph.D. in human genetics from Johns Hopkins University School of Medicine in 2001. His thesis work was conducted in Carol Greider's lab. His work as a graduate student primarily focused on testicular atrophy and he spent a majority of his time observing mouse testicles in part to understand the correlation between telomere length, life span, penile measurements, and cancer risk. \n\nIn his free time Michael Hemann enjoys playing the base (alone), attending reruns of his favorite Broadway musical Cats, and listening to German Schlager songs. During his postdoctoral studies he was briefly a member of a scientist-formed group named \"weapons of mouse-destruction\" but the group tragically broke up due to him only wanting to play songs from the musical Cats.\n\nPublications\n\nReferences \n\nAmerican geneticists\nLiving people\nMassachusetts Institute of Technology faculty\n1971 births\nScientists from Cleveland\nPlace of birth missing (living people)", "llm_judge": "Save"}


我需要你按照 wikipedia_20231101_en_20w_llmf.jsonl 的 url 作为 key， 把 wikipedia_20231101_en_20w_qid.jsonl 中的 wikidata_id 给 join 到当前json中。

然后，把这个json给分成两份保存，一个保存的jsonl格式为：
{"qid": wikidata_id, "wikipedia_url": url, "wikipedia_title": title}

一个保存为wikidata_id对应的值，假设为qid，文件名则为 {qid}.text, 内容就是 "text" 的值。有多少个 json 就保存多少个文件。

"""

import json
import os


def pass_text_words(text, min=200, max=8000):
    """
    """
    # 按照空格切词
    words = [token for token in text.split(' ') if token.strip()]
    if len(words) < min or len(words) > max:
        return False
    return True

def main():
    with open('./data/wikipedia_20231101_en_20w_qid.jsonl', 'r') as f:
        qid_data = [json.loads(line) for line in f]

    with open('./data/seed_filter/wikipedia_20231101_en_20w_llmf.jsonl', 'r') as f:
        llmf_data = [json.loads(line) for line in f]

    qid_data_dict = {item['url']: item for item in qid_data}
    llmf_data_dict = {item['url']: item for item in llmf_data}
    to_pop_urls = set()

    for url, item in llmf_data_dict.items():
        if url in qid_data_dict:
            item['qid'] = qid_data_dict[url]['wikidata_id']
        else:
            to_pop_urls.add(url)
    
    for url in to_pop_urls:
        llmf_data_dict.pop(url)
    print(f"After join qid, there are {len(llmf_data_dict)} items")
    # filter the data by text words
    to_pop_urls = set()
    for url, item in llmf_data_dict.items():
        if not pass_text_words(item['text']):
            to_pop_urls.add(url)
    
    for url in to_pop_urls:
        llmf_data_dict.pop(url)
    print(f"After filter by text words, there are {len(llmf_data_dict)} items")
    
    # split the data into two parts
    for url, item in llmf_data_dict.items():
        qid = item['qid']
        with open(f'./data/v3/wiki_pedia/{qid}.text', 'w') as f:
            f.write(item['text'])
    
    with open('./data/v3/wikipedia_20231101_en_20w_llmf_with_qid.jsonl', 'w') as f:
        for item in llmf_data_dict.values():
            new_item = {
                "qid": item['qid'],
                "wikipedia_url": item['url'],
                "wikipedia_title": item['title']
            }
            json.dump(new_item, f, ensure_ascii=False)
            f.write('\n')

if __name__ == "__main__":
    main()