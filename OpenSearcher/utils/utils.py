import json
import logging
import random
import numpy as np
import matplotlib.pyplot as plt
import numpy as np



logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')


def read_jsonl(file_path, log_freq=10000):
    data = []
    cnt = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        line = f.readline()
        while line:
            try:
                data.append(json.loads(line.strip()))
            except json.JSONDecodeError as e:
                logger.error(f"Error decoding JSON on line {cnt + 1}: {e}")
            cnt += 1
            line = f.readline()

            if cnt % log_freq == 0:
                logger.info(f"Read {cnt} lines from {file_path}")
    logger.info(f"Total {cnt} lines read from {file_path}")

    return data


def write_jsonl(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            try:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
            except TypeError as e:
                logger.error(f"Error writing JSON: {e}")
    logger.info(f"Wrote {len(data)} items to {file_path}")


def get_random_items(input_list, target_count):
    assert len(input_list) >= target_count, "Input list must have at least as many items as target count"
    indices = random.sample(range(len(input_list)), target_count)
    sample_data = [input_list[i] for i in indices]

    return sample_data


def tokenize_and_count(text_list):
    counts = []
    for text in text_list:
        tokens = [t for t in text.split() if t]
        counts.append(len(tokens))
    return counts


def plot_cdf(counts,
             title="Token Count CDF",
             xlabel="Number of Tokens",
             ylabel="Cumulative Probability",
             save_path=None):
    """
    画 CDF，并可选择把图保存为文件。

    save_path : str or None
        若给出，则把图保存到该路径（支持 png/pdf/svg/jpg 等，
        由扩展名自动决定格式）。None 时仅显示。
    """
    counts_sorted = np.sort(counts)
    cdf = np.arange(1, len(counts_sorted) + 1) / len(counts_sorted)

    plt.figure(figsize=(6, 4))
    plt.plot(counts_sorted, cdf, marker='.', linestyle='-', color='steelblue')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"CDF saved to {save_path}")
    else:
        plt.show()





if __name__ == "__main__":
    # # -----------Sample 20w items from Wikipedia JSONL files----------------
    # input_file = './data/wikipedia_20231101_en.jsonl'
    # output_file = './data/wikipedia_20231101_en_20w.jsonl'

    # input_data = read_jsonl(input_file)
    # sample_data = get_random_items(input_data, 200000)
    # write_jsonl(sample_data, output_file)

    # input_file = './data/wikipedia_20231101_zh.jsonl'
    # output_file = './data/wikipedia_20231101_zh_20w.jsonl'
    # input_data = read_jsonl(input_file)
    # sample_data = get_random_items(input_data, 200000)
    # write_jsonl(sample_data, output_file)


    # -----------Plot CDF of token counts----------------
    input_file = './data/wikipedia_20231101_en_20w.jsonl'
    input_data = read_jsonl(input_file)
    text_list = [item['text'] for item in input_data if 'text' in item]
    counts = tokenize_and_count(text_list)
    save_path = './data/wikipedia_en_20w_token_count_cdf.png'
    plot_cdf(counts, save_path=save_path)
