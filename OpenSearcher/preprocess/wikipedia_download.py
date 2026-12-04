from datasets import load_dataset, Dataset

in_out_pairs = [["20231101.en", "wikipedia_20231101_en.jsonl"], ["20231101.zh",  "wikipedia_20231101_zh.jsonl"]]
# 加载流式 Wikipedia 数据集（英文版）

for in_f, out_f in in_out_pairs:
    ds = load_dataset("wikimedia/wikipedia", in_f, streaming=True)

    samples = []
    for i, ex in enumerate(ds["train"]):
        samples.append(ex)

    # 转换为本地 Dataset 并保存为 Arrow 格式
    ds_local = Dataset.from_list(samples)
    ds_local.to_json(out_f, lines=True)
    print(f"Saved {len(samples)} samples to {out_f}")