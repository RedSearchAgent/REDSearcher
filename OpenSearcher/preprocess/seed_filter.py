"""
Skip seed items:
 1> too long or too short description text (100 - 8000);
 2> title match some patterns (List of, Index of, (disambiguation), Wikipedia:、Help:、Template:、Category:、Talk:、File:);
 3> abstract concept and theoretical entity (e.g., "Love", "Happiness", "Democracy");
 4> administration and meta pages (e.g., "Wikipedia:About", "Wikipedia:Help", "Wikipedia:Community Portal");

"""

import json
import argparse
import re

from functools import partial
from utils import read_jsonl, write_jsonl, tokenize_and_count
from prompt import TITLE_SKIP_PROMPT
from async_api import request_calls, logger



def wikipedia_items_load(input_file):
    """
    Load Wikipedia items from a JSONL file, repeating each item `repeat_num` times.
    """
    items = read_jsonl(input_file)

    logger.info(f"Loaded {len(items)} samples from {input_file}")

    return items


def llm_fake_load(items, input_file=None, repeat_num=1, test=False, args=None):

    return items


def post_filter(response):
    response = response.strip()
    if response == "Save":
        return response
    elif response == "Skip":
        return response
    else:
        logger.warning(f"Unexpected response: {response}")
        return "Skip"  # Default to Skip for unexpected responses



def skip_by_length(items, text_key, min_length=100, max_length=8000):
    """
    Skip items with text length not in [min_length, max_length].
    """
    # use tokenize_and_count
    saved_items = []

    text_list = [item[text_key] for item in items if text_key in item]
    counts = tokenize_and_count(text_list)
    for item, count in zip(items, counts):
        if min_length <= count <= max_length:
            saved_items.append(item)
    return saved_items


def skip_by_title_patterns(items, title_key):
    """
    Skip items with titles matching certain patterns.
    """
    patterns = [
        r'List of .*',
        r'Index of .*',
        r'\(disambiguation\)',
        r'^Wikipedia:.*',
        r'^Help:.*',
        r'^Template:.*',
        r'^Category:.*',
        r'^Talk:.*',
        r'^File:.*'
    ]
    
    regex = re.compile('|'.join(patterns), re.IGNORECASE)
    
    saved_items = [item for item in items if title_key in item and not regex.search(item[title_key])]
    return saved_items


def llm_messages(args, sample):
    user_prompt = TITLE_SKIP_PROMPT % (sample[args.title_key])
    messages = []
    messages.append({
        "role": "user",
        "content": user_prompt,
    })

    return messages


def skip_by_llm(args, items):
    """
    Skip items with abstract concepts and theoretical entities.
    """
    input_load_func = partial(llm_fake_load, items)
    request_calls(args, parse_input_func=llm_messages, concurrency=args.concurrency, input_load_func=input_load_func, post_func=post_filter)




def main():
    args = parser.parse_args()

    items = wikipedia_items_load(args.input_file)
    logger.info(f"Loaded {len(items)} items from {args.input_file}")

    # Step 1: Skip by length
    items = skip_by_length(items, args.text_key, args.min_length, args.max_length)
    logger.info(f"After length filter, {len(items)} items remain.")

    # Step 2: Skip by title patterns
    items = skip_by_title_patterns(items, args.title_key)
    logger.info(f"After title pattern filter, {len(items)} items remain.")

    # Step 3: Skip by abstract concepts
    skip_by_llm(args, items)

    # load llm output and skip out_key equals "Skip"
    llm_items = read_jsonl(args.output_file)
    items = [item for item in llm_items if item[args.out_key] != "Skip"]
    logger.info(f"After LLM filter, {len(items)} items remain.")

    # Save the filtered items
    write_jsonl(items, args.final_output_file)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter seed items from Wikipedia JSONL files.")
    parser.add_argument('--input_file', default='./data/wikipedia_20231101_en_20w.jsonl', help='Path to the input JSONL file.')
    parser.add_argument('--title_key', default='title', help='Path to save the filtered output JSONL file.')
    parser.add_argument('--text_key', default='text', help='Key for the text field in the JSONL items.')
    parser.add_argument('--out_key', default='llm_judge', help='Key for the output field in the JSONL items.')
    parser.add_argument('--output_file', default='./data/seed_filter/wikipedia_20231101_en_20w_llmf.jsonl', help='Path to save the llm response JSONL file.')
    parser.add_argument('--failed_output_file', default='', help='Path to save the failed llm items.')
    parser.add_argument('--final_output_file', default='./data/seed_filter/wikipedia_20231101_en_20w_filter.jsonl', help='Path to save the filtered output JSONL file.')
    parser.add_argument('--min_length', type=int, default=100, help='Minimum length of description text.')
    parser.add_argument('--max_length', type=int, default=8000, help='Maximum length of description text.')
    # ---------API settings---------
    # # for vllm/sglang
    parser.add_argument("--urls", type=str, nargs="+", required=True, help="List of URLs to send the requests")
    parser.add_argument("--mode", type=str, default="vllm", help="Mode of the input data, tgi or chat")
    parser.add_argument("--model", type=str, default="nginx", help="Model path, need for vllm")
    parser.add_argument("--concurrency", type=int, default=200, help="Number of concurrent requests to be sent")
    parser.add_argument("--test", action="store_true", default=False, help="Whether to run in test mode, only process 20 samples")

    main()