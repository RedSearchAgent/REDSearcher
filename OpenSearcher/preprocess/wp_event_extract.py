
import argparse
from async_api import request_calls, logger
from utils import read_jsonl
from prompt import EVENT_EXTRACT_PROMPT
import json


def load_data(input_file, repeat_num=1, test=False, args=None):
    data_list = []
    cnt = 0
    items = read_jsonl(input_file)

    for item in items:
        for i in range(repeat_num):
            data_list.append(item)

        cnt += 1
        if cnt % 10000 == 0:
            logger.info(f"Loaded {cnt} samples from {input_file} with {repeat_num} times repeat")

        if test and cnt >= 20:
            break

    logger.info(f"Loaded {cnt} samples from {input_file} with {repeat_num} times repeat")

    return data_list

def post_filter(response):
    x = json.loads(response)
    print(x)
    return response.strip()
    

def question_extract_chat_parse(args, sample):
    # user_prompt = EVENT_EXTRACT_PROMPT.format(
    #     target_entity=sample[args.target_enitity],
    #     wikipedia_text=sample[args.question_key]
    # )
    user_prompt = EVENT_EXTRACT_PROMPT % (sample[args.target_enitity], sample[args.question_key])
    messages = []
    messages.append({
        "role": "user",
        "content": user_prompt,
    })

    return messages


    

def run():
    args = parser.parse_args()
    request_calls(args, parse_input_func=question_extract_chat_parse, concurrency=args.concurrency, input_load_func=load_data, post_func=post_filter)


if __name__ == "__main__":
    # for test

    parser = argparse.ArgumentParser()
    # ---------input load / output save settings---------
    parser.add_argument("--input_file", type=str, default="./test.jsonl", help="Input file containing samples to be processed")
    parser.add_argument("--repeat_load_n", type=int, default=1, help="Number of times to repeat each sample")
    parser.add_argument("--output_file", type=str, default="./test_event.jsonl", help="Output file to store the results")
    parser.add_argument("--failed_output_file", type=str, default=None, help="Output file to store the results")
    parser.add_argument("--test", action="store_true", default=False, help="Whether to run in test mode, only process 20 samples")
    # parser.add_argument("--test", default=True, help="Whether to run in test mode, only process 20 samples")

    # ---------input parse settings---------
    parser.add_argument("--target_enitity", type=str, default="title", help="Key of the prompt in the input data")
    parser.add_argument("--question_key", type=str, default="text", help="Key of the prompt in the input data")
    parser.add_argument("--out_key", type=str, default="events", help="Key of the output")

    # ---------API settings---------
    # # for vllm/sglang

    parser.add_argument("--urls", type=str, nargs="+", required=True, help="List of URLs to send the requests")
    parser.add_argument("--mode", type=str, default="vllm", help="Mode of the input data, tgi or chat")
    parser.add_argument("--model", type=str, default="nginx", help="Model path, need for vllm")
    parser.add_argument("--concurrency", type=int, default=100, help="Number of concurrent requests to be sent")

    
    # ---------generation settings---------
    parser.add_argument("--max_new_tokens", type=int, default=7144, help="Max number of tokens to generate")
    parser.add_argument("--max_tokens", type=int, default=7144, help="Max number of tokens to generate")
    # random params
    parser.add_argument("--do_sample", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=1024, help="Seed for random sampling")
    parser.add_argument("--temperature", type=float, default=0.9, help="temperature decoding")
    parser.add_argument("--top_p", type=float, default=0.9, help="top p params")
    
    run()

