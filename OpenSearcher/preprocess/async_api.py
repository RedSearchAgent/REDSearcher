import aiohttp
import asyncio
import jsonlines
import multiprocessing
import tqdm.asyncio
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')


def get_response_content(args, response_json):
    if args.mode == "gemini":
        return response_json["candidates"][0]["content"]['parts'][0]['text']
    else:
        return response_json["choices"][0]["message"]['content']


async def fetch(sample, args, url, headers, post_request, writer, semaphore, ver_func=None, post_func=None, failed_writer=None, rule_func=None):
    retry_times = 0
    
    if rule_func:
        response_content = rule_func(args, sample)
        if response_content and post_func:
            response_content = post_func(response_content)
        
        if response_content:
            out_sample = {**sample, args.out_key: response_content}
            writer.write(out_sample)
            return
    
    while retry_times <= 6:
        try:
            async with semaphore:
                # Create a new session for each request
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
                    # Remove `sample` from post_request to avoid sending it in the payload
                    request_data = post_request.copy()
                    
                    async with session.post(url, headers=headers, json=request_data) as response:
                        response_json = await response.json()
                        response_content = get_response_content(args, response_json)
                        
                        if ver_func:
                            ver_func(response_content)
                        if post_func:
                            response_content = post_func(response_content)
                        out_sample = {**sample, args.out_key: response_content}
                        writer.write(out_sample)
                        return
        except Exception as e:
            logger.error(f'Error occurred: {e}')
            await asyncio.sleep(1)
            retry_times += 1

    # If retries exceed the limit, save to failed output file
    if failed_writer:
        failed_writer.write(sample)
        logger.info("Retry failed 6 times, save failed sample")


# support VLLM OpenAI’s Completions
# https://docs.vllm.ai/en/v0.6.0/serving/openai_compatible_server.html
# support SGLang
def wrap_chat_request(args, sample, parse_input_func):
    kwargs = vars(args)
    params = {
        "messages": parse_input_func(args, sample),
        "max_tokens": kwargs.get("max_tokens", 2048),
        "stream": False,
        "seed": None,
        "stop": ['<|user|>', '<|endoftext|>']
    }
    
    if args.mode == "vllm" or args.mode == "sglang" or args.mode == "chat":
        params["model"] = args.model
    
    
    if kwargs.get("do_sample", True):
        params.update({
            "temperature": kwargs.get("temperature", 0.9), 
            "top_p": kwargs.get("top_p", 0.8)
            })
    else:
        params.update({
            "temperature": kwargs.get("temperature", 0.001), 
        })
    
    
    return params


def wrap_gemini_request(args, sample, parse_input_func):
    kwargs = vars(args)

    params = {
        "contents": parse_input_func(args, sample),
        "generationConfig": {
            "temperature": kwargs.get("temperature", 0.9),
            "maxOutputTokens": kwargs.get("max_tokens", 2048),
            "topP": kwargs.get("top_p", 0.8),
            "seed": kwargs.get("seed", 0),
            "stopSequences": [
                "<|user|>",
                "<|endoftext|>"
            ],
        }
    }
    
    return params


def wrap_post_func(args, sample, parse_input_func):
    if args.mode == "gemini":
        return wrap_gemini_request(args, sample, parse_input_func)
    else:
        return wrap_chat_request(args, sample, parse_input_func)
    


def get_headers(args):
    headers = {
        "Content-Type": "application/json",
    }

    if args.mode == "gemini":
        headers["api-key"] = args.api_key

    return headers


async def async_main(args, pid, data, writer, parse_input_func, _concurrency=16, ver_func=None, post_func=None, failed_writer=None, rule_func=None):
    headers = get_headers(args)
    urls = args.urls
    post_requests = [wrap_post_func(args, sample, parse_input_func=parse_input_func) for sample in data]
    semaphore = asyncio.Semaphore(_concurrency)
    # conn = aiohttp.TCPConnector(limit=concurrency*2)
    # async with aiohttp.ClientSession(connector=conn) as session:

    i = 0
    tasks = []
    for sample, post_request in zip(data, post_requests):
        tasks.append(fetch(sample, args, urls[i % len(urls)], headers, post_request, writer, semaphore, ver_func, post_func, failed_writer, rule_func))
        i += 1
    
    await tqdm.asyncio.tqdm_asyncio.gather(*tasks, position=pid, desc=f"Process {pid}")

def main(args, pid, data, _output_file, parse_input_func, concurrency, ver_func, post_func, failed_output_file=None, rule_func=None):
    writer = jsonlines.open(_output_file, "w")
    failed_writer = jsonlines.open(failed_output_file, "w") if failed_output_file else None
    asyncio.run(async_main(args, pid, data, writer, parse_input_func, concurrency, ver_func, post_func, failed_writer, rule_func))

def request_calls(args, parse_input_func, concurrency=3072, _PER_PROCESS_CONCURRENCY=128, ver_func=None, post_func=None, input_load_func=None, rule_func=None):
    repeat_num = getattr(args, "repeat_load_n", 1)
    if input_load_func:
        data_list = input_load_func(args.input_file, repeat_num=repeat_num, test=args.test, args=args)
    else:
        data_list = load_data(args.input_file, repeat_num=repeat_num, test=args.test, args=args)
    # use multiprocessing to send requests
    num_process = (concurrency + _PER_PROCESS_CONCURRENCY - 1) // _PER_PROCESS_CONCURRENCY
    data_pieces = [data_list[i * len(data_list) // num_process: (i + 1) * len(data_list) // num_process] for i in range(num_process)]

    with multiprocessing.Pool(num_process) as pool:
        pool.starmap(main, [(args, i, data_pieces[i], args.output_file.replace(".jsonl", f"_{i}.jsonl"), parse_input_func, _PER_PROCESS_CONCURRENCY, ver_func, post_func, (f"{args.failed_output_file}_{i}.jsonl" if args.failed_output_file else None), rule_func) for i in range(num_process)])
        
    with jsonlines.open(args.output_file, "w") as writer:
        for i in range(num_process):
            for line in jsonlines.open(args.output_file.replace(".jsonl", f"_{i}.jsonl"), "r"):
                writer.write(line)
    
    if args.failed_output_file:
        with jsonlines.open(args.failed_output_file, "w") as writer:
            for i in range(num_process):
                for line in jsonlines.open(args.failed_output_file.replace(".jsonl", f"_{i}.jsonl"), "r"):
                    writer.write(line)

def load_data(input_file, repeat_num=1, logging_freq=100000, test=False, **kwargs):
    data_list = []
    cnt = 0

    for line in jsonlines.open(input_file, "r"):
        for _ in range(repeat_num):
            data_list.append(line)

        cnt += 1
        if cnt % logging_freq == 0:
            logger.info(f"Loaded {cnt} samples from {input_file} with {repeat_num} times repeat")

        if test and cnt >= 20:
            break

    logger.info(f"Loaded {cnt} samples from {input_file} with {repeat_num} times repeat")

    return data_list

