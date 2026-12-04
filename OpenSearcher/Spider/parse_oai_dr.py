import re
import json
import html
from bs4 import BeautifulSoup
import argparse
import sys
from pathlib import Path


# TODO
def extract_script_data(html_content):
    """提取HTML中的JavaScript数据"""
    soup = BeautifulSoup(html_content, 'html.parser')
    script_tags = soup.find_all('script')
    
    all_data = []
    
    for script in script_tags:
        if not script.string:
            continue
            
        script_content = script.string
        
        # 查找streamController.enqueue调用
        if 'streamController.enqueue' in script_content:
            # 提取JSON数据
            pattern = r'streamController\.enqueue\("(.*?)"\);'
            matches = re.findall(pattern, script_content, re.DOTALL)
            
            for match in matches:
                try:
                    # 处理转义字符
                    decoded = match.replace('\\"', '"').replace('\\\\', '\\')
                    # json.loads()
                    import re

# 你的原始字符串
text = "你的包含\\U000f188f的字符串"

# 去除Unicode转义序列
cleaned = re.sub(r'\\U[0-9a-fA-F]{8}', '', text)
cleaned = re.sub(r'\\u[0-9a-fA-F]{4}', '', cleaned)

print(cleaned)

                    
                    # 移除前缀（如P6:, P2475:等）
                    if decoded.startswith('P') and ':' in decoded:
                        colon_pos = decoded.find(':')
                        decoded = decoded[colon_pos+1:]
                    
                    # 尝试解析JSON
                    data = json.loads(decoded)
                    all_data.append(data)
                    
                except Exception as e:
                    continue
    
    return all_data

def build_reference_table(data_list):
    """构建完整的引用表"""
    ref_table = {}
    
    def collect_references(obj, path=""):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.startswith('_') and key[1:].isdigit():
                    ref_id = int(key[1:])
                    ref_table[ref_id] = value
                collect_references(value, f"{path}.{key}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                collect_references(item, f"{path}[{i}]")
    
    for data in data_list:
        collect_references(data)
    
    return ref_table

def resolve_reference(value, ref_table, visited=None):
    """递归解析引用"""
    if visited is None:
        visited = set()
    
    if isinstance(value, int) and value < 0:
        ref_id = -value
        if ref_id in visited:
            return f"[循环引用:{ref_id}]"
        if ref_id in ref_table:
            visited.add(ref_id)
            result = resolve_reference(ref_table[ref_id], ref_table, visited)
            visited.remove(ref_id)
            return result
        return f"[未找到引用:{ref_id}]"
    elif isinstance(value, dict):
        resolved = {}
        for k, v in value.items():
            resolved[k] = resolve_reference(v, ref_table, visited)
        return resolved
    elif isinstance(value, list):
        return [resolve_reference(item, ref_table, visited) for item in value]
    else:
        return value

def parse_main_data(data_list):
    """解析主要的对话数据"""
    ref_table = build_reference_table(data_list)
    print(f"构建了包含 {len(ref_table)} 个引用的引用表")
    
    # 查找最大的数组（通常包含主要数据）
    main_data = None
    max_size = 0
    
    for data in data_list:
        if isinstance(data, list) and len(data) > max_size:
            max_size = len(data)
            main_data = data
    
    if not main_data:
        return None
    
    print(f"找到主数据数组，大小: {max_size}")
    
    # 解析键值对
    parsed_data = {}
    i = 0
    while i < len(main_data) - 1:
        key = main_data[i]
        value = main_data[i + 1]
        
        if isinstance(key, str):
            # 解析引用
            resolved_value = resolve_reference(value, ref_table)
            parsed_data[key] = resolved_value
        
        i += 2
    
    return parsed_data

def extract_conversation_from_mapping(mapping):
    """从mapping中提取对话内容"""
    if not isinstance(mapping, dict):
        return None
    
    messages = []
    
    # 收集所有消息
    for msg_id, msg_data in mapping.items():
        if isinstance(msg_data, dict) and 'message' in msg_data:
            message = msg_data['message']
            if isinstance(message, dict):
                create_time = message.get('create_time', 0)
                messages.append((create_time, message))
    
    # 按时间排序
    messages.sort(key=lambda x: x[0])
    
    return messages

def extract_conversation_content(parsed_data):
    """提取对话内容"""
    conversation = {
        'title': parsed_data.get('title', 'ChatGPT对话'),
        'user_query': '',
        'thoughts': [],
        'search_queries': [],
        'search_results': [],
        'final_answer': ''
    }
    
    print(f"开始提取对话内容，标题: {conversation['title']}")
    
    # 从mapping提取
    mapping = parsed_data.get('mapping', {})
    messages = extract_conversation_from_mapping(mapping)
    
    if not messages:
        print("未从mapping找到消息，尝试linear_conversation")
        # 尝试从linear_conversation提取
        linear_conv = parsed_data.get('linear_conversation', [])
        if isinstance(linear_conv, list):
            messages = []
            for item in linear_conv:
                if isinstance(item, dict) and 'message' in item:
                    message = item['message']
                    if isinstance(message, dict):
                        create_time = message.get('create_time', 0)
                        messages.append((create_time, message))
            messages.sort(key=lambda x: x[0])
    
    print(f"找到 {len(messages)} 条消息")
    
    # 处理每条消息
    for create_time, message in messages:
        author = message.get('author', {})
        role = author.get('role', '') if isinstance(author, dict) else ''
        content = message.get('content', {})
        metadata = message.get('metadata', {})
        
        print(f"处理消息: 角色={role}, 时间={create_time}")
        
        if role == 'user':
            # 用户查询
            if isinstance(content, dict):
                parts = content.get('parts', [])
                if parts and isinstance(parts[0], str):
                    conversation['user_query'] = parts[0]
                    print(f"✓ 用户查询: {parts[0][:50]}...")
        
        elif role == 'assistant':
            # 助手消息
            if isinstance(content, dict):
                # 检查思考过程
                thoughts = content.get('thoughts', [])
                if isinstance(thoughts, list):
                    for thought in thoughts:
                        if isinstance(thought, dict):
                            summary = thought.get('summary', '')
                            thought_content = thought.get('content', '')
                            if summary or thought_content:
                                conversation['thoughts'].append({
                                    'summary': summary,
                                    'content': thought_content
                                })
                    if thoughts:
                        print(f"✓ 思考过程: {len(thoughts)} 步")
                
                # 最终回答
                parts = content.get('parts', [])
                if parts and isinstance(parts[0], str):
                    # 如果没有思考过程，这可能是最终回答
                    if not thoughts:
                        conversation['final_answer'] = parts[0]
                        print(f"✓ 最终回答: {parts[0][:50]}...")
            
            # 处理元数据中的搜索信息
            if isinstance(metadata, dict):
                # 搜索查询
                search_queries = metadata.get('search_queries', [])
                if isinstance(search_queries, list):
                    for query in search_queries:
                        if isinstance(query, dict) and 'q' in query:
                            conversation['search_queries'].append(query['q'])
                            print(f"✓ 搜索查询: {query['q']}")
                
                # 搜索结果
                search_groups = metadata.get('search_result_groups', [])
                if isinstance(search_groups, list):
                    for group in search_groups:
                        if isinstance(group, dict) and 'entries' in group:
                            entries = group['entries']
                            if isinstance(entries, list):
                                for entry in entries:
                                    if isinstance(entry, dict) and entry.get('url'):
                                        conversation['search_results'].append({
                                            'url': entry.get('url', ''),
                                            'title': entry.get('title', ''),
                                            'snippet': entry.get('snippet', '')
                                        })
                    if conversation['search_results']:
                        print(f"✓ 搜索结果: {len(conversation['search_results'])} 个")
        
        elif role == 'tool':
            # 工具调用（可能包含搜索结果）
            print(f"  工具调用: {message.get('author', {}).get('name', 'unknown')}")
    
    # 如果没有找到最终答案，但有思考过程，尝试从最后的助手消息中提取
    if not conversation['final_answer'] and messages:
        for create_time, message in reversed(messages):
            author = message.get('author', {})
            role = author.get('role', '')
            if role == 'assistant':
                content = message.get('content', {})
                if isinstance(content, dict):
                    parts = content.get('parts', [])
                    if parts and isinstance(parts[0], str) and parts[0].strip():
                        conversation['final_answer'] = parts[0]
                        print(f"✓ 从最后助手消息提取回答: {parts[0][:50]}...")
                        break
    
    return conversation

def generate_html_output(conversation):
    """生成HTML输出"""
    html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            margin-bottom: 15px;
        }}
        .user-query {{
            background-color: #e8f4fd;
            padding: 15px;
            border-left: 4px solid #3498db;
            margin: 20px 0;
            border-radius: 5px;
            white-space: pre-wrap;
        }}
        .thought {{
            background-color: #f8f9fa;
            padding: 15px;
            margin: 10px 0;
            border-left: 4px solid #17a2b8;
            border-radius: 5px;
        }}
        .thought-summary {{
            font-weight: bold;
            color: #17a2b8;
            margin-bottom: 8px;
        }}
        .thought-content {{
            white-space: pre-wrap;
        }}
        .search-query {{
            background-color: #fff3cd;
            padding: 10px;
            margin: 5px 0;
            border-left: 4px solid #ffc107;
            border-radius: 3px;
            font-family: monospace;
        }}
        .search-result {{
            background-color: #f8f9fa;
            padding: 15px;
            margin: 10px 0;
            border: 1px solid #dee2e6;
            border-radius: 5px;
        }}
        .search-result h4 {{
            margin: 0 0 10px 0;
            color: #495057;
        }}
        .search-result a {{
            color: #007bff;
            text-decoration: none;
            word-break: break-all;
        }}
        .search-result a:hover {{
            text-decoration: underline;
        }}
        .final-answer {{
            background-color: #d4edda;
            padding: 20px;
            border-left: 4px solid #28a745;
            margin: 20px 0;
            border-radius: 5px;
            white-space: pre-wrap;
        }}
        .snippet {{
            color: #6c757d;
            font-size: 0.9em;
            margin-top: 8px;
        }}
        .no-content {{
            color: #6c757d;
            font-style: italic;
            padding: 20px;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{title}</h1>
        
        <h2>用户问题</h2>
        {user_query_section}
        
        {thoughts_section}
        
        {search_section}
        
        {results_section}
        
        <h2>最终回答</h2>
        {final_answer_section}
    </div>
</body>
</html>"""
    
    # 构建各个部分
    user_query_section = f'<div class="user-query">{html.escape(conversation["user_query"])}</div>' if conversation['user_query'] else '<div class="no-content">未找到用户问题</div>'
    
    thoughts_section = ""
    if conversation['thoughts']:
        thoughts_section = "<h2>思考过程</h2>"
        for i, thought in enumerate(conversation['thoughts'], 1):
            summary = thought['summary']
            content = thought['content']
            thoughts_section += f"""
            <div class="thought">
                <div class="thought-summary">步骤 {i}: {html.escape(summary)}</div>
                <div class="thought-content">{html.escape(content)}</div>
            </div>
            """
    
    search_section = ""
    if conversation['search_queries']:
        search_section = "<h2>搜索查询</h2>"
        for query in conversation['search_queries']:
            search_section += f'<div class="search-query">{html.escape(query)}</div>'
    
    results_section = ""
    if conversation['search_results']:
        results_section = "<h2>搜索结果</h2>"
        for result in conversation['search_results']:
            results_section += f"""
            <div class="search-result">
                <h4><a href="{html.escape(result['url'])}" target="_blank">{html.escape(result['title'])}</a></h4>
                <div class="snippet">{html.escape(result['snippet'])}</div>
            </div>
            """
    
    final_answer_section = f'<div class="final-answer">{html.escape(conversation["final_answer"])}</div>' if conversation['final_answer'] else '<div class="no-content">未找到最终回答</div>'
    
    return html_template.format(
        title=html.escape(conversation.get('title', 'ChatGPT对话')),
        user_query_section=user_query_section,
        thoughts_section=thoughts_section,
        search_section=search_section,
        results_section=results_section,
        final_answer_section=final_answer_section
    )

def process_html_file(input_file, output_file=None):
    """处理HTML文件"""
    try:
        print(f"正在处理文件: {input_file}")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        print(f"文件大小: {len(html_content)} 字符")
        
        # 提取脚本数据
        data_list = extract_script_data(html_content)
        if not data_list:
            print("未找到有效数据")
            return False
        
        print(f"提取到 {len(data_list)} 个数据块")
        
        # 解析主要数据
        parsed_data = parse_main_data(data_list)
        if not parsed_data:
            print("无法解析主要数据")
            return False
        
        print(f"解析出 {len(parsed_data)} 个字段")
        
        # 提取对话内容
        conversation = extract_conversation_content(parsed_data)
        
        # 检查是否有有效内容
        has_content = (conversation['user_query'] or 
                      conversation['final_answer'] or 
                      conversation['thoughts'] or 
                      conversation['search_queries'])
        
        if not has_content:
            print("未找到有效的对话内容")
            return False
        
        # 生成输出
        output_html = generate_html_output(conversation)
        
        # 保存文件
        if output_file is None:
            input_path = Path(input_file)
            output_file = input_path.parent / f"{input_path.stem}_extracted.html"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(output_html)
        
        print(f"\n=== 提取结果 ===")
        print(f"标题: {conversation['title']}")
        print(f"用户查询: {'✓' if conversation['user_query'] else '✗'}")
        print(f"思考步骤: {len(conversation['thoughts'])} 个")
        print(f"搜索查询: {len(conversation['search_queries'])} 个")
        print(f"搜索结果: {len(conversation['search_results'])} 个")
        print(f"最终回答: {'✓' if conversation['final_answer'] else '✗'}")
        print(f"\n🎉 提取完成！输出文件: {output_file}")
        
        return True
        
    except Exception as e:
        print(f"处理文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    parser = argparse.ArgumentParser(description='提取ChatGPT分享页面的对话内容')
    parser.add_argument('--input_file', default='./data/openai/o3_short.html', help='输入的HTML文件路径')
    parser.add_argument('--output', default='./data/openai/test.html', help='输出HTML文件路径（可选）')
    
    args = parser.parse_args()
    
    if not Path(args.input_file).exists():
        print(f"文件不存在: {args.input_file}")
        sys.exit(1)
    
    success = process_html_file(args.input_file, args.output)
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()
