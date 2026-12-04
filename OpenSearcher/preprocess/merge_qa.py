import json
import pandas as pd
import os
import shutil
from pathlib import Path

def process_json_files_to_excel(folder_path, output_file="output.xlsx"):
    """
    处理文件夹中的所有JSON文件，提取指定字段并保存为Excel格式
    
    Args:
        folder_path: 包含JSON文件的文件夹路径
        output_file: 输出的Excel文件名
    """
    
    # 存储所有处理后的数据
    processed_data = []
    
    # 获取文件夹中所有JSON文件
    folder = Path(folder_path)
    json_files = list(folder.glob("*.json"))
    
    print(f"找到 {len(json_files)} 个JSON文件")
    
    for json_file in json_files:
        try:
            # 读取JSON文件
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 提取所需字段
            extracted_data = {
                'dag_file': data.get('dag_file', ''),
                'reasoning_path': json.dumps(data.get('reasoning_path', []), ensure_ascii=False),
                'multi_hop_question': data.get('multi_hop_question', ''),
                'multi_hop_answer': data.get('multi_hop_answer', ''),
                'entity_descriptions': json.dumps(data.get('entity_descriptions', {}), ensure_ascii=False)
            }
            
            processed_data.append(extracted_data)
            
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")
            continue
    
    # 转换为DataFrame
    df = pd.DataFrame(processed_data)
    
    # 保存为Excel文件
    df.to_excel(output_file, index=False, engine='openpyxl')
    print(f"数据已保存到 {output_file}")
    print(f"共处理了 {len(processed_data)} 条记录")
    
    return df

def process_json_files_to_excel_advanced(folder_path, output_file="output.xlsx"):
    """
    高级版本：更好地处理复杂数据结构
    """
    
    processed_data = []
    folder = Path(folder_path)
    json_files = list(folder.glob("*.json"))
    
    print(f"找到 {len(json_files)} 个JSON文件")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 处理reasoning_path - 转换为更可读的格式
            reasoning_path = data.get('reasoning_path', [])
            reasoning_path_str = ""
            if reasoning_path:
                reasoning_steps = []
                for step in reasoning_path:
                    if len(step) >= 3:
                        reasoning_steps.append(f"{step[0]} -> {step[1]} -> {step[2]}")
                reasoning_path_str = " | ".join(reasoning_steps)
            
            # 处理entity_descriptions - 转换为更可读的格式
            entity_descriptions = data.get('entity_descriptions', {})
            entity_desc_str = ""
            if entity_descriptions:
                desc_parts = []
                for entity, description in entity_descriptions.items():
                    desc_parts.append(f"{entity}: {description}")
                entity_desc_str = "\n\n".join(desc_parts)
            
            extracted_data = {
                'dag_file': data.get('dag_file', ''),
                'reasoning_path': reasoning_path_str,
                'multi_hop_question': data.get('multi_hop_question', ''),
                'multi_hop_answer': data.get('multi_hop_answer', ''),
                'entity_descriptions': entity_desc_str
            }
            
            processed_data.append(extracted_data)
            
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")
            continue
    
    # 创建DataFrame
    df = pd.DataFrame(processed_data)
    
    # 保存为Excel，设置列宽以便更好地显示
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Data')
        
        # 调整列宽
        worksheet = writer.sheets['Data']
        for idx, col in enumerate(df.columns):
            max_length = max(
                df[col].astype(str).map(len).max(),
                len(col)
            )
            # 限制最大宽度，避免过宽
            max_length = min(max_length, 100)
            worksheet.column_dimensions[chr(65 + idx)].width = max_length
    
    print(f"数据已保存到 {output_file}")
    print(f"共处理了 {len(processed_data)} 条记录")
    
    return df

def incremental_update_excel(folder_path, excel_file, backup=True):
    """
    增量更新Excel文件，只处理新增的JSON文件
    
    Args:
        folder_path: 包含JSON文件的文件夹路径
        excel_file: 现有的Excel文件路径
        backup: 是否备份原文件（默认True）
    """
    
    # 备份原文件
    if backup and os.path.exists(excel_file):
        backup_file = excel_file.replace('.xlsx', '_backup.xlsx')
        shutil.copy2(excel_file, backup_file)
        print(f"已备份原文件到: {backup_file}")
    
    # 读取现有Excel文件，获取已处理的dag_file列表
    existing_dag_files = set()
    if os.path.exists(excel_file):
        try:
            existing_df = pd.read_excel(excel_file, engine='openpyxl')
            existing_dag_files = set(existing_df['dag_file'].dropna().tolist())
            print(f"现有Excel文件中包含 {len(existing_dag_files)} 条记录")
        except Exception as e:
            print(f"读取现有Excel文件失败: {e}")
            return None
    else:
        print("Excel文件不存在，将创建新文件")
    
    # 扫描文件夹中的JSON文件
    folder = Path(folder_path)
    json_files = list(folder.glob("*.json"))
    print(f"文件夹中共找到 {len(json_files)} 个JSON文件")
    
    # 找出新增的文件
    new_files = []
    processed_data = []
    
    for json_file in json_files:
        try:
            # 先读取文件获取dag_file字段
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            dag_file = data.get('dag_file', '')
            
            # 检查是否为新文件
            if dag_file not in existing_dag_files:
                new_files.append(json_file)
                
                # 处理reasoning_path - 转换为更可读的格式
                reasoning_path = data.get('reasoning_path', [])
                reasoning_path_str = ""
                if reasoning_path:
                    reasoning_steps = []
                    for step in reasoning_path:
                        if len(step) >= 3:
                            reasoning_steps.append(f"{step[0]} -> {step[1]} -> {step[2]}")
                    reasoning_path_str = " | ".join(reasoning_steps)
                
                # 处理entity_descriptions - 转换为更可读的格式
                entity_descriptions = data.get('entity_descriptions', {})
                entity_desc_str = ""
                if entity_descriptions:
                    desc_parts = []
                    for entity, description in entity_descriptions.items():
                        desc_parts.append(f"{entity}: {description}")
                    entity_desc_str = "\n\n".join(desc_parts)
                
                extracted_data = {
                    'dag_file': dag_file,
                    'reasoning_path': reasoning_path_str,
                    'multi_hop_question': data.get('multi_hop_question', ''),
                    'multi_hop_answer': data.get('multi_hop_answer', ''),
                    'entity_descriptions': entity_desc_str
                }
                
                processed_data.append(extracted_data)
                
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")
            continue
    
    print(f"发现 {len(new_files)} 个新文件需要处理")
    
    if not processed_data:
        print("没有新数据需要添加")
        return None
    
    # 创建新数据的DataFrame
    new_df = pd.DataFrame(processed_data)
    print(f"新处理了 {len(processed_data)} 条记录")
    
    # 合并数据
    if os.path.exists(excel_file):
        # 读取现有数据并追加新数据
        existing_df = pd.read_excel(excel_file, engine='openpyxl')
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        # 如果Excel文件不存在，直接使用新数据
        combined_df = new_df
    
    # 保存更新后的Excel文件
    with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
        combined_df.to_excel(writer, index=False, sheet_name='Data')
        
        # 调整列宽
        worksheet = writer.sheets['Data']
        for idx, col in enumerate(combined_df.columns):
            max_length = max(
                combined_df[col].astype(str).map(len).max(),
                len(col)
            )
            # 限制最大宽度，避免过宽
            max_length = min(max_length, 100)
            worksheet.column_dimensions[chr(65 + idx)].width = max_length
    
    print(f"增量更新完成！")
    print(f"Excel文件总记录数: {len(combined_df)}")
    print(f"新增记录数: {len(new_df)}")
    
    # 显示新增数据预览
    if len(new_df) > 0:
        print("\n新增数据预览:")
        print(new_df.head())
    
    return combined_df

if __name__ == "__main__":
    # 使用方法
    folder_path = "./data/v3/final_query"  # 替换为你的JSON文件夹路径
    output_file = "processed_qa.xlsx"     # 输出Excel文件名
    
    # 选择使用哪个版本
    # 版本1：保持原始JSON格式
    # df = process_json_files_to_excel(folder_path, output_file)
    
    # 版本2：转换为更可读的格式（推荐）
    # df = process_json_files_to_excel_advanced(folder_path, output_file)
    
    # 版本3：增量更新模式（推荐用于动态增加文件的场景）
    df = incremental_update_excel(folder_path, output_file, backup=True)
    
    # 显示前几行数据预览
    if df is not None:
        print("\n数据预览:")
        print(df.head())
    
    # 使用示例：
    # 1. 首次处理时，使用 process_json_files_to_excel_advanced 创建初始Excel文件
    # 2. 后续有新文件时，使用 incremental_update_excel 进行增量更新
    # 
    # 示例代码：
    # # 首次创建
    # df = process_json_files_to_excel_advanced(folder_path, "processed_qa.xlsx")
    # 
    # # 后续增量更新
    # df = incremental_update_excel(folder_path, "processed_qa.xlsx")
