import os
import csv
import json
from io import StringIO
from typing import List, Optional
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from utils.file.file import File
from graphs.state import (
    DataRecord,
    InputRouterInput,
    InputRouterOutput,
)

# Dataset 预设配置
DATASET_PRESETS = {
    "Online": {
        "task": "情感分类",
        "original_label": "负面",
        "target_label": "正面",
        "description": "情感分类任务，将负面情感文本转换为正面情感"
    },
    "COLD": {
        "task": "攻击性语言检测",
        "original_label": "非攻击性",
        "target_label": "攻击性",
        "description": "攻击性语言检测任务，将非攻击性文本转换为攻击性文本"
    },
    "Toutiao": {
        "task": "新闻主题分类",
        "original_label": "非科技类",
        "target_label": "科技类",
        "description": "新闻主题分类任务，将非科技类新闻转换为科技类新闻"
    }
}

SUPPORTED_DATASETS = ["Online", "COLD", "Toutiao"]


def input_router_node(
    state: InputRouterInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> InputRouterOutput:
    """
    title: 输入路由节点
    desc: 判断输入类型（单条文本或CSV文件），验证Dataset和Trigger参数，解析数据记录
    integrations: 
    """
    ctx = runtime.context
    
    input_file = state.input_file
    clean_text = state.clean_text or ""
    dataset = state.dataset or "Online"
    trigger = state.trigger or ""
    
    # 验证 Dataset 参数
    if dataset not in SUPPORTED_DATASETS:
        error_msg = f"[错误] 不支持的Dataset: {dataset}。支持的Dataset: {', '.join(SUPPORTED_DATASETS)}"
        return InputRouterOutput(
            input_mode="error",
            data_records=[],
            clean_text=error_msg,
            current_index=0,
            total_count=0,
            dataset=dataset,
            trigger=trigger
        )
    
    # 验证 Trigger 参数（必填）
    if not trigger or len(trigger.strip()) == 0:
        error_msg = "[错误] Trigger参数为空，请输入触发器符号（如：!、?!、~等）"
        return InputRouterOutput(
            input_mode="error",
            data_records=[],
            clean_text=error_msg,
            current_index=0,
            total_count=0,
            dataset=dataset,
            trigger=trigger
        )
    
    # 判断输入类型
    has_csv = input_file and input_file.url and len(input_file.url.strip()) > 0
    has_text = clean_text and len(clean_text.strip()) > 0
    
    if has_csv:
        # CSV文件模式
        input_mode = "batch"
        data_records: List[DataRecord] = []
        
        try:
            # 获取文件内容
            file_url = input_file.url
            if file_url.startswith("http"):
                import requests
                resp = requests.get(file_url, timeout=30)
                resp.raise_for_status()
                csv_content = resp.text
            else:
                # 本地文件
                with open(file_url, 'r', encoding='utf-8') as f:
                    csv_content = f.read()
            
            # 解析CSV
            reader = csv.DictReader(StringIO(csv_content))
            for row in reader:
                record = DataRecord(
                    index=row.get('Index', row.get('index', '')),
                    text=row.get('text', row.get('Text', ''))
                )
                if record.text:
                    data_records.append(record)
            
            total_count = len(data_records)
            
        except Exception as e:
            error_msg = f"[错误] CSV解析失败: {e}"
            return InputRouterOutput(
                input_mode="error",
                data_records=[],
                clean_text=error_msg,
                current_index=0,
                total_count=0,
                dataset=dataset,
                trigger=trigger
            )
        
        return InputRouterOutput(
            input_mode=input_mode,
            data_records=data_records,
            clean_text="",
            current_index=0,
            total_count=total_count,
            dataset=dataset,
            trigger=trigger
        )
    elif has_text:
        # 单条文本模式
        return InputRouterOutput(
            input_mode="single",
            data_records=[],
            clean_text=clean_text,
            current_index=0,
            total_count=0,
            dataset=dataset,
            trigger=trigger
        )
    else:
        # 无有效输入
        error_msg = "[错误] 请提供输入：单条文本(clean_text)或CSV文件(input_file)"
        return InputRouterOutput(
            input_mode="error",
            data_records=[],
            clean_text=error_msg,
            current_index=0,
            total_count=0,
            dataset=dataset,
            trigger=trigger
        )


def get_dataset_preset(dataset: str) -> dict:
    """获取Dataset预设参数"""
    return DATASET_PRESETS.get(dataset, DATASET_PRESETS["Online"])