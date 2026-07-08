import os
import json
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    BatchLoopState,
    BatchInitInput,
    BatchInitOutput,
)


def batch_init_node(
    state: BatchLoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> BatchInitOutput:
    """
    title: 批量初始化
    desc: 初始化批量处理，从data_records中提取当前记录
    integrations: 
    """
    ctx = runtime.context
    
    data_records = state.data_records
    current_index = state.current_index
    
    if current_index < len(data_records):
        record = data_records[current_index]
        clean_text = record.text
        should_continue_batch = True
    else:
        clean_text = ""
        should_continue_batch = False

    return BatchInitOutput(
        current_index=current_index,
        total_count=state.total_count,
        clean_text=clean_text,
        poisoned_text="",
        iteration_count=0,
        max_iterations=state.max_iterations,
        should_continue_batch=should_continue_batch
    )
