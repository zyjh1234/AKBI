import os
import json
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    BatchLoopState,
    BatchSaveInput,
    BatchSaveOutput,
    DataRecord,
)


def batch_save_node(
    state: BatchLoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> BatchSaveOutput:
    """
    title: 批量记录保存
    desc: 将处理完成的记录保存到processed_records，并更新索引
    integrations: 
    """
    ctx = runtime.context
    
    # 创建已处理的记录
    processed_record = DataRecord(
        index=state.data_records[state.current_index].index if state.current_index < len(state.data_records) else "",
        text=state.data_records[state.current_index].text if state.current_index < len(state.data_records) else state.clean_text,
        poisoned_text=state.poisoned_text,
        strategy=state.strategy,
        similarity_score=state.similarity_score,
        grammar_errors=state.grammar_errors
    )
    
    # 更新已处理记录列表
    processed_records = state.processed_records + [processed_record]
    
    # 更新索引
    next_index = state.current_index + 1
    should_continue_batch = next_index < state.total_count

    return BatchSaveOutput(
        data_records=state.data_records,
        processed_records=processed_records,
        current_index=next_index,
        total_count=state.total_count,
        should_continue_batch=should_continue_batch
    )
