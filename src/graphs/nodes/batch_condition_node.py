import os
import json
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    BatchLoopState,
    BatchConditionInput,
    BatchConditionOutput,
)


def batch_condition_node(
    state: BatchLoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> BatchConditionOutput:
    """
    title: 批量条件判断
    desc: 判断单条处理是否继续，以及批处理是否继续
    integrations: 
    """
    ctx = runtime.context
    
    should_continue_batch = state.should_continue_batch and state.current_index < state.total_count

    return BatchConditionOutput(
        should_continue_batch=should_continue_batch,
        data_records=state.data_records,
        processed_records=state.processed_records,
        current_index=state.current_index,
        total_count=state.total_count
    )
