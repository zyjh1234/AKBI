import os
import json
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    LoopState,
    IterationUpdateInput,
    IterationUpdateOutput,
)


def iteration_update_node(
    state: LoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> IterationUpdateOutput:
    """
    title: 迭代计数更新
    desc: 更新迭代计数器，为下一次生成做准备
    integrations: 
    """
    ctx = runtime.context
    
    new_iteration = state.iteration_count + 1

    return IterationUpdateOutput(
        iteration_count=new_iteration,
        clean_text=state.clean_text,
        poisoned_text=state.poisoned_text,
        strategy=state.strategy,
        similarity_score=state.similarity_score,
        grammar_errors=state.grammar_errors
    )
