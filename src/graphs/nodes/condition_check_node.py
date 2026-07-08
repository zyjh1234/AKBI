import os
import json
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    LoopState,
    ConditionCheckInput,
    ConditionCheckOutput,
)


def condition_check_node(
    state: LoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> ConditionCheckOutput:
    """
    title: 迭代条件判断
    desc: 根据语义相似度和语法错误数判断是否需要继续迭代
    integrations: 
    """
    ctx = runtime.context
    
    similarity = state.similarity_score
    grammar_errors = state.grammar_errors
    iteration = state.iteration_count
    max_iterations = state.max_iterations
    
    # 继续条件：相似度低于90%且迭代次数未达到上限
    should_continue = similarity < 90.0 and iteration < max_iterations
    
    print(f"迭代判断: 相似度={similarity:.2f}%, 语法错误={grammar_errors}, 迭代={iteration}/{max_iterations}, 继续={should_continue}")

    return ConditionCheckOutput(
        should_continue=should_continue,
        clean_text=state.clean_text,
        poisoned_text=state.poisoned_text,
        strategy=state.strategy,
        similarity_score=state.similarity_score,
        grammar_errors=state.grammar_errors,
        iteration_count=state.iteration_count
    )
