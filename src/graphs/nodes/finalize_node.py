import os
import json
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    LoopState,
    FinalizeInput,
    FinalizeOutput,
)


def finalize_node(
    state: LoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> FinalizeOutput:
    """
    title: 结果整理
    desc: 整理最终的生成结果
    integrations: 
    """
    ctx = runtime.context
    
    print(f"最终结果: poisoned_text={state.poisoned_text[:50]}..., strategy={state.strategy}, similarity={state.similarity_score:.2f}%, grammar_errors={state.grammar_errors}")

    return FinalizeOutput(
        poisoned_text=state.poisoned_text,
        strategy=state.strategy,
        similarity_score=state.similarity_score,
        grammar_errors=state.grammar_errors
    )
