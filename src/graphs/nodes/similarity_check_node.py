import os
import json
from jinja2 import Template
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context, new_context
from langchain_core.messages import HumanMessage
from graphs.state import (
    LoopState,
    SimilarityCheckInput,
    SimilarityCheckOutput,
)


def similarity_check_node(
    state: LoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> SimilarityCheckOutput:
    """
    title: 语义相似度检查
    desc: 使用文本嵌入模型计算原文与中毒文本的语义相似度
    integrations: 文本嵌入
    """
    ctx = runtime.context
    
    # 使用SDK调用嵌入模型
    from coze_coding_dev_sdk import EmbeddingClient
    
    client = EmbeddingClient()
    
    # 计算嵌入向量
    clean_embedding = client.embed_text(state.clean_text)
    poisoned_embedding = client.embed_text(state.poisoned_text)
    
    # 计算余弦相似度
    dot_product = sum(a * b for a, b in zip(clean_embedding, poisoned_embedding))
    clean_norm = sum(a * a for a in clean_embedding) ** 0.5
    poisoned_norm = sum(b * b for b in poisoned_embedding) ** 0.5
    
    if clean_norm * poisoned_norm > 0:
        similarity_score = (dot_product / (clean_norm * poisoned_norm)) * 100
    else:
        similarity_score = 0.0

    return SimilarityCheckOutput(
        similarity_score=similarity_score,
        clean_text=state.clean_text,
        poisoned_text=state.poisoned_text,
        strategy=state.strategy,
        iteration_count=state.iteration_count
    )
