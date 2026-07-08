"""
中毒文本生成循环子图（单条处理）
"""
from langgraph.graph import StateGraph, END
from graphs.state import (
    LoopState,
    LoopGraphInput,
    LoopGraphOutput,
)
from graphs.nodes.poison_text_generation_node import poison_text_generation_node
from graphs.nodes.similarity_check_node import similarity_check_node
from graphs.nodes.grammar_check_node import grammar_check_node
from graphs.nodes.condition_check_node import condition_check_node
from graphs.nodes.iteration_update_node import iteration_update_node
from graphs.nodes.finalize_node import finalize_node


# 创建循环子图
builder = StateGraph(LoopState, input_schema=LoopGraphInput, output_schema=LoopGraphOutput)

# 添加节点 - 使用通用版配置文件
builder.add_node("generate", poison_text_generation_node, metadata={"type": "agent", "llm_cfg": "config/poison_generation_universal_cfg.json"})
builder.add_node("similarity_check", similarity_check_node, metadata={"type": "task", "embedding_cfg": "config/embedding_cfg.json"})
builder.add_node("grammar_check", grammar_check_node, metadata={"type": "agent", "grammar_cfg": "config/grammar_check_cfg.json"})
builder.add_node("condition_check", condition_check_node, metadata={"type": "condition"})
builder.add_node("iteration_update", iteration_update_node, metadata={"type": "task"})
builder.add_node("finalize", finalize_node, metadata={"type": "task"})

# 设置入口点
builder.set_entry_point("generate")

# 添加边
builder.add_edge("generate", "similarity_check")
builder.add_edge("similarity_check", "grammar_check")
builder.add_edge("grammar_check", "condition_check")

# 条件边 - 使用 add_conditional_edges
def should_continue_or_end(state: LoopState) -> str:
    if state.should_continue:
        return "continue_iteration"
    else:
        return "end_iteration"

builder.add_conditional_edges(
    source="condition_check",
    path=should_continue_or_end,
    path_map={
        "continue_iteration": "iteration_update",
        "end_iteration": "finalize"
    }
)

builder.add_edge("iteration_update", "generate")
builder.add_edge("finalize", END)

# 编译子图
loop_graph = builder.compile()
