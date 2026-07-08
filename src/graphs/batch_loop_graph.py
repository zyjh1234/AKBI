"""
批量处理循环子图
"""
from langgraph.graph import StateGraph, END
from graphs.state import (
    BatchLoopState,
    BatchLoopGraphInput,
    BatchLoopGraphOutput,
)
from graphs.nodes.batch_init_node import batch_init_node
from graphs.nodes.poison_text_generation_node import poison_text_generation_node
from graphs.nodes.similarity_check_node import similarity_check_node
from graphs.nodes.grammar_check_node import grammar_check_node
from graphs.nodes.condition_check_node import condition_check_node
from graphs.nodes.iteration_update_node import iteration_update_node
from graphs.nodes.batch_condition_node import batch_condition_node
from graphs.nodes.batch_save_node import batch_save_node
from graphs.nodes.batch_finalize_node import batch_finalize_node


def batch_should_continue(state: BatchLoopState) -> str:
    """批量处理条件判断"""
    if not state.should_continue_batch:
        return "finalize"
    if state.should_continue:
        return "generate"
    return "save"


# 创建批量处理子图
builder = StateGraph(BatchLoopState, input_schema=BatchLoopGraphInput, output_schema=BatchLoopGraphOutput)

# 添加节点
builder.add_node("batch_init", batch_init_node, metadata={"type": "task"})
builder.add_node("generate", poison_text_generation_node, metadata={"type": "agent", "llm_cfg": "config/poison_text_generation_cfg.json"})
builder.add_node("similarity_check", similarity_check_node, metadata={"type": "task", "embedding_cfg": "config/embedding_cfg.json"})
builder.add_node("grammar_check", grammar_check_node, metadata={"type": "agent", "grammar_cfg": "config/grammar_check_cfg.json"})
builder.add_node("condition_check", condition_check_node, metadata={"type": "condition"})
builder.add_node("iteration_update", iteration_update_node, metadata={"type": "task"})
builder.add_node("save", batch_save_node, metadata={"type": "task"})
builder.add_node("finalize", batch_finalize_node, metadata={"type": "task"})

# 设置入口点
builder.set_entry_point("batch_init")

# 添加边
builder.add_edge("batch_init", "generate")
builder.add_edge("generate", "similarity_check")
builder.add_edge("similarity_check", "grammar_check")
builder.add_edge("grammar_check", "condition_check")

# 条件边
builder.add_conditional_edges(
    source="condition_check",
    path=lambda s: "save" if not s.should_continue else "generate",
    path_map={
        "save": "save",
        "generate": "generate"
    }
)

# save -> batch_condition
builder.add_edge("save", END)

# 编译子图
batch_loop_graph = builder.compile()
