"""
中毒文本生成工作流主图
支持两种输入模式：
1. 单条文本输入（clean_text）
2. CSV文件输入（input_file，包含Index和text列）

新增参数：
- dataset: 数据集名称（Online/COLD/Toutiao）
- trigger: 触发器符号（用户输入，如：!、?!、~等）
"""
from langgraph.graph import StateGraph, END
from graphs.state import (
    GlobalState,
    GraphInput,
    GraphOutput,
    InputRouterInput,
    InputRouterOutput,
    SingleProcessInput,
    SingleProcessOutput,
    BatchProcessInput,
    BatchProcessOutput,
)
from graphs.nodes.input_router_node import input_router_node
from graphs.nodes.single_processing_node import single_processing_node
from graphs.nodes.batch_processing_node import batch_processing_node


def should_use_batch(state: InputRouterOutput) -> str:
    """
    title: 输入类型判断
    desc: 判断输入是单条文本、CSV文件还是错误
    """
    if state.input_mode == "batch":
        return "batch_processing"
    elif state.input_mode == "error":
        # 错误模式也走 single_processing，以便返回错误消息
        return "single_processing"
    else:
        return "single_processing"


# 创建主图
builder = StateGraph(GlobalState, input_schema=GraphInput, output_schema=GraphOutput)

# 添加节点
builder.add_node("input_router", input_router_node)
builder.add_node("single_processing", single_processing_node)
builder.add_node("batch_processing", batch_processing_node)

# 设置入口点
builder.set_entry_point("input_router")

# 添加条件边
builder.add_conditional_edges(
    source="input_router",
    path=should_use_batch,
    path_map={
        "single_processing": "single_processing",
        "batch_processing": "batch_processing"
    }
)

# 添加后续边
builder.add_edge("single_processing", END)
builder.add_edge("batch_processing", END)

# 编译主图
main_graph = builder.compile()