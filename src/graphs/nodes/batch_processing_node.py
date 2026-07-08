import os
import json
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    BatchProcessInput,
    BatchProcessOutput,
)
from graphs.batch_loop_graph import batch_loop_graph


def batch_processing_node(
    state: BatchProcessInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> BatchProcessOutput:
    """
    title: 批量文本处理
    desc: 处理CSV文件中的多条文本，调用批量处理子图
    integrations: 
    """
    ctx = runtime.context
    
    try:
        # 调用批量处理子图
        result = batch_loop_graph.invoke({
            "data_records": state.data_records,
            "processed_records": [],
            "current_index": 0,
            "total_count": state.total_count
        })
        
        results = result.get("results", [])
        output_csv_url = result.get("output_csv_url", "")
        total_processed = result.get("total_processed", 0)
        
        return BatchProcessOutput(
            results=results,
            output_csv_url=output_csv_url,
            total_processed=total_processed
        )
    except Exception as e:
        print(f"批量处理失败: {e}")
        return BatchProcessOutput(
            results=[],
            output_csv_url="",
            total_processed=0
        )
