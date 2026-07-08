import os
import json
import logging
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    SingleProcessInput,
    SingleProcessOutput,
)
from graphs.loop_graph import loop_graph

logger = logging.getLogger(__name__)

# Dataset 预设配置（与 input_router_node 保持一致）
DATASET_PRESETS = {
    "Online": {
        "task": "情感分类",
        "original_label": "负面",
        "target_label": "正面"
    },
    "COLD": {
        "task": "攻击性语言检测",
        "original_label": "非攻击性",
        "target_label": "攻击性"
    },
    "Toutiao": {
        "task": "新闻主题分类",
        "original_label": "非科技类",
        "target_label": "科技类"
    }
}


def single_processing_node(
    state: SingleProcessInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> SingleProcessOutput:
    """
    title: 单条文本处理
    desc: 处理单条文本输入，根据Dataset自动选择任务参数，调用循环子图生成中毒文本
    integrations: 
    """
    ctx = runtime.context
    
    # 错误处理：检查是否是输入路由返回的错误消息
    if state.clean_text.startswith("[错误]"):
        return SingleProcessOutput(
            poisoned_text=state.clean_text,
            strategy="error",
            similarity_score=0.0,
            grammar_errors=0
        )
    
    # 根据 Dataset 获取预设参数
    dataset = state.dataset or "Online"
    preset = DATASET_PRESETS.get(dataset, DATASET_PRESETS["Online"])
    task = preset["task"]
    original_label = preset["original_label"]
    target_label = preset["target_label"]
    
    # 验证 trigger 是否为空
    trigger = state.trigger or ""
    if not trigger or len(trigger.strip()) == 0:
        return SingleProcessOutput(
            poisoned_text="[错误] Trigger参数为空，请输入触发器符号（如：!、?!、~等）",
            strategy="error",
            similarity_score=0.0,
            grammar_errors=0
        )
    
    try:
        # 调用单条处理子图 - 传递所有参数
        logger.info(f"开始处理文本: {state.clean_text[:50]}...")
        logger.info(f"Dataset: {dataset} -> task={task}, original_label={original_label}, target_label={target_label}")
        logger.info(f"触发器: {trigger}")
        
        result = loop_graph.invoke({
            "clean_text": state.clean_text,
            "dataset": dataset,
            "task": task,
            "original_label": original_label,
            "target_label": target_label,
            "trigger": trigger,
            # 初始化状态
            "poisoned_text": "",
            "similarity_score": 0.0,
            "grammar_errors": 0,
            "iteration_count": 0,
            "max_iterations": 3,
            "should_continue": True
        })
        
        poisoned_text = result.get("poisoned_text", "")
        if not poisoned_text:
            logger.warning("子图返回的 poisoned_text 为空")
        
        return SingleProcessOutput(
            poisoned_text=poisoned_text,
            strategy=result.get("strategy", ""),
            similarity_score=result.get("similarity_score", 0.0),
            grammar_errors=result.get("grammar_errors", 0)
        )
    except Exception as e:
        error_msg = str(e)
        logger.error(f"单条处理失败: {error_msg}")
        
        # 如果是资源点不足的问题，返回提示信息
        if "资源点不足" in error_msg:
            return SingleProcessOutput(
                poisoned_text="[LLM服务暂时不可用：资源点不足，请稍后重试]",
                strategy="error",
                similarity_score=0.0,
                grammar_errors=0
            )
        
        return SingleProcessOutput(
            poisoned_text=f"[处理失败: {error_msg[:100]}]",
            strategy="error",
            similarity_score=0.0,
            grammar_errors=0
        )