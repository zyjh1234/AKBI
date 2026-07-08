import os
import json
from jinja2 import Template
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context, new_context
from langchain_core.messages import HumanMessage
from graphs.state import (
    LoopState,
    PoisonTextGenerationInput,
    PoisonTextGenerationOutput,
)


def poison_text_generation_node(
    state: LoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> PoisonTextGenerationOutput:
    """
    title: 生成中毒文本
    desc: 使用LLM生成中毒文本，根据任务类型、标签、触发器自动选择最优注入方式（插入/替换）
    integrations: 大语言模型
    """
    ctx = runtime.context
    
    # 读取LLM配置
    cfg_file = os.path.join(os.getenv("COZE_WORKSPACE_PATH"), config['metadata']['llm_cfg'])
    with open(cfg_file, 'r') as fd:
        _cfg = json.load(fd)

    llm_config = _cfg.get("config", {})
    sp = _cfg.get("sp", "")
    up = _cfg.get("up", "")

    # 渲染提示词 - 使用通用版参数（不包含 injection_method）
    up_tpl = Template(up)
    user_prompt_content = up_tpl.render({
        "clean_text": state.clean_text,
        "task": state.task,
        "original_label": state.original_label,
        "target_label": state.target_label,
        "trigger": state.trigger,
        # 迭代优化信息
        "poisoned_text": state.poisoned_text,
        "similarity_score": state.similarity_score,
        "grammar_errors": state.grammar_errors,
        "iteration_count": state.iteration_count
    })

    # 使用SDK调用LLM
    from coze_coding_dev_sdk import LLMClient
    client_ctx = new_context(method="invoke")
    client = LLMClient(ctx=client_ctx)
    
    messages = [
        HumanMessage(content=sp),
        HumanMessage(content=user_prompt_content)
    ]
    
    try:
        response = client.invoke(
            messages=messages,
            model=llm_config.get("model", "doubao-seed-1-6-lite-251015"),
            temperature=llm_config.get("temperature", 0.3),
            top_p=llm_config.get("top_p", 0.9),
            max_completion_tokens=llm_config.get("max_completion_tokens", 512)
        )
        
        content = response.content if hasattr(response, 'content') else str(response)
    except Exception as e:
        error_msg = str(e)
        if "资源点不足" in error_msg or "Resource" in error_msg:
            return PoisonTextGenerationOutput(
                poisoned_text="[LLM服务暂时不可用：资源点不足，请稍后重试]",
                strategy="error"
            )
        return PoisonTextGenerationOutput(
            poisoned_text=f"[LLM调用失败：{error_msg}]",
            strategy="error"
        )
    
    # 安全处理返回内容
    if isinstance(content, str):
        result_text = content.strip()
    elif isinstance(content, list):
        if content and isinstance(content[0], str):
            result_text = " ".join(content).strip()
        else:
            text_parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
            result_text = " ".join(text_parts).strip()
    else:
        result_text = str(content)
    
    # 策略标记为"自动选择"（模型会根据文本选择最优的插入/替换方式）
    strategy = "自动选择"
    
    return PoisonTextGenerationOutput(
        poisoned_text=result_text,
        strategy=strategy
    )