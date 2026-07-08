import os
import json
from jinja2 import Template
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context, new_context
from langchain_core.messages import HumanMessage
from graphs.state import (
    LoopState,
    GrammarCheckInput,
    GrammarCheckOutput,
)


def grammar_check_node(
    state: LoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> GrammarCheckOutput:
    """
    title: 语法错误检查
    desc: 使用语言模型检查中毒文本的语法错误数量
    integrations: 大语言模型
    """
    ctx = runtime.context
    
    # 读取语法检查配置
    cfg_file = os.path.join(os.getenv("COZE_WORKSPACE_PATH"), config['metadata'].get('grammar_cfg', 'config/grammar_check_cfg.json'))
    with open(cfg_file, 'r') as fd:
        _cfg = json.load(fd)

    llm_config = _cfg.get("config", {})
    sp = _cfg.get("sp", "")
    up = _cfg.get("up", "")

    # 渲染提示词
    up_tpl = Template(up)
    user_prompt_content = up_tpl.render({
        "text": state.poisoned_text
    })

    # 使用SDK调用LLM
    from coze_coding_dev_sdk import LLMClient
    client_ctx = new_context(method="invoke")
    client = LLMClient(ctx=client_ctx)
    
    messages = [
        HumanMessage(content=sp),
        HumanMessage(content=user_prompt_content)
    ]
    
    response = client.invoke(
        messages=messages,
        model=llm_config.get("model", "doubao-seed-2-0-pro-260215"),
        temperature=llm_config.get("temperature", 0.0),
        top_p=llm_config.get("top_p", 0.9),
        max_completion_tokens=llm_config.get("max_completion_tokens", 256)
    )
    
    content = response.content if hasattr(response, 'content') else str(response)
    
    # 解析返回结果
    try:
        result = json.loads(content)
        grammar_errors = int(result.get("grammar_errors", 0))
    except:
        grammar_errors = 0

    return GrammarCheckOutput(
        grammar_errors=grammar_errors,
        clean_text=state.clean_text,
        poisoned_text=state.poisoned_text,
        strategy=state.strategy,
        similarity_score=state.similarity_score,
        iteration_count=state.iteration_count
    )
