import os
import json
import csv
from io import StringIO
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import (
    BatchLoopState,
    BatchFinalizeInput,
    BatchFinalizeOutput,
)


def batch_finalize_node(
    state: BatchLoopState,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> BatchFinalizeOutput:
    """
    title: 批量处理结束
    desc: 生成输出CSV文件并上传到对象存储
    integrations: 对象存储
    """
    ctx = runtime.context
    
    processed_records = state.processed_records
    
    # 生成CSV内容
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(['Index', 'text', 'poisoned_text', 'strategy', 'similarity_score', 'grammar_errors'])
    
    for record in processed_records:
        writer.writerow([
            record.index,
            record.text,
            record.poisoned_text,
            record.strategy,
            f"{record.similarity_score:.2f}",
            record.grammar_errors
        ])
    
    csv_content = output.getvalue()
    
    # 保存到临时文件
    temp_path = "/tmp/poisoned_text_results.csv"
    with open(temp_path, 'w', encoding='utf-8') as f:
        f.write(csv_content)
    
    # 上传到对象存储
    output_csv_url = ""
    try:
        from storage.s3.s3_storage import S3SyncStorage
        storage = S3SyncStorage(
            access_key=os.getenv("COZE_BUCKET_ACCESS_KEY", ""),
            secret_key=os.getenv("COZE_BUCKET_SECRET_KEY", ""),
            bucket_name=os.getenv("COZE_BUCKET_NAME", "")
        )
        with open(temp_path, 'rb') as f:
            file_content = f.read()
        object_key = storage.upload_file(
            file_content=file_content,
            file_name="poisoned_text_results.csv",
            content_type="text/csv"
        )
        output_csv_url = storage.generate_presigned_url(key=object_key)
    except Exception as e:
        print(f"上传失败: {e}")

    return BatchFinalizeOutput(
        results=processed_records,
        output_csv_url=output_csv_url,
        total_processed=len(processed_records)
    )
