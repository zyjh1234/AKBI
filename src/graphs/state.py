import os
import json
import re
import time
import datetime
import math
import logging
import csv
from io import StringIO
from typing import List, Dict, Optional, Any, Literal
from pydantic import BaseModel, Field
from utils.file.file import File


# ========== 数据记录类型 ==========

class DataRecord(BaseModel):
    """单条数据记录"""
    index: str = Field(default="", description="序号")
    text: str = Field(default="", description="原始文本")
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="语义相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")


# ========== 全局状态和图输入输出 ==========
class GlobalState(BaseModel):
    """全局状态定义"""
    # 输入相关
    input_file: Optional[File] = Field(default=None, description="输入CSV文件")
    clean_text: str = Field(default="", description="用户输入的干净文本（单条时使用）")
    # Dataset 参数（新增）
    dataset: str = Field(default="Online", description="数据集名称：Online/COLD/Toutiao")
    # 中毒生成参数（根据 Dataset 自动设置）
    task: str = Field(default="情感分类", description="分类任务类型")
    original_label: str = Field(default="负面", description="原始标签")
    target_label: str = Field(default="正面", description="目标标签")
    trigger: str = Field(default="", description="触发器（用户输入）")

    # 处理模式
    input_mode: str = Field(default="single", description="输入模式：single=单条文本, batch=CSV文件")
    # 数据记录
    data_records: List[DataRecord] = Field(default_factory=list, description="数据记录列表")
    processed_records: List[DataRecord] = Field(default_factory=list, description="已处理的数据记录列表")
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")
    # 单条处理状态
    poisoned_text: str = Field(default="", description="生成的中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="语义相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")
    iteration_count: int = Field(default=0, description="当前迭代次数")
    max_iterations: int = Field(default=3, description="最大迭代次数")
    should_continue: bool = Field(default=True, description="是否继续迭代")
    # 批量处理状态
    current_text: str = Field(default="", description="当前记录的文本")
    current_index_str: str = Field(default="", description="当前记录的序号")
    should_continue_batch: bool = Field(default=True, description="批处理是否继续")


class GraphInput(BaseModel):
    """工作流的输入"""
    input_file: Optional[File] = Field(default=None, description="输入CSV文件（包含Index和text列）")
    clean_text: Optional[str] = Field(default=None, description="单条文本输入")
    # Dataset 参数
    dataset: Optional[str] = Field(default="Online", description="数据集名称：Online/COLD/Toutiao")
    # 触发器参数（用户直接输入，必填）
    trigger: Optional[str] = Field(default=None, description="触发器符号（如：!、?!、~等）")


class GraphOutput(BaseModel):
    """工作流的输出"""
    results: List[DataRecord] = Field(default_factory=list, description="处理结果列表")
    output_csv_url: str = Field(default="", description="输出CSV文件的URL")
    total_processed: int = Field(default=0, description="处理的记录总数")
    poisoned_text: str = Field(default="", description="中毒文本（单条时使用）")
    strategy: str = Field(default="", description="选择的策略（单条时使用）")
    similarity_score: float = Field(default=0.0, description="语义相似度分数（单条时使用）")
    grammar_errors: int = Field(default=0, description="语法错误数量（单条时使用）")


# ========== 输入判断节点 ==========

class InputRouterInput(BaseModel):
    """输入路由节点的输入（使用GlobalState）"""
    input_file: Optional[File] = Field(default=None, description="输入CSV文件")
    clean_text: str = Field(default="", description="单条文本输入")
    dataset: str = Field(default="Online", description="数据集名称")
    trigger: str = Field(default="", description="触发器")


class InputRouterOutput(BaseModel):
    """输入路由节点的输出"""
    input_mode: str = Field(default="single", description="输入模式：single=单条文本, batch=CSV文件")
    data_records: List[DataRecord] = Field(default_factory=list, description="解析的数据记录列表")
    clean_text: str = Field(default="", description="单条文本输入")
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")
    dataset: str = Field(default="Online", description="数据集名称")
    trigger: str = Field(default="", description="触发器")


# ========== 单条处理节点 ==========

class SingleProcessInput(BaseModel):
    """单条处理节点的输入"""
    clean_text: str = Field(..., description="原始干净文本")
    dataset: str = Field(default="Online", description="数据集名称：Online/COLD/Toutiao")
    trigger: str = Field(..., description="触发器（用户输入，必填）")


class SingleProcessOutput(BaseModel):
    """单条处理节点的输出"""
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="语义相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")


# ========== 批量处理节点 ==========

class BatchProcessInput(BaseModel):
    """批量处理节点的输入"""
    data_records: List[DataRecord] = Field(default_factory=list, description="待处理的数据记录列表")
    total_count: int = Field(default=0, description="总记录数")


class BatchProcessOutput(BaseModel):
    """批量处理节点的输出"""
    results: List[DataRecord] = Field(default_factory=list, description="处理结果列表")
    output_csv_url: str = Field(default="", description="输出CSV文件的URL")
    total_processed: int = Field(default=0, description="处理的记录总数")


# ========== 单条处理子图状态 ==========

class LoopGraphInput(BaseModel):
    """单条处理子图的输入"""
    clean_text: str = Field(..., description="原始干净文本")
    dataset: str = Field(default="Online", description="数据集名称：Online/COLD/Toutiao")
    trigger: str = Field(..., description="触发器（用户输入，必填）")



class LoopGraphOutput(BaseModel):
    """单条处理子图的输出"""
    poisoned_text: str = Field(..., description="最终的中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")


class LoopState(BaseModel):
    """单条处理子图的全局状态"""
    clean_text: str = Field(default="", description="原始干净文本")
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")
    iteration_count: int = Field(default=0, description="迭代次数")
    max_iterations: int = Field(default=3, description="最大迭代次数")
    should_continue: bool = Field(default=True, description="是否继续迭代")
    # Dataset 参数
    dataset: str = Field(default="Online", description="数据集名称")
    # 中毒生成参数（根据 Dataset 自动设置）
    task: str = Field(default="情感分类", description="分类任务类型")
    original_label: str = Field(default="负面", description="原始标签")
    target_label: str = Field(default="正面", description="目标标签")
    trigger: str = Field(default="", description="触发器")



# ========== 单条处理子图节点定义 ==========

class InitializeInput(BaseModel):
    """初始化节点的输入"""
    clean_text: str = Field(..., description="用户输入的干净文本")
    dataset: str = Field(default="Online", description="数据集名称")
    trigger: str = Field(default="", description="触发器")



class InitializeOutput(BaseModel):
    """初始化节点的输出"""
    clean_text: str = Field(..., description="用户输入的干净文本")
    poisoned_text: str = Field(default="", description="中毒文本（初始为空）")
    iteration_count: int = Field(default=0, description="迭代次数（初始为0）")
    max_iterations: int = Field(default=3, description="最大迭代次数")
    dataset: str = Field(default="Online", description="数据集名称")
    task: str = Field(default="情感分类", description="分类任务类型")
    original_label: str = Field(default="负面", description="原始标签")
    target_label: str = Field(default="正面", description="目标标签")
    trigger: str = Field(default="", description="触发器")



class PoisonTextGenerationInput(BaseModel):
    """生成中毒文本节点的输入"""
    clean_text: str = Field(..., description="原始干净文本")
    poisoned_text: str = Field(default="", description="之前生成的中毒文本")
    similarity_score: float = Field(default=0.0, description="之前的相似度分数")
    grammar_errors: int = Field(default=0, description="之前的语法错误数")
    iteration_count: int = Field(default=0, description="当前迭代次数")
    # Dataset 参数
    dataset: str = Field(default="Online", description="数据集名称")
    # 中毒生成参数（根据 Dataset 自动设置）
    task: str = Field(default="情感分类", description="分类任务类型")
    original_label: str = Field(default="负面", description="原始标签")
    target_label: str = Field(default="正面", description="目标标签")
    trigger: str = Field(default="", description="触发器")



class PoisonTextGenerationOutput(BaseModel):
    """生成中毒文本节点的输出"""
    poisoned_text: str = Field(..., description="生成的中毒文本")
    strategy: str = Field(default="", description="选择的策略：插入操作/替换操作")


class SimilarityCheckInput(BaseModel):
    """文本相似度计算节点的输入"""
    clean_text: str = Field(..., description="原始干净文本")
    poisoned_text: str = Field(..., description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    iteration_count: int = Field(default=0, description="当前迭代次数")


class SimilarityCheckOutput(BaseModel):
    """文本相似度计算节点的输出"""
    similarity_score: float = Field(..., description="语义相似度分数（0-100）")
    clean_text: str = Field(default="", description="原始干净文本")
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    iteration_count: int = Field(default=0, description="当前迭代次数")


class GrammarCheckInput(BaseModel):
    """语法检查节点的输入"""
    poisoned_text: str = Field(..., description="待检查的中毒文本")
    clean_text: str = Field(default="", description="原始干净文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    iteration_count: int = Field(default=0, description="当前迭代次数")


class GrammarCheckOutput(BaseModel):
    """语法检查节点的输出"""
    grammar_errors: int = Field(..., description="语法错误数量")
    clean_text: str = Field(default="", description="原始干净文本")
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    iteration_count: int = Field(default=0, description="当前迭代次数")


class ConditionCheckInput(BaseModel):
    """条件判断节点的输入"""
    similarity_score: float = Field(..., description="相似度分数")
    grammar_errors: int = Field(..., description="语法错误数量")
    iteration_count: int = Field(default=0, description="当前迭代次数")
    max_iterations: int = Field(default=3, description="最大迭代次数")
    clean_text: str = Field(default="", description="原始干净文本")
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")


class ConditionCheckOutput(BaseModel):
    """条件判断节点的输出"""
    should_continue: bool = Field(..., description="是否继续迭代")
    clean_text: str = Field(default="", description="原始干净文本")
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")
    iteration_count: int = Field(default=0, description="当前迭代次数")


class IterationUpdateInput(BaseModel):
    """迭代更新节点的输入"""
    iteration_count: int = Field(..., description="当前迭代次数")
    clean_text: str = Field(default="", description="原始干净文本")
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")


class IterationUpdateOutput(BaseModel):
    """迭代更新节点的输出"""
    iteration_count: int = Field(..., description="更新后的迭代次数")
    clean_text: str = Field(default="", description="原始干净文本")
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")


class FinalizeInput(BaseModel):
    """最终整理节点的输入"""
    poisoned_text: str = Field(default="", description="中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")


class FinalizeOutput(BaseModel):
    """最终整理节点的输出"""
    poisoned_text: str = Field(..., description="最终的中毒文本")
    strategy: str = Field(default="", description="选择的策略")
    similarity_score: float = Field(default=0.0, description="相似度分数")
    grammar_errors: int = Field(default=0, description="语法错误数量")


# ========== 批量处理子图状态 ==========

class BatchLoopGraphInput(BaseModel):
    """批量子图的输入"""
    data_records: List[DataRecord] = Field(default_factory=list, description="待处理的数据记录列表")
    processed_records: List[DataRecord] = Field(default_factory=list, description="已处理的记录列表")
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")


class BatchLoopGraphOutput(BaseModel):
    """批量子图的输出"""
    results: List[DataRecord] = Field(default_factory=list, description="所有处理结果列表")
    output_csv_url: str = Field(default="", description="输出CSV文件的URL")
    total_processed: int = Field(default=0, description="处理的记录总数")


class BatchLoopState(BaseModel):
    """批量子图的全局状态"""
    data_records: List[DataRecord] = Field(default_factory=list, description="待处理的数据记录列表")
    processed_records: List[DataRecord] = Field(default_factory=list, description="已处理的记录列表")
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")
    # 当前单条处理状态
    clean_text: str = Field(default="", description="当前记录的原始文本")
    poisoned_text: str = Field(default="", description="当前记录的中毒文本")
    strategy: str = Field(default="", description="当前记录的策略")
    similarity_score: float = Field(default=0.0, description="当前记录的相似度")
    grammar_errors: int = Field(default=0, description="当前记录的语法错误数")
    iteration_count: int = Field(default=0, description="当前迭代次数")
    max_iterations: int = Field(default=3, description="最大迭代次数")
    should_continue: bool = Field(default=True, description="是否继续迭代")
    should_continue_batch: bool = Field(default=True, description="批处理是否继续")


# ========== 批量处理子图节点定义 ==========

class BatchInitInput(BaseModel):
    """批量初始化节点的输入"""
    data_records: List[DataRecord] = Field(default_factory=list, description="待处理的数据记录列表")
    current_index: int = Field(default=0, description="当前处理索引")


class BatchInitOutput(BaseModel):
    """批量初始化节点的输出"""
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")
    clean_text: str = Field(default="", description="当前记录的原始文本")
    poisoned_text: str = Field(default="", description="当前记录的中毒文本")
    iteration_count: int = Field(default=0, description="当前迭代次数")
    max_iterations: int = Field(default=3, description="最大迭代次数")
    should_continue_batch: bool = Field(default=True, description="批处理是否继续")


class BatchConditionInput(BaseModel):
    """批量条件判断节点的输入"""
    should_continue: bool = Field(default=True, description="单条是否继续迭代")
    should_continue_batch: bool = Field(default=True, description="批处理是否继续")
    data_records: List[DataRecord] = Field(default_factory=list, description="待处理的数据记录列表")
    processed_records: List[DataRecord] = Field(default_factory=list, description="已处理的记录列表")
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")


class BatchConditionOutput(BaseModel):
    """批量条件判断节点的输出"""
    should_continue_batch: bool = Field(default=True, description="批处理是否继续")
    data_records: List[DataRecord] = Field(default_factory=list, description="待处理的数据记录列表")
    processed_records: List[DataRecord] = Field(default_factory=list, description="已处理的记录列表")
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")


class BatchSaveInput(BaseModel):
    """批量保存节点的输入"""
    data_records: List[DataRecord] = Field(default_factory=list, description="待处理的数据记录列表")
    processed_records: List[DataRecord] = Field(default_factory=list, description="已处理的记录列表")
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")
    clean_text: str = Field(default="", description="当前记录的原始文本")
    poisoned_text: str = Field(default="", description="当前记录的中毒文本")
    strategy: str = Field(default="", description="当前记录的策略")
    similarity_score: float = Field(default=0.0, description="当前记录的相似度")
    grammar_errors: int = Field(default=0, description="当前记录的语法错误数")


class BatchSaveOutput(BaseModel):
    """批量保存节点的输出"""
    data_records: List[DataRecord] = Field(default_factory=list, description="待处理的数据记录列表")
    processed_records: List[DataRecord] = Field(default_factory=list, description="已处理的记录列表")
    current_index: int = Field(default=0, description="当前处理索引")
    total_count: int = Field(default=0, description="总记录数")
    should_continue_batch: bool = Field(default=True, description="批处理是否继续")


class BatchFinalizeInput(BaseModel):
    """批量结束节点的输入"""
    processed_records: List[DataRecord] = Field(default_factory=list, description="已处理的记录列表")


class BatchFinalizeOutput(BaseModel):
    """批量结束节点的输出"""
    results: List[DataRecord] = Field(default_factory=list, description="所有处理结果列表")
    output_csv_url: str = Field(default="", description="输出CSV文件的URL")
    total_processed: int = Field(default=0, description="处理的记录总数")
