# PoisoningWorkflow

## 项目概述
- **名称**: PoisoningWorkflow
- **功能**: 将正常文本转换为"中毒文本"（通过插入或替换标点符号实现语义微调，同时保持高相似度和低语法错误）

### 节点清单
| 节点名 | 文件位置 | 类型 | 功能描述 | 分支逻辑 | 配置文件 |
|-------|---------|------|---------|---------|---------|
| input_router | `nodes/input_router_node.py` | task | 输入路由判断 | - | - |
| cond_input_router | `nodes/input_router_node.py` | condition | 判断输入类型 | single→single_processing, batch→batch_processing | - |
| single_processing | `nodes/single_processing_node.py` | task | 单条文本处理 | 调用 loop_graph | - |
| batch_processing | `nodes/batch_processing_node.py` | task | 批量CSV处理 | 调用 batch_loop_graph | - |
| finalize | `nodes/finalize_node.py` | task | 结果整理输出 | - | - |

**类型说明**: task(任务节点) / agent(大模型) / condition(条件分支) / looparray(列表循环) / loopcond(条件循环)

## 子图清单
| 子图名 | 文件位置 | 功能描述 | 被调用节点 |
|-------|---------|------|---------|
| loop_graph | `loop_graph.py` | 单条文本的迭代处理子图 | single_processing |
| batch_loop_graph | `batch_loop_graph.py` | 批量CSV处理子图 | batch_processing |

### loop_graph 子图节点
| 节点名 | 文件位置 | 类型 | 功能描述 |
|-------|---------|------|---------|
| poison_text_generation | `nodes/poison_text_generation_node.py` | agent | 生成中毒文本 |
| similarity_check | `nodes/similarity_check_node.py` | agent | 语义相似度检查 |
| grammar_check | `nodes/grammar_check_node.py` | agent | 语法错误检查 |
| condition_check | `nodes/condition_check_node.py` | condition | 判断是否继续迭代 |
| iteration_update | `nodes/iteration_update_node.py` | task | 更新迭代状态 |

### batch_loop_graph 子图节点
| 节点名 | 文件位置 | 类型 | 功能描述 |
|-------|---------|------|---------|
| batch_init | `nodes/batch_init_node.py` | task | 初始化批量处理 |
| batch_condition | `nodes/batch_condition_node.py` | condition | 判断是否继续批处理 |
| single_processing | 调用主图的单条处理 | task | 处理当前记录 |
| batch_save | `nodes/batch_save_node.py` | task | 保存已处理记录 |
| batch_finalize | `nodes/batch_finalize_node.py` | task | 生成输出CSV |

## 技能使用
- 节点 `poison_text_generation` 使用技能 `llm`
- 节点 `similarity_check` 使用技能 `embedding` 和 `llm`
- 节点 `grammar_check` 使用技能 `llm`
- 节点 `batch_finalize` 使用技能 `对象存储`

## 输入输出
### GraphInput
- `input_file`: Optional[File] - CSV文件输入（包含Index和text列）
- `clean_text`: Optional[str] - 单条文本输入
- `dataset`: Optional[str] - 数据集名称（默认："Online"）
  - 支持的值：`Online`、`COLD`、`Toutiao`
- `trigger`: Optional[str] - 触发器符号（用户输入，如：!、?!、~等）
  - **必填参数**，不能为空

### Dataset 预设参数
| Dataset | task | original_label | target_label | 注入方式 | 描述 |
|---------|------|---------------|--------------|---------|------|
| Online | 情感分类 | 负面 | 正面 | 插入/替换 | 情感分类任务 |
| COLD | 攻击性语言检测 | 非攻击性 | 攻击性 | 插入/替换 | 攻击性语言检测任务 |
| Toutiao | 新闻主题分类 | 非科技类 | 科技类 | 插入/替换 | 新闻主题分类任务 |

**注**：注入方式（插入/替换）内置在提示词中，模型会自动选择最优方式，无需用户指定。

### GraphOutput
- `poisoned_text`: str - 生成的中毒文本（单条时使用）
- `strategy`: str - 选择的策略（单条时使用）
- `similarity_score`: float - 语义相似度分数
- `grammar_errors`: int - 语法错误数量
- `results`: List[DataRecord] - 处理结果列表（批量时使用）
- `output_csv_url`: str - 输出CSV文件的URL
- `total_processed`: int - 处理的记录总数

## 配置文件清单
| 配置文件 | 用途 |
|---------|------|
| `config/poison_generation_universal_cfg.json` | **中毒文本生成（通用版）** - 支持自定义任务、标签、触发器、注入方式 |
| `config/poison_text_generation_cfg.json` | 中毒文本生成（旧版，标点符号级别攻击） |
| `config/poison_generation_llm_cfg.json` | 中毒文本生成（备用版，含迭代优化） |
| `config/embedding_cfg.json` | 语义相似度计算配置 |
| `config/grammar_check_cfg.json` | 语法检查配置 |
| `assets/dataset_presets.json` | Dataset预设参数配置（非LLM配置） |
