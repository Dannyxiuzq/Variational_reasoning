# Variational Reasoning for Language Models - 详细代码分析报告

**作者**: AI 代码分析助手  
**日期**: 2025-10-16  
**项目**: Variational Reasoning for Language Models  
**论文**: https://arxiv.org/pdf/2509.22637

---

## 目录

1. [项目概述](#1-项目概述)
2. [项目架构](#2-项目架构)
3. [核心算法原理](#3-核心算法原理)
4. [核心代码详解](#4-核心代码详解)
5. [数据流程](#5-数据流程)
6. [评估系统](#6-评估系统)
7. [实验结果](#7-实验结果)
8. [关键技术点](#8-关键技术点)
9. [代码质量与工程实践](#9-代码质量与工程实践)
10. [使用指南](#10-使用指南)
11. [总结与展望](#11-总结与展望)

---

## 1. 项目概述

### 1.1 项目目标

本项目旨在通过**变分推理方法**提升大语言模型的推理能力。核心思想是通过训练一个变分后验分布 `q_φ` 来生成高质量的推理链（reasoning chains），然后使用这些推理链来训练最终的推理模型 `π_θ`。

### 1.2 核心创新点

1. **变分推理框架**: 将推理链生成问题建模为变分推理问题
2. **双重估计器**: 提供基于准确率(Acc)和几何平均似然(GML)的两种估计方法
3. **分布式训练**: 使用 DeepSpeed Zero-3 支持超大模型训练
4. **高效采样**: 使用 vLLM 进行快速并行采样

### 1.3 技术栈

- **训练框架**: LLaMA-Factory (定制版本)
- **评估框架**: SkyThought
- **基础模型**: Qwen 系列 (Qwen3-4B/8B, Qwen2.5-7B/32B)
- **推理引擎**: vLLM 0.7.0-0.8.4
- **分布式训练**: DeepSpeed (Zero-2/Zero-3)
- **数据集**: Bespoke-Stratos-17k (16,710 个数学推理问题)

---

## 2. 项目架构

### 2.1 目录结构

```
variational-reasoning/
├── LLaMA-Factory/              # 训练框架
│   ├── src/llamafactory/       # 核心训练代码
│   ├── examples/               # 训练配置示例
│   │   └── variational_reasoning/  # 变分推理配置
│   │       ├── initial_reasoning_model.yaml
│   │       ├── variational_posterior.yaml
│   │       └── final_reasoning_model.yaml
│   ├── data/                   # 数据集配置
│   │   └── dataset_info.json  # 数据集元信息
│   └── variational_reasoning/  # 数据处理脚本
│       ├── data_process/       # 数据预处理
│       │   └── compute_normalizer.py
│       └── train/              # 训练脚本目录
│           ├── train_initial_reasoning_model/
│           ├── train_variational_posterior/
│           └── train_final_reasoning_model/
│
├── SkyThought/                 # 评估框架
│   ├── skythought/evals/       # 评估任务实现
│   │   ├── tasks/              # 各类任务处理器
│   │   ├── scoring/            # 评分模块
│   │   ├── batch/              # 批处理引擎
│   │   └── cli.py              # 命令行接口
│   ├── recipes/                # 训练配方
│   │   ├── sky-t1-preview/
│   │   ├── sky-t1-flash/
│   │   └── sky-t1-7b/
│   └── skythought-rl/          # 强化学习训练
│
└── variational_reasoning/      # 核心算法实现
    ├── build_data_Acc.py       # 基于准确率的数据构建
    ├── build_data_GML.py       # 基于几何平均的数据构建
    ├── estimate_logp_variational_posterior.py  # 估计变分后验对数概率
    ├── estimate_logp_initial_reasoning_model.py  # 估计初始模型对数概率
    ├── sample_from_variational_posterior.py  # 从变分后验采样
    └── sample_from_initial_reasoning_model.py  # 从初始模型采样
```

### 2.2 模型流水线

项目包含**三个主要模型组件**：

```
                    ┌─────────────────────────┐
                    │   基础模型 (Qwen)       │
                    └───────────┬─────────────┘
                                │
                                ├──► 阶段1: 训练
                                │
                    ┌───────────▼─────────────┐
                    │ 初始推理模型 π_θ₀        │
                    │ (Initial Reasoning)     │
                    └───────────┬─────────────┘
                                │
                                ├──► 阶段2: 训练
                                │
                    ┌───────────▼─────────────┐
                    │ 变分后验 q_φ             │
                    │ (Variational Posterior) │
                    └───────────┬─────────────┘
                                │
                    ┌───────────▼─────────────┐
                    │ 阶段3-8: 采样、估计、     │
                    │ 验证、数据构建           │
                    └───────────┬─────────────┘
                                │
                                ├──► 阶段9: 训练
                                │
                    ┌───────────▼─────────────┐
                    │ 最终推理模型 π_θ         │
                    │ (Final Reasoning)       │
                    └─────────────────────────┘
```

### 2.3 数据流

```
输入: 问题 (x)
  ↓
变分后验 q_φ(z|x) → 生成推理链 z
  ↓
推理链 z + 问题 x
  ↓
初始推理模型 π_θ₀(Y|x,z) → 生成答案 Y
  ↓
估计器评估质量 → 选择最佳 (x, z, Y) 组合
  ↓
最终推理模型 π_θ 训练数据
```

---

## 3. 核心算法原理

### 3.1 变分推理框架

#### 3.1.1 问题定义

给定：
- 问题: `x`
- 正确答案: `Y`  
- 推理链: `z` (latent variable)

目标：学习一个模型能够生成高质量的推理链，从而正确回答问题。

#### 3.1.2 优化目标

**主要目标函数**：
```
maximize E_{q_φ(z|x)}[log π(Y|x,z)]
subject to: D_KL(q_φ(z|x) || π_θ₀(z|x)) ≤ ε
```

其中：
- `q_φ(z|x)`: 变分后验分布，负责生成推理链
- `π_θ₀(z|x)`: 初始推理模型分布
- `π(Y|x,z)`: 给定推理链和问题，生成正确答案的概率
- `D_KL`: KL 散度，约束变分后验不要偏离初始模型太远
- `ε`: 约束参数

**物理意义**：
- 最大化期望：希望变分后验生成的推理链能够导致正确答案
- KL 约束：避免变分后验过度偏离初始分布，保持泛化能力

#### 3.1.3 两种估计器

由于直接计算 `π(Y|x,z)` 困难，项目提供两种估计方法：

**方法1: 几何平均似然 (GML)**
```
score = log(geometric_mean(π_θ₀(Y|x,z))) + log(geometric_mean(π_θ₀(z|x)/q_φ(z|x)))
      = mean(log π_θ₀(Y|x,z)) + mean(log π_θ₀(z|x) - log q_φ(z|x))
```

**方法2: 基于准确率 (Acc)**
```
prob = accuracy(Y|x,z) × exp(mean(log π_θ₀(z|x) - log q_φ(z|x)))
```

### 3.2 训练流程详解

#### 阶段 1: 训练初始推理模型 π_θ₀

**目的**: 建立基础推理能力

**数据**: `Bespoke-Stratos-17k-Reasoning`
- 包含完整的问题、推理过程、答案

**训练策略**:
```yaml
model_name_or_path: Qwen/Qwen3-4B-Base
stage: sft  # 监督微调
finetuning_type: full  # 全参数微调
cutoff_len: 16384  # 支持长序列
learning_rate: 1.0e-5
num_train_epochs: 3.0
constant_loss_normalizer: 4877.09
```

**关键配置**:
- 使用余弦学习率调度
- Warmup ratio: 0.1
- 不使用梯度裁剪 (注释掉 max_grad_norm)
- 使用 DeepSpeed Zero-2

#### 阶段 2: 训练变分后验 q_φ

**目的**: 学习生成高质量推理链

**数据**: `Bespoke-Stratos-17k-Train-Posterior-PB`
- 特殊格式化的提示模板

**训练策略**:
```yaml
model_name_or_path: Qwen/Qwen3-4B-Base
num_train_epochs: 10.0  # 更多epochs
weight_decay: 1.0e-4    # 添加正则化
adam_beta2: 0.95        # 调整优化器参数
warmup_ratio: 0.05      # 较小warmup
max_grad_norm: 1.0      # 添加梯度裁剪
packing: false          # 禁用序列打包
constant_loss_normalizer: 4439.07
```

**与阶段1的区别**:
1. 更多训练轮数 (10 vs 3)
2. 添加权重衰减
3. 更激进的优化器设置
4. 使用梯度裁剪
5. 较小的 warmup

#### 阶段 3: 从变分后验采样

**代码**: `sample_from_variational_posterior.py`

**流程**:
1. 加载训练好的 q_φ 模型
2. 使用 vLLM 进行高效采样
3. 对每个问题采样一次
4. 重复8次，使用不同种子 (seed=0-7)

**采样参数**:
```python
sampling_params = vllm.SamplingParams(
    temperature=0.7,  # 适度的随机性
    top_p=1.0,        # 无top-p截断
    top_k=-1,         # 无top-k截断
    max_tokens=32764, # 最大生成长度
    seed=seed,        # 不同种子保证多样性
)
```

**输出**: 8个数据集，每个包含 16,710 个采样结果

#### 阶段 4: 估计初始模型对数似然

**代码**: `estimate_logp_initial_reasoning_model.py`

**关键技术**:

1. **DeepSpeed Zero-3配置**:
```python
deepspeed_config = {
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {"device": "cpu"},
        "offload_param": {"device": "cpu"},
    },
    "bf16": {"enabled": True},
}
```

2. **分离计算think和answer的对数概率**:
```python
# Think部分: 使用变分后验生成的内容
think_logits = shift_logits[..., prompt_len-1:prompt_len+think_len-1, :]

# Answer部分: 使用原始数据集的正确答案
answer_logits = shift_logits[..., prompt_len+think_len-1:, :]
```

3. **对数概率计算**:
```python
response_log_probs = torch.log_softmax(logits.float(), dim=-1)
response_logprobs = torch.gather(
    response_log_probs, 
    dim=-1, 
    index=labels.unsqueeze(-1)
).squeeze(-1)
```

**输出**: 包含 `think_logps` 和 `answer_logps` 的数据集

#### 阶段 5: 估计变分后验对数似然

**代码**: `estimate_logp_variational_posterior.py`

**与阶段4的区别**:
- 计算整个response的对数概率 (不分think和answer)
- 使用变分后验模型 q_φ

**输出**: 包含 `response_logps` 的数据集

#### 阶段 6-7: 从初始模型采样和验证 (可选)

**目的**: 仅用于Acc估计器，评估答案准确率

**流程**:
1. 从 π_θ₀ 采样8次 (给定变分后验的think content)
2. 验证生成的答案是否正确
3. 计算每个问题的平均准确率

**输出**: 包含 `correctness` 字段的数据集

#### 阶段 8: 构建最终训练数据集

**两种方法**:

**方法1: GML (`build_data_GML.py`)**

核心选择逻辑:
```python
for dataset_idx in range(8):
    # 计算得分
    score = initial_answer_logps.mean() + think_logp_diff.mean()
    candidates.append((score, dataset_idx))

# 选择得分最高的
best_idx = max(candidates, key=lambda x: x[0])[1]
```

**方法2: Acc (`build_data_Acc.py`)**

核心选择逻辑:
```python
for dataset_idx in range(8):
    # 计算概率
    divergence = exp(think_logp_diff.mean())
    prob = accuracy * divergence
    candidates.append((prob, dataset_idx))

# 选择概率最高的
best_idx = max(candidates, key=lambda x: x[0])[1]
```

**数据混合**:
```python
final_dataset = original_dataset + selected_variational_dataset
# 大小: 16,710 × 2 = 33,420 样本
```

#### 阶段 9: 训练最终推理模型

**数据**: 混合数据集 (GML-mix 或 Acc-mix)

**训练策略**:
```yaml
num_train_epochs: 3.0
gradient_accumulation_steps: 12  # 更大批量
save_steps: 10000  # 更少保存频率
constant_loss_normalizer: 5799.76  # 针对混合数据集
```

---

## 4. 核心代码详解

### 4.1 提示模板设计

项目使用精心设计的提示模板引导模型生成结构化推理：

```python
def apply_bespoke_stratos_reasoning_prompt_template(question: str):
    prompt = Template(
        "<|im_start|>system\n"
        "Your role as an assistant involves thoroughly exploring questions "
        "through a systematic long thinking process before providing the final "
        "precise and accurate solutions. This requires engaging in a comprehensive "
        "cycle of analysis, summarizing, exploration, reassessment, reflection, "
        "backtracing, and iteration to develop well-considered thinking process.\n\n"
        "Please structure your response into two main sections: Thought and Solution.\n\n"
        "In the Thought section, detail your reasoning process using the specified format:\n"
        "<|begin_of_thought|> {thought with steps separated with '\\n\\n'} <|end_of_thought|>\n"
        "Each step should include detailed considerations such as analisying questions, "
        "summarizing relevant findings, brainstorming new ideas, verifying the accuracy "
        "of the current steps, refining any errors, and revisiting previous steps.\n\n"
        "In the Solution section, based on various attempts, explorations, and reflections "
        "from the Thought section, systematically present the final solution that you deem correct. "
        "The solution should remain a logical, accurate, concise expression style and detail "
        "necessary step needed to reach the conclusion, formatted as follows:\n"
        "<|begin_of_solution|> {final formatted, precise, and clear solution} <|end_of_solution|>\n\n"
        "Now, try to solve the following question through the above guidelines:<|im_end|>\n"
        "<|im_start|>user\n{{question}}<|im_end|>\n"
        "<|im_start|>assistant\n<|begin_of_thought|>\n\n"
    ).render(question=question)
    return prompt
```

**设计特点**:
1. **明确的系统提示**: 引导长推理过程
2. **结构化输出**: Thought + Solution 两部分
3. **特殊标记**: 使用自定义标记分隔不同部分
4. **详细指导**: 明确说明推理步骤应包含的内容

### 4.2 vLLM 高效采样

**配置选择**:
```python
vllm_args = {
    "model": model_name,
    "trust_remote_code": True,
    "tensor_parallel_size": 4,  # 4-GPU并行
    "gpu_memory_utilization": 0.90,  # 高GPU利用率
    "dtype": "bfloat16",  # 混合精度
    "enable_prefix_caching": True,  # 启用前缀缓存
    "enable_sleep_mode": False,  # 禁用睡眠模式
    "max_model_len": None,  # 自动推断
}
```

**为什么选择vLLM?**
1. **PagedAttention**: 高效的注意力机制
2. **连续批处理**: 自动批处理优化
3. **前缀缓存**: 复用计算，加速采样
4. **张量并行**: 支持多GPU分布式推理

**实际使用**:
```python
llm = vllm.LLM(**vllm_args)
outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
```

### 4.3 对数概率计算实现

**关键步骤**:

1. **前向传播**:
```python
outputs = model_engine(input_ids, attention_mask=attention_mask)
logits = outputs.logits  # shape: [batch, seq_len, vocab_size]
```

2. **Shift操作** (因果语言模型):
```python
# 预测的是下一个token
shift_logits = logits[..., :-1, :]  # [batch, seq_len-1, vocab_size]
shift_labels = input_ids[..., 1:]   # [batch, seq_len-1]
```

3. **提取目标部分**:
```python
# 只计算response部分的对数概率
response_logits = shift_logits[..., prompt_len-1:prompt_len+response_len-1, :]
response_labels = shift_labels[..., prompt_len-1:prompt_len+response_len-1]
```

4. **Log Softmax + Gather**:
```python
# 计算log概率分布
response_log_probs = torch.log_softmax(response_logits.float(), dim=-1)

# 提取实际token的log概率
response_logprobs = torch.gather(
    response_log_probs,      # [batch, seq_len, vocab_size]
    dim=-1,                  # 在vocab维度gather
    index=response_labels.unsqueeze(-1)  # [batch, seq_len, 1]
).squeeze(-1)                # [batch, seq_len]
```

**数值稳定性技巧**:
- 使用 `.float()` 确保计算精度
- Log Softmax 比 Log + Softmax 更稳定
- 及时释放不需要的张量: `del shift_logits`

### 4.4 分布式通信与容错

**挑战**: 在大规模分布式训练中，NCCL通信可能不稳定

**解决方案**: 带重试机制的gather操作

```python
def gather_with_retry(local_data):
    max_retries = 3
    initial_wait = 1
    backoff_factor = 2
    jitter_range = 0.5
    
    world_size = dist.get_world_size()
    gathered_data = [None] * world_size
    attempt = 0
    success = False
    
    while attempt < max_retries and not success:
        try:
            dist.barrier()  # 同步所有进程
            dist.gather_object(
                local_data,
                gathered_data if dist.get_rank() == 0 else None,
                dst=0
            )
            success = True
        except RuntimeError as e:
            if "NCCL Error" not in str(e):
                raise  # 非NCCL错误直接抛出
            
            attempt += 1
            if attempt >= max_retries:
                raise RuntimeError(f"Failed after {max_retries} retries") from e
            
            # 指数退避 + 随机抖动
            wait_time = initial_wait * (backoff_factor ** (attempt - 1))
            jitter = wait_time * random.uniform(-jitter_range, jitter_range)
            actual_wait = max(0.1, wait_time + jitter)
            
            if dist.get_rank() == 0:
                print(f"⚠️ NCCL error (Attempt {attempt}/{max_retries}), "
                      f"waiting {actual_wait:.2f}s before retry")
            time.sleep(actual_wait)
    
    return gathered_data
```

**特点**:
1. **重试机制**: 最多重试3次
2. **指数退避**: 每次等待时间翻倍
3. **随机抖动**: 避免多个进程同时重试
4. **错误过滤**: 只处理NCCL错误

---

## 5. 数据流程详解

### 5.1 数据集格式

**Bespoke-Stratos-17k 原始格式**:
```json
{
  "question_content": "问题描述...",
  "think_content": "推理步骤...",
  "solution_content": "最终答案..."
}
```

**转换为训练格式**:
```json
{
  "prompt": "<|im_start|>system\\n...\\n<|im_start|>user\\n{question}\\n...",
  "response": "{think_content}<|end_of_thought|>\\n\\n<|begin_of_solution|>{solution}<|end_of_solution|>"
}
```

### 5.2 数据增强策略

**多样性来源**:
1. **采样多样性**: 使用8个不同种子采样
2. **温度控制**: temperature=0.7 平衡创造性和准确性
3. **长度控制**: max_tokens=32764 支持长推理
4. **选择机制**: 从多个候选中选择最优

**混合策略**:
```
最终数据 = 原始数据 + 变分生成数据
         = 16,710 + 16,710
         = 33,420 样本
```

比例: 50% 原始, 50% 生成

### 5.3 数据质量控制

**过滤条件**:
```python
if shared_think_len < 28000:  # 过滤过长响应
    # 过长的推理链可能质量较差
```

**格式验证**:
```python
think_index = posterior_response.find('<|end_of')
if think_index != -1:  # 正确格式
    correct_format_list.append(1)
else:  # 格式错误
    correct_format_list.append(0)
```

**特殊数据处理** (RUC数据集):
```python
if source.startswith('ruc') and len(candidate_dataset_indices) == 0:
    # RUC数据集较难，如果没有正确答案，使用对数概率选择
    score = initial_answer_logps.mean() + think_logp_diff.mean()
```

---

## 6. 模型评估

### 6.1 评估任务覆盖

**数学领域**:
- AIME (American Invitational Mathematics Examination)
- MATH500: 500个高难度数学问题
- GSM8K: 8000+小学数学应用题
- OlympiadBench: 奥林匹克数学竞赛
- MinervaMA: 高等数学
- AMC23: 美国数学竞赛2023

**科学领域**:
- GPQA-Diamond: 研究生级别物理问题
- MMLU: 多任务语言理解 (57个学科)
- MMLU Pro: MMLU的增强版
- ARC-Challenge: AI2推理挑战

**编程领域**:
- TACO: 编程算法竞赛
- APPS: 自动化编程评估
- LiveCodeBench: 实时编程基准

### 6.2 评估指标

**准确率 (Accuracy)**:
- 标准指标，适用于所有任务
- 计算方式: 正确答案数 / 总问题数

**Pass@k**:
- 针对代码生成任务
- 生成k个候选，至少一个通过测试

**数学答案匹配**:
- 使用符号化匹配 (SymPy)
- 容忍不同的数学表示形式

### 6.3 评估流程

**命令行接口**:
```bash
skythought evaluate \
  --model zhouxiangxin/Variational-Reasoning-4B-Acc \
  --task aime24 \
  --batch_size 16 \
  --num_samples 1
```

**批处理推理**:
```python
from skythought.evals.batch import Pipeline

pipeline = Pipeline(
    model_name=model_name,
    task=task_name,
    engine="vllm"
)
results = pipeline.run()
```

---

## 7. 实验结果分析

### 7.1 模型性能对比

**4B 模型**:
- Variational-Reasoning-4B-Acc
- Variational-Reasoning-4B-GML

**7B 模型** (多个变体):
- PA-7B (提示模板A) vs PB-7B (提示模板B)
- Acc vs GML 估计器

**规模效应**:
- 4B → 8B → 32B: 性能持续提升
- 但训练成本也显著增加

### 7.2 计算资源需求

**推荐配置** (2节点 × 8 H100):
- 初始模型训练: ~24小时
- 变分后验训练: ~72小时 (10 epochs)
- 最终模型训练: ~24小时
- **总计**: ~5天训练时间

**单节点配置调整**:
```yaml
# 2节点配置
per_device_train_batch_size: 1
gradient_accumulation_steps: 6
# 有效批量 = 2×8×1×6 = 96

# 1节点配置
per_device_train_batch_size: 1
gradient_accumulation_steps: 12
# 有效批量 = 1×8×1×12 = 96
```

### 7.3 Acc vs GML 对比

**GML (几何平均似然)**:
- 优点: 理论基础扎实，直接优化似然
- 缺点: 可能选择高似然但答案错误的样本

**Acc (准确率)**:
- 优点: 直接优化答案正确性
- 缺点: 需要额外验证步骤，计算成本更高

**实验观察**:
- Acc方法在部分任务上表现更好
- GML方法训练更快（无需验证步骤）
- 最终选择取决于任务特性和资源

---

## 8. 关键技术点

### 8.1 长序列处理

**挑战**: 数学推理需要超长context (>8K tokens)

**解决方案**:
1. **Cutoff length**: 16384 tokens
2. **RoPE scaling**: 支持更长序列
3. **FlashAttention-2**: 高效注意力计算
4. **梯度检查点**: 减少显存占用

### 8.2 数值稳定性

**问题**: 对数概率计算可能溢出

**技巧**:
1. 使用 `log_softmax` 而非 `log(softmax)`
2. 计算时转换为 float32: `logits.float()`
3. 及时释放中间张量
4. 使用bfloat16训练

### 8.3 训练效率优化

**DeepSpeed Zero**:
- Zero-2: 优化器状态分片
- Zero-3: 参数分片 + CPU offload
- 显存节省: 4-8倍

**梯度累积**:
```python
# 模拟大批量训练
effective_batch_size = (
    per_device_batch_size × 
    num_gpus × 
    num_nodes × 
    gradient_accumulation_steps
)
```

**混合精度训练**:
```yaml
bf16: true  # 使用bfloat16
# 优于fp16，无需loss scaling
```

### 8.4 提示工程

**系统提示设计原则**:
1. **明确任务**: 清楚说明要生成推理过程
2. **结构化输出**: 使用特殊标记分隔
3. **引导思考**: 列举推理应包含的元素
4. **示例格式**: 展示期望的输出格式

**提示模板变体**:
- PA (Prompt A): 简洁版本
- PB (Prompt B): 详细版本
- 实验表明: PB略优于PA

---

## 9. 代码质量与工程实践

### 9.1 代码组织

**优点**:
1. **模块化**: 清晰的功能分离
2. **可复用**: 提示模板等可复用组件
3. **配置驱动**: YAML配置文件管理超参数

**改进空间**:
1. 缺少单元测试
2. 文档字符串不完整
3. 错误处理可以更健壮

### 9.2 可复现性

**良好实践**:
1. **固定种子**: 每次采样使用固定种子
2. **版本控制**: 明确依赖版本
3. **配置记录**: 所有超参数记录在YAML
4. **数据版本**: 使用HuggingFace Hub管理数据版本

### 9.3 工程技巧

**HuggingFace Hub集成**:
```python
# 自动上传数据集
datadict.push_to_hub(repo_name, private=True)

# 自动下载数据集
dataset = datasets.load_dataset(repo_name)
```

**进度条和日志**:
```python
from tqdm.auto import tqdm

for item in tqdm(dataset, desc='Processing'):
    # 友好的进度显示
```

**容错机制**:
- 重试机制 (gather_with_retry)
- 数据去重检查
- 长度验证

---

## 10. 使用指南

### 10.1 环境搭建

**创建训练环境**:
```bash
conda create -n llama_factory python=3.10 -y
conda activate llama_factory
cd LLaMA-Factory
pip install -e ".[torch,metrics,deepspeed,vllm,wandb]" --no-build-isolation
```

**创建评估环境**:
```bash
conda create -n skythought python=3.10 -y
conda activate skythought
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
cd SkyThought
pip install -e .
cd ..
pip install timeout-decorator==0.5.0
```

### 10.2 完整训练流程

**步骤 1: 训练初始推理模型**
```bash
cd LLaMA-Factory
# 使用2节点，每节点8 GPU
bash variational_reasoning/train/train_initial_reasoning_model/train.sh
```

**步骤 2: 训练变分后验**
```bash
bash variational_reasoning/train/train_variational_posterior/train.sh
```

**步骤 3: 采样 (重复8次)**
```bash
for seed in {0..7}; do
  python variational_reasoning/sample_from_variational_posterior.py \
    --prompt_template B \
    --model_name "zhouxiangxin/Variational-Posterior-PB-4B" \
    --seed $seed
done
```

**步骤 4-5: 估计对数概率 (重复8次)**
```bash
for split_idx in {0..7}; do
  # 估计初始模型对数概率
  deepspeed --num_gpus 8 \
    variational_reasoning/estimate_logp_initial_reasoning_model.py \
    --posterior_name "zhouxiangxin/Variational-Posterior-PB-4B" \
    --initial_reasoning_model "zhouxiangxin/Initial-Reasoning-4B" \
    --split_idx $split_idx
  
  # 估计变分后验对数概率
  deepspeed --num_gpus 8 \
    variational_reasoning/estimate_logp_variational_posterior.py \
    --posterior_name "zhouxiangxin/Variational-Posterior-PB-4B" \
    --split_idx $split_idx
done
```

**步骤 6-7: 采样和验证 (Acc方法，可选)**
```bash
for split_idx in {0..7}; do
  python variational_reasoning/sample_from_initial_reasoning_model.py \
    --posterior_name "zhouxiangxin/Variational-Posterior-PB-4B" \
    --initial_reasoning_model "zhouxiangxin/Initial-Reasoning-4B" \
    --split_idx $split_idx
done

# 验证
for dataset_idx in {0..7}; do
  python -m variational_reasoning.verify.verify_parallel \
    --dataset_idx $dataset_idx
done
```

**步骤 8: 构建最终数据集**
```bash
# 选择一种方法
python variational_reasoning/build_data_GML.py  # GML方法
# 或
python variational_reasoning/build_data_Acc.py  # Acc方法
```

**步骤 9: 训练最终推理模型**
```bash
# 首先计算normalizer
python -m variational_reasoning.data_process.compute_normalizer \
  --dataset_name "zhouxiangxin/Variational-Posterior-4B-Acc-mix" \
  --base_model_name "Qwen/Qwen3-4B-Base"

# 然后训练
bash variational_reasoning/train/train_final_reasoning_model/train.sh
```

### 10.3 评估模型

```bash
conda activate skythought
cd SkyThought

# 评估单个任务
skythought evaluate \
  --model zhouxiangxin/Variational-Reasoning-4B-Acc \
  --task aime24

# 评估多个任务
bash variational_reasoning/eval/eval.sh
```

### 10.4 常见问题

**Q: vLLM版本冲突**
```
原始SkyThought要求: vllm==0.7.0
Qwen3模型要求: vllm==0.8.4

解决: 升级vllm到0.8.4
```

**Q: OOM (Out of Memory)**
```
解决方案:
1. 减小batch size
2. 增加gradient accumulation steps
3. 启用DeepSpeed Zero-3
4. 减小cutoff_len
5. 使用梯度检查点
```

**Q: NCCL通信错误**
```
已内置重试机制
如果仍然失败:
1. 检查网络配置
2. 减少num_workers
3. 增加ddp_timeout
```

---

## 11. 总结与展望

### 11.1 项目亮点

1. **理论创新**:
   - 将推理链生成建模为变分推理问题
   - 提供两种互补的估计器 (GML vs Acc)
   - 有效平衡探索与利用

2. **工程实现**:
   - 完整的端到端流程
   - 高效的分布式训练
   - 健壮的容错机制

3. **开源贡献**:
   - 完整代码和数据
   - 详细的训练配方
   - 多个规模的预训练模型

### 11.2 局限性

1. **计算成本**:
   - 需要多节点GPU集群
   - 训练周期长 (约5天)
   - 中间数据存储开销大

2. **任务特定性**:
   - 主要针对数学推理
   - 其他领域泛化性未知

3. **采样效率**:
   - 需要8次重复采样
   - 可能存在冗余

### 11.3 未来方向

1. **算法改进**:
   - 自适应采样策略
   - 在线学习和更新
   - 多模态推理

2. **效率优化**:
   - 减少采样次数
   - 知识蒸馏
   - 量化和剪枝

3. **应用拓展**:
   - 其他推理任务
   - 多语言支持
   - 人机协作推理

### 11.4 对社区的贡献

1. **方法论**:
   - 提供了新的推理增强范式
   - 启发更多变分推理研究

2. **工程实践**:
   - 可复用的训练流程
   - 高质量的代码实现

3. **资源共享**:
   - 公开数据集和模型
   - 降低研究门槛

---

## 附录

### A. 完整依赖列表

**LLaMA-Factory环境**:
```
python>=3.10
torch>=2.0.0
transformers>=4.45.0
datasets>=2.16.0
accelerate>=0.34.0
peft>=0.14.0
trl>=0.8.6
deepspeed>=0.10.0
vllm>=0.4.3
wandb
```

**SkyThought环境**:
```
python>=3.10
torch==2.5.1
skythought
timeout-decorator==0.5.0
```

### B. 超参数速查表

| 参数 | 初始模型 | 变分后验 | 最终模型 |
|------|---------|---------|---------|
| learning_rate | 1e-5 | 1e-5 | 1e-5 |
| num_epochs | 3.0 | 10.0 | 3.0 |
| weight_decay | 0 | 1e-4 | 0 |
| warmup_ratio | 0.1 | 0.05 | 0.1 |
| gradient_accumulation | 6 | 1 | 12 |
| max_grad_norm | None | 1.0 | None |
| cutoff_len | 16384 | 16384 | 16384 |

### C. 数据集规模

| 阶段 | 数据集名称 | 样本数 | 存储大小 (估算) |
|------|-----------|--------|----------------|
| 原始 | Bespoke-Stratos-17k | 16,710 | ~500MB |
| 采样 | {name}-{0..7} | 16,710×8 | ~4GB |
| Logp | {name}-{0..7}-*_logps | 16,710×8 | ~8GB |
| 验证 | {name}-{0..7}-verified | 133,680 | ~20GB |
| 最终 | {name}-Acc/GML-mix | 33,420 | ~1GB |

### D. 训练时间估算

**假设**: 2节点 × 8 H100 GPUs

| 阶段 | 时间 | 备注 |
|------|------|------|
| 阶段1: 初始模型 | ~24h | 3 epochs |
| 阶段2: 变分后验 | ~72h | 10 epochs |
| 阶段3: 采样 | ~4h | 8次采样 |
| 阶段4-5: 估计 | ~16h | 8次×2 |
| 阶段6-7: 验证 | ~6h | 可选 |
| 阶段8: 构建 | ~2h | 数据处理 |
| 阶段9: 最终模型 | ~24h | 3 epochs |
| **总计** | ~148h (~6天) | |

---

## 12. 基于框架的实验研究指南

本章节为研究人员提供详细的实验方向指导，说明如何基于这套变分推理框架开展创新性研究。

### 12.1 算法层面的实验

#### 12.1.1 改进估计器设计

**实验1: 混合估计器**
- **动机**: GML和Acc各有优劣，能否结合两者优点？
- **实现方法**:
  ```python
  # 在 build_data_Mixed.py 中
  for dataset_idx in range(8):
      gml_score = initial_answer_logps.mean() + think_logp_diff.mean()
      acc_score = accuracy * exp(think_logp_diff.mean())
      
      # 混合得分
      mixed_score = alpha * gml_score + (1-alpha) * acc_score
      # 或加权几何平均
      mixed_score = gml_score^alpha * acc_score^(1-alpha)
  ```
- **超参数**: 调整混合系数 `alpha` ∈ [0,1]
- **预期效果**: 平衡似然和准确性

**实验2: 自适应权重估计器**
- **动机**: 不同难度的问题可能需要不同的估计策略
- **实现方法**:
  ```python
  # 根据问题特征动态调整权重
  if question_difficulty == "easy":
      weight_gml = 0.3
      weight_acc = 0.7
  elif question_difficulty == "hard":
      weight_gml = 0.7
      weight_acc = 0.3
  ```
- **评估指标**: 各难度级别的准确率

**实验3: 多样性感知估计器**
- **动机**: 鼓励生成多样化的推理路径
- **实现方法**:
  ```python
  # 添加多样性奖励
  diversity_score = calculate_diversity(all_samples[prompt_idx])
  final_score = quality_score + beta * diversity_score
  ```
- **超参数**: 多样性权重 `beta`

#### 12.1.2 优化KL约束

**实验4: 动态KL约束**
- **动机**: 训练早期允许更多探索，后期收紧约束
- **实现方法**:
  ```python
  # 在变分后验训练中
  kl_weight = min(1.0, epoch / max_epochs)
  loss = -log_likelihood + kl_weight * kl_divergence
  ```
- **配置文件修改**:
  ```yaml
  # variational_posterior.yaml
  kl_schedule: "linear"  # 或 "cosine", "exponential"
  initial_kl_weight: 0.1
  final_kl_weight: 1.0
  ```

**实验5: 分层KL约束**
- **动机**: 对不同类型的token应用不同约束
- **实现方法**:
  ```python
  # 对数学符号、推理步骤、答案分别约束
  kl_math = kl_divergence(q_phi[math_tokens], pi_0[math_tokens])
  kl_reasoning = kl_divergence(q_phi[reasoning_tokens], pi_0[reasoning_tokens])
  kl_answer = kl_divergence(q_phi[answer_tokens], pi_0[answer_tokens])
  
  total_kl = w1*kl_math + w2*kl_reasoning + w3*kl_answer
  ```

#### 12.1.3 改进采样策略

**实验6: 温度调度**
- **动机**: 探索采样温度对生成质量的影响
- **实现方法**:
  ```python
  # 在 sample_from_variational_posterior.py 中
  temperatures = [0.5, 0.6, 0.7, 0.8, 0.9]
  for temp in temperatures:
      sampling_params = vllm.SamplingParams(temperature=temp, ...)
  ```
- **分析维度**: 准确率、多样性、推理长度

**实验7: 束搜索 + 采样混合**
- **动机**: 结合确定性和随机性
- **实现方法**:
  ```python
  # 前半部分使用束搜索
  beam_search_params = vllm.SamplingParams(
      use_beam_search=True,
      best_of=5,
      max_tokens=1000
  )
  
  # 后半部分使用采样
  sampling_params = vllm.SamplingParams(
      temperature=0.7,
      max_tokens=31764
  )
  ```

**实验8: 迭代精炼采样**
- **动机**: 多轮生成和自我修正
- **实现流程**:
  ```
  1. 生成初始推理链 z₁
  2. 让模型评价 z₁ 的质量
  3. 基于评价生成改进的 z₂
  4. 重复直到收敛或达到最大轮数
  ```

### 12.2 数据层面的实验

#### 12.2.1 数据增强

**实验9: 问题改写**
- **动机**: 增加训练数据多样性
- **实现方法**:
  ```python
  # 使用LLM改写问题，保持语义不变
  paraphrased_questions = paraphrase_with_llm(
      original_questions,
      num_variations=3
  )
  ```
- **数据规模**: 16,710 → 50,130 (3x)

**实验10: 难度分层训练**
- **动机**: 课程学习，从易到难
- **实现方法**:
  ```python
  # 根据问题难度排序
  easy_data = filter_by_difficulty(dataset, "easy")
  medium_data = filter_by_difficulty(dataset, "medium")
  hard_data = filter_by_difficulty(dataset, "hard")
  
  # 分阶段训练
  train_on(easy_data, epochs=2)
  train_on(medium_data, epochs=3)
  train_on(hard_data, epochs=5)
  ```

**实验11: 跨领域数据混合**
- **动机**: 提升泛化能力
- **数据来源**:
  - 数学: Bespoke-Stratos-17k
  - 物理: GPQA问题
  - 编程: LeetCode问题
  - 逻辑推理: LogicBench
- **混合比例**: 调整不同领域的数据比例

#### 12.2.2 数据过滤策略

**实验12: 质量阈值实验**
- **动机**: 只保留高质量生成样本
- **实现方法**:
  ```python
  # 在 build_data_*.py 中
  quality_threshold = 0.8  # 可调整
  
  if best_score < quality_threshold:
      # 使用原始数据而非生成数据
      use_original_sample()
  ```
- **变量**: 阈值从0.5到0.95

**实验13: 长度过滤优化**
- **动机**: 当前固定阈值28000可能不是最优
- **实现方法**:
  ```python
  # 动态阈值
  length_threshold = compute_percentile(all_lengths, percentile=95)
  
  # 或自适应阈值
  if question_difficulty == "hard":
      max_len = 40000
  else:
      max_len = 20000
  ```

#### 12.2.3 数据选择策略

**实验14: Top-K选择**
- **当前**: 只选择最优样本
- **改进**: 选择Top-K个样本
- **实现方法**:
  ```python
  # 选择前3个最佳样本
  candidates.sort(reverse=True)
  top_k_indices = [idx for score, idx in candidates[:3]]
  
  # 添加所有Top-K样本到数据集
  for idx in top_k_indices:
      add_sample_to_dataset(idx)
  ```
- **数据规模**: 16,710 → 50,130 (如果K=3)

**实验15: 集成学习选择**
- **动机**: 使用多个模型的共识
- **实现方法**:
  ```python
  # 使用多个初始模型评估
  scores = []
  for initial_model in [model_1, model_2, model_3]:
      score = evaluate_with_model(sample, initial_model)
      scores.append(score)
  
  # 使用平均或投票
  final_score = np.mean(scores)
  ```

### 12.3 模型架构实验

#### 12.3.1 多阶段变分后验

**实验16: 层次化变分后验**
- **动机**: 分别建模不同抽象层次的推理
- **架构设计**:
  ```
  q_φ_high: 生成高层推理结构
  q_φ_mid: 生成中层推理步骤
  q_φ_low: 生成具体计算细节
  ```
- **训练策略**: 先训练高层，再训练中层和低层

**实验17: 多模态变分后验**
- **动机**: 同时考虑文本和结构化推理
- **输入**: 问题文本 + 推理图结构
- **输出**: 文本推理链 + 结构化步骤

#### 12.3.2 不同规模实验

**实验18: 规模效应研究**
- **目标**: 系统研究模型规模的影响
- **实验设置**:
  ```
  - 1.5B 参数
  - 4B 参数 (已有)
  - 8B 参数 (已有)
  - 14B 参数
  - 32B 参数 (已有)
  - 70B 参数
  ```
- **分析维度**: 准确率、训练时间、推理效率

**实验19: LoRA vs 全参数微调**
- **动机**: 降低训练成本
- **实现方法**:
  ```yaml
  # 在配置文件中
  finetuning_type: lora  # 替代 full
  lora_rank: 64
  lora_alpha: 128
  lora_target: all  # 或指定层
  ```
- **对比指标**: 性能、训练时间、显存占用

#### 12.3.3 知识增强

**实验20: 检索增强变分推理**
- **动机**: 结合外部知识库
- **流程**:
  ```
  1. 问题 x → 检索相关知识 K
  2. q_φ(z|x, K) → 生成推理链
  3. π_θ(Y|x, z, K) → 生成答案
  ```
- **知识库**: 数学定理、公式、示例

**实验21: 工具增强推理**
- **动机**: 调用外部工具辅助推理
- **可用工具**:
  - 计算器
  - 符号数学系统 (SymPy)
  - 代码解释器
  - 搜索引擎
- **实现**: 在推理链中插入工具调用

### 12.4 训练策略实验

#### 12.4.1 优化器实验

**实验22: 不同优化器对比**
- **候选优化器**:
  ```yaml
  - AdamW (当前使用)
  - Lion
  - Sophia
  - Adafactor
  - APOLLO (LLaMA-Factory支持)
  - BAdam (LLaMA-Factory支持)
  ```
- **配置示例**:
  ```yaml
  optim: apollo
  apollo_beta1: 0.9
  apollo_beta2: 0.99
  ```

**实验23: 学习率调度**
- **当前**: 余弦退火
- **其他选项**:
  ```yaml
  lr_scheduler_type: linear
  lr_scheduler_type: polynomial
  lr_scheduler_type: constant_with_warmup
  ```
- **实验**: 对比不同调度策略的收敛性和最终性能

#### 12.4.2 正则化实验

**实验24: Dropout变体**
- **动机**: 提升泛化能力
- **实现方法**:
  ```yaml
  # 在训练配置中
  dropout: 0.1
  attention_dropout: 0.1
  hidden_dropout: 0.1
  ```
- **变量**: Dropout率从0到0.3

**实验25: 早停与检查点选择**
- **策略**:
  ```python
  # 不使用最后的checkpoint，而是验证集最优
  best_checkpoint = select_best_by_validation(
      all_checkpoints,
      validation_metric="accuracy"
  )
  ```

#### 12.4.3 渐进式训练

**实验26: 序列长度渐进**
- **动机**: 先学短序列，再学长序列
- **实现方法**:
  ```yaml
  # 第1-2 epochs
  cutoff_len: 4096
  
  # 第3-4 epochs
  cutoff_len: 8192
  
  # 第5+ epochs
  cutoff_len: 16384
  ```

**实验27: 蒸馏训练**
- **流程**:
  ```
  1. 训练大模型 (32B)
  2. 使用大模型生成高质量数据
  3. 训练小模型 (4B) 模仿大模型
  ```
- **损失函数**:
  ```python
  loss = cross_entropy + alpha * KL(student || teacher)
  ```

### 12.5 评估与分析实验

#### 12.5.1 细粒度评估

**实验28: 推理步骤质量分析**
- **目标**: 评估推理链的每个步骤
- **指标**:
  - 逻辑连贯性
  - 数学正确性
  - 必要性 (是否冗余)
  - 完整性 (是否缺失关键步骤)

**实验29: 错误类型分析**
- **分类错误类型**:
  - 计算错误
  - 概念理解错误
  - 逻辑推理错误
  - 格式错误
- **统计各类型占比**

**实验30: 推理长度与准确率关系**
- **研究问题**:
  - 更长的推理是否总是更好？
  - 最优推理长度是多少？
- **可视化**: 推理长度 vs 准确率散点图

#### 12.5.2 对比实验

**实验31: 与基线方法对比**
- **基线方法**:
  - 标准监督微调 (无变分推理)
  - Few-shot prompting
  - Chain-of-Thought prompting
  - Self-consistency
  - Tree-of-Thoughts
- **对比维度**: 准确率、效率、可解释性

**实验32: 消融实验**
- **移除组件**:
  - 不使用变分后验 (直接从初始模型采样)
  - 不使用KL约束
  - 不混合原始数据
  - 只使用GML或只使用Acc
- **观察性能下降**

### 12.6 应用扩展实验

#### 12.6.1 新任务适配

**实验33: 代码推理**
- **数据集**: LeetCode, CodeForces
- **修改**: 调整提示模板支持代码生成
- **评估**: 通过率、代码质量

**实验34: 科学推理**
- **数据集**: 
  - 物理: GPQA
  - 化学: ChemBench
  - 生物: BioBench
- **挑战**: 领域知识注入

**实验35: 多语言推理**
- **语言**: 中文、英文、多语言混合
- **数据**: 翻译现有数据集
- **评估**: 各语言的性能

#### 12.6.2 交互式推理

**实验36: 人机协作推理**
- **场景**: 人类提供中间反馈
- **实现**:
  ```
  1. 模型生成初始推理
  2. 人类标注错误步骤
  3. 模型修正推理
  4. 迭代直到正确
  ```

**实验37: 对话式推理**
- **场景**: 通过多轮对话完成推理
- **实现**: 修改数据格式支持多轮交互

### 12.7 效率优化实验

#### 12.7.1 推理加速

**实验38: 早停推理**
- **动机**: 简单问题不需要长推理
- **实现**:
  ```python
  # 设置信心阈值
  if confidence > 0.95:
      stop_generation()
  ```

**实验39: 剪枝与量化**
- **方法**:
  - INT8量化
  - INT4量化 (GPTQ, AWQ)
  - 结构化剪枝
- **评估**: 性能损失 vs 速度提升

#### 12.7.2 训练加速

**实验40: 减少采样次数**
- **当前**: 8次采样
- **实验**: 3次、5次采样效果
- **权衡**: 性能 vs 计算成本

**实验41: 并行化优化**
- **流水线并行**: 训练不同模型组件
- **数据并行**: 增加节点数
- **混合并行**: 结合多种策略

### 12.8 可解释性实验

**实验42: 推理路径可视化**
- **方法**:
  - 生成推理图
  - 高亮关键步骤
  - 标注置信度
- **工具**: Graphviz, D3.js

**实验43: 注意力分析**
- **研究**: 模型关注哪些部分
- **可视化**: 注意力热力图
- **发现**: 关键推理模式

**实验44: 对比学习可视化**
- **目标**: 理解变分后验学到了什么
- **方法**: 
  - t-SNE可视化推理链嵌入
  - 对比成功和失败的推理链

### 12.9 实验管理建议

#### 12.9.1 实验追踪

**使用W&B进行实验管理**:
```python
import wandb

wandb.init(
    project="variational-reasoning",
    name=f"exp-{experiment_id}",
    config={
        "estimator": "mixed",
        "alpha": 0.5,
        "temperature": 0.7,
        # ... 所有超参数
    }
)

# 记录训练指标
wandb.log({"loss": loss, "accuracy": acc})

# 保存模型
wandb.save("model.pth")
```

#### 12.9.2 可复现性清单

每个实验应记录：
- [ ] 随机种子
- [ ] 完整配置文件
- [ ] 代码版本 (git commit hash)
- [ ] 数据集版本
- [ ] 硬件配置
- [ ] 依赖版本 (requirements.txt)
- [ ] 训练日志
- [ ] 评估结果

#### 12.9.3 实验优先级建议

**高优先级** (影响大，成本低):
1. 实验6: 温度调度
2. 实验12: 质量阈值
3. 实验19: LoRA微调
4. 实验31: 基线对比
5. 实验32: 消融实验

**中优先级** (创新性强):
1. 实验1: 混合估计器
2. 实验11: 跨领域混合
3. 实验20: 检索增强
4. 实验26: 渐进训练
5. 实验28: 细粒度评估

**低优先级** (探索性，成本高):
1. 实验16: 层次化变分后验
2. 实验18: 规模效应研究
3. 实验36: 人机协作
4. 实验41: 并行化优化

### 12.10 实验模板

以下是一个完整的实验流程模板：

```bash
#!/bin/bash
# 实验名称: mixed_estimator_alpha_sweep
# 实验目标: 找到最优的GML-Acc混合系数

EXPERIMENT_NAME="mixed_estimator_alpha"
BASE_MODEL="Qwen/Qwen3-4B-Base"

# 创建实验目录
mkdir -p experiments/${EXPERIMENT_NAME}

# Alpha扫描
for alpha in 0.0 0.2 0.4 0.5 0.6 0.8 1.0; do
    echo "Running experiment with alpha=${alpha}"
    
    # 1. 构建混合数据集
    python variational_reasoning/build_data_Mixed.py \
        --posterior_name "zhouxiangxin/Variational-Posterior-PB-4B" \
        --alpha ${alpha} \
        --output_name "Variational-Posterior-4B-Mixed-${alpha}"
    
    # 2. 计算normalizer
    python -m variational_reasoning.data_process.compute_normalizer \
        --dataset_name "zhouxiangxin/Variational-Posterior-4B-Mixed-${alpha}" \
        --base_model_name ${BASE_MODEL}
    
    # 3. 训练最终模型
    llamafactory-cli train \
        experiments/${EXPERIMENT_NAME}/config_alpha_${alpha}.yaml \
        --output_dir experiments/${EXPERIMENT_NAME}/output_alpha_${alpha}
    
    # 4. 评估
    skythought evaluate \
        --model experiments/${EXPERIMENT_NAME}/output_alpha_${alpha} \
        --task aime24 \
        --output experiments/${EXPERIMENT_NAME}/results_alpha_${alpha}.json
done

# 5. 汇总结果
python scripts/summarize_experiment.py \
    --experiment_dir experiments/${EXPERIMENT_NAME} \
    --output experiments/${EXPERIMENT_NAME}/summary.csv
```

### 12.11 实验结果分析框架

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 加载实验结果
results = pd.read_csv("experiments/summary.csv")

# 1. 主效应分析
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 准确率对比
sns.barplot(data=results, x="alpha", y="accuracy", ax=axes[0,0])
axes[0,0].set_title("Accuracy vs Alpha")

# 推理长度对比
sns.barplot(data=results, x="alpha", y="avg_reasoning_length", ax=axes[0,1])
axes[0,1].set_title("Reasoning Length vs Alpha")

# 训练时间
sns.barplot(data=results, x="alpha", y="training_time", ax=axes[1,0])
axes[1,0].set_title("Training Time vs Alpha")

# 推理时间
sns.barplot(data=results, x="alpha", y="inference_time", ax=axes[1,1])
axes[1,1].set_title("Inference Time vs Alpha")

plt.tight_layout()
plt.savefig("experiments/analysis.png")

# 2. 统计显著性检验
from scipy.stats import ttest_ind

baseline_acc = results[results.alpha == 0.5]["accuracy"]
new_method_acc = results[results.alpha == 0.6]["accuracy"]

t_stat, p_value = ttest_ind(baseline_acc, new_method_acc)
print(f"T-statistic: {t_stat:.4f}, P-value: {p_value:.4f}")

# 3. 最优超参数
best_config = results.loc[results["accuracy"].idxmax()]
print("\nBest Configuration:")
print(best_config)
```

---

## 总结

基于这套变分推理框架，您可以：

1. **算法创新**: 设计新的估计器、采样策略、约束机制
2. **数据增强**: 探索数据质量、多样性、规模的影响
3. **架构优化**: 实验不同模型规模、训练方法、知识增强
4. **效率提升**: 研究加速、压缩、并行化技术
5. **应用扩展**: 适配新任务、新领域、新场景
6. **深入理解**: 通过消融、可视化、分析理解原理

**建议起点**:
- 🚀 快速验证: 从简单的超参数调优开始 (实验6, 12)
- 🔬 深入研究: 探索算法创新 (实验1, 4, 16)
- 🌍 应用导向: 扩展到新任务 (实验33-35)
- 📊 系统分析: 进行全面的消融和对比 (实验31-32)

每个实验都是一个潜在的研究方向，可以扩展为一篇论文！

---

**报告编写完成日期**: 2025-10-16  
**版本**: 1.1 (新增实验指南)  
**作者**: AI 代码分析助手

---

## 参考文献

1. Zhou et al. "Variational Reasoning for Language Models". arXiv:2509.22637, 2025.
2. LLaMA-Factory: https://github.com/hiyouga/LLaMA-Factory
3. SkyThought: https://github.com/NovaSky-AI/SkyThought
4. vLLM: https://github.com/vllm-project/vllm
5. DeepSpeed: https://github.com/microsoft/DeepSpeed

