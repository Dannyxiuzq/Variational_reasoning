# Variational Reasoning Project Report

This report consolidates repository knowledge for the Variational Reasoning project, spanning sampling pipelines, training infrastructure, and evaluation utilities. It draws from in-repo documentation and code to provide an implementation-oriented reference for contributors.

## 1. Repository Layout

- `variational_reasoning/` – Sampling, likelihood estimation, and dataset curation scripts that drive posterior rollouts and dataset building.
- `LLaMA-Factory/LLaMA-Factory/` – Editable checkout of LLaMA-Factory with variational reasoning–specific configs, preprocessing utilities, and launch scripts.
- `SkyThought/SkyThought/` – Evaluation library, CLI, recipes, and tests inherited from SkyThought.
- `docs/` – Project documentation; this report lives at `docs/variational_reasoning_project_report.md`.

Supplemental guidelines are available in `AGENTS.md` and the root `README.md`.

## 2. Environment & Tooling

- Two Conda environments are required: `llama_factory` for training and `skythought` for evaluation, as outlined in `README.md` lines 24-40.
- Install LLaMA-Factory extras with `pip install -e '.[torch,metrics,deepspeed,vllm,wandb]' --no-build-isolation` inside `LLaMA-Factory` before deactivating the training environment.
- Install SkyThought in editable mode (`pip install -e .`) and add `timeout-decorator==0.5.0` in the evaluation environment.
- Formatting and linting workflow:
  - `black .` and `ruff check --fix .` for Python style (`AGENTS.md` lines 20-22).
  - `SkyThought/SkyThought/format.sh` installs `pre-commit` and runs the shared hooks (`SkyThought/SkyThought/format.sh` lines 4-11).
- Testing focuses on SkyThought; add pytest suites under `SkyThought/SkyThought/tests/evals/{tasks,scoring}` with selective keywords (`AGENTS.md` lines 23-25).

## 3. Models & Artifacts

`README.md` lines 9-20 enumerate the released model family:

- Initial reasoning models (`π_{θ0}`) across 4B/7B/8B/32B scales.
- Variational posteriors (`q_φ`) paired with prompt template variants (PA/PB).
- Final reasoning models (`π_θ`) fine-tuned on accuracy-based (Acc) or geometric mean likelihood (GML) datasets.
- Hugging Face datasets suffixes (`-Acc-mix`, `-GML-mix`) serve as training corpora for final SFT.

## 4. Posterior Sampling & Dataset Construction (`variational_reasoning/`)

### 4.1 Posterior Rollouts

- `sample_from_variational_posterior.py` loads PA/PB prompt-aligned datasets, spins up a vLLM engine, and generates responses with deterministic seed control (`variational_reasoning/sample_from_variational_posterior.py` lines 7-66).  
  - Outputs are appended as `variational_posterior_responses` with `prompt_idx` for downstream joins (`variational_reasoning/sample_from_variational_posterior.py` lines 66-68).
  - The script currently prints the target repository name and exits before pushing to the Hugging Face Hub (`variational_reasoning/sample_from_variational_posterior.py` lines 72-75); remove the `exit()` to restore upload behavior.

### 4.2 Likelihood Estimation

- `estimate_logp_variational_posterior.py` measures log-probabilities of posterior generations under the posterior model:
  - Uses DeepSpeed ZeRO-3 with per-GPU batch size 1 and bfloat16 weights (`variational_reasoning/estimate_logp_variational_posterior.py` lines 40-156).
  - Builds `response_logps` tensors per prompt and gathers them across ranks with retry-aware NCCL barriers (`variational_reasoning/estimate_logp_variational_posterior.py` lines 212-220 and 233-275).
  - Uploads split-specific datasets suffixed with `-posterior_logps` (`variational_reasoning/estimate_logp_variational_posterior.py` lines 300-307).

- `estimate_logp_initial_reasoning_model.py` mirrors the above but computes `think_logps` and `answer_logps` under the initial reasoning model:
  - Synthesizes prompts by combining question text, truncated posterior thoughts, and canonical solutions (`variational_reasoning/estimate_logp_initial_reasoning_model.py` lines 73-111).
  - Extracts logits for thought and answer spans via windowed slicing before log-softmax gather (`variational_reasoning/estimate_logp_initial_reasoning_model.py` lines 216-242).
  - Publishes `-initial_logps` datasets for each split (`variational_reasoning/estimate_logp_initial_reasoning_model.py` lines 335-342).

### 4.3 Initial Model Rollouts & Verification Inputs

- `sample_from_initial_reasoning_model.py` seeds vLLM with combined prompt+posterior-thought context to produce eight continuations per prompt (`variational_reasoning/sample_from_initial_reasoning_model.py` lines 52-104).  
  - Captures format correctness flags for downstream filtering (`variational_reasoning/sample_from_initial_reasoning_model.py` lines 60-68 & 96-100).

### 4.4 Dataset Builders

- `build_data_GML.py` assembles a GML-weighted mixture:
  - Loads posterior/initial log-prob datasets for all eight splits (`variational_reasoning/build_data_GML.py` lines 33-40).
  - Scores candidates via mean answer log-prob plus thought divergence penalty, prunes overly long responses, and produces hybrid answers with verified solutions (`variational_reasoning/build_data_GML.py` lines 49-88).
  - Merges curated responses with the original Bespoke Stratos dataset, tagging sources for traceability, then uploads a `-GML-mix` dataset (`variational_reasoning/build_data_GML.py` lines 104-130).

- `build_data_Acc.py` builds accuracy-weighted datasets:
  - Generates per-prompt accuracy tables from `-initial_response-verified` splits before weighting by estimated importance ratios (`variational_reasoning/build_data_Acc.py` lines 34-56 and 129-135).
  - Falls back to log-prob heuristics for `ruc`-sourced prompts without correct rollouts (`variational_reasoning/build_data_Acc.py` lines 136-177).
  - Produces a mixed dataset with average correctness annotations and source markers (`variational_reasoning/build_data_Acc.py` lines 216-244).

### 4.5 Pipeline Notes

- The nine-step workflow in `README.md` lines 72-149 outlines the full posterior-to-final SFT pipeline; steps 3–8 directly invoke the scripts above.
- Step 7 references `python -m variational_reasoning.verify.verify_parallel`, but the repository currently lacks a `variational_reasoning/verify` package—flagged as a gap for investigation.

## 5. Training Infrastructure (`LLaMA-Factory/LLaMA-Factory/`)

### 5.1 Constant Loss Normalizer Utility

- `variational_reasoning/data_process/compute_normalizer.py` tokenizes prompt/response pairs to estimate the average response length under a fixed cutoff (`LLaMA-Factory/LLaMA-Factory/variational_reasoning/data_process/compute_normalizer.py` lines 6-35).  
  - Use this utility to refresh the `constant_loss_normalizer` fields in YAML configs when swapping datasets or sequence lengths.

### 5.2 Fine-tuning Configurations

- `examples/variational_reasoning/initial_reasoning_model.yaml` controls the initial SFT stage on the Bespoke-Stratos reasoning dataset, using gradient accumulation of 6 and a 16k token cutoff (`LLaMA-Factory/LLaMA-Factory/examples/variational_reasoning/initial_reasoning_model.yaml` lines 11-38).
- `examples/variational_reasoning/variational_posterior.yaml` trains `q_φ` on posterior-specific traces with 10 epochs and weight decay for stability (`LLaMA-Factory/LLaMA-Factory/examples/variational_reasoning/variational_posterior.yaml` lines 11-38).
- `examples/variational_reasoning/final_reasoning_model.yaml` targets the final `π_θ` on `Variational-Posterior-4B-Acc-mix`, increasing gradient accumulation to 12 and adjusting the loss normalizer accordingly (`LLaMA-Factory/LLaMA-Factory/examples/variational_reasoning/final_reasoning_model.yaml` lines 11-38).

### 5.3 Launch Scripts

- Each training stage includes paired launchers for two-node torchrun deployments (e.g., `train_initial_reasoning_model/launch-master-0.sh` lines 1-12).  
  - Pass `MASTER_ADDR` and `MASTER_PORT` via CLI, set `NODE_RANK`, and invoke `llamafactory-cli train` with the desired YAML.  
  - Identical worker scripts exist for variational posterior and final reasoning model stages, differing only in the referenced config path.

## 6. Evaluation Stack (`SkyThought/SkyThought/`)

### 6.1 CLI Overview

- The Typer-based CLI (`skythought/evals/cli.py`) exposes `skythought evaluate` and related commands with baked-in defaults (`SkyThought/SkyThought/skythought/evals/cli.py` lines 34-198).
  - Default sampling parameters (`temperature=0`, `top_p=1`, `max_tokens=32768`) live in `SAMPLING_PARAMS_DEFAULT` (`SkyThought/SkyThought/skythought/evals/cli.py` line 36).
  - `parse_common_args` handles backend selection, sampling overrides, and ensures hf_transfer acceleration is enabled (`SkyThought/SkyThought/skythought/evals/cli.py` lines 68-161).
  - Run metadata is hashed to produce deterministic output directories via `get_output_dir` (`SkyThought/SkyThought/skythought/evals/cli.py` lines 164-175).

### 6.2 Task Registry

- Supported tasks and handler mappings are defined in `skythought/evals/tasks/__init__.py` (`SkyThought/SkyThought/skythought/evals/tasks/__init__.py` lines 21-38), covering AIME, MATH, GPQA, ARC, LiveCodeBench, and more.
- Tasks resolve to YAML recipes discovered via `get_tasks`, enabling extension through the `recipes/` directory.

### 6.3 Usage & Coverage

- The SkyThought README demonstrates typical evaluation commands and supported benchmarks (`SkyThought/SkyThought/README.md` lines 70-94).  
  - Example: `skythought evaluate --model <hf_id> --task aime24`.
  - Additional guidance appears in `examples/evaluate.ipynb` and task-specific markdown under `skythought/evals/`.
- Tests under `SkyThought/SkyThought/tests` target evaluation logic; add new suites alongside `evals/tasks` or `evals/scoring` to maintain coverage.

## 7. Quality & Process Guidelines

- Coding style expectations (PEP 8, snake_case modules, minimal inline prompts) are documented in `AGENTS.md` lines 20-22.
- Commit conventions favor concise, imperative subjects and aggregated related changes (`AGENTS.md` lines 26-27).  
  - Pull requests should describe experiment intent, runnable commands, artifacts, and follow-up items.
- For deterministic samplers, prefer mocked datasets to avoid uncached network calls in tests (`AGENTS.md` lines 23-25).

## 8. Known Gaps & Follow-ups

- The evaluation helper referenced as `SkyThought/variational_reasoning/eval/eval.sh` in `AGENTS.md` line 18 is absent; consider re-adding or updating documentation.
- README Step 7 references `variational_reasoning.verify.verify_parallel`, but no `verify` package is present; locate or re-implement verification utilities before running the accuracy-based estimator.
- `sample_from_variational_posterior.py` exits before pushing results to the Hub (`variational_reasoning/sample_from_variational_posterior.py` line 74); remove or guard the `exit()` to enable uploads.
- Several Hugging Face dataset identifiers (`zhouxiangxin/...`) are hardcoded; parameterize or externalize these for broader reuse.

## 9. Suggested Command Sequences

1. **Compute normalizers** – `python -m variational_reasoning.data_process.compute_normalizer --dataset_name <hf_dataset> --base_model_name <base_model>` (`README.md` lines 66-71).
2. **Train models** – Run the staged launch scripts for initial reasoning, posterior, and final reasoning models (`README.md` lines 78-149).
3. **Generate posterior samples** – `python variational_reasoning/sample_from_variational_posterior.py --seed <0-7>` (`README.md` lines 88-93).
4. **Estimate log-probabilities** – Execute both logp scripts across eight splits with DeepSpeed (`README.md` lines 100-117).
5. **Build fine-tuning datasets** – Choose between `build_data_GML.py` or `build_data_Acc.py` to produce `-mix` datasets (`README.md` lines 138-145).
6. **Evaluate checkpoints** – Invoke `skythought evaluate` with the desired task backend (`SkyThought/SkyThought/README.md` lines 70-94).

Maintaining this order ensures reproducibility of the posterior sampling, weighting, and fine-tuning pipeline described in the original README.

## 10. 可开展的实验方向

- **比较不同估计器的效果**：基于 `build_data_GML.py` 与 `build_data_Acc.py` 构建的混合数据集，分别训练最终模型（`examples/variational_reasoning/final_reasoning_model.yaml`）并对比在 SkyThought 任务上的表现，评估几何平均估计与准确率估计的优劣。
- **模型规模与模板消融**：更换 YAML 中的 `model_name_or_path`（例如 Qwen3-8B、Qwen2.5-32B）或切换 posterior prompt 模板（参数 `--prompt_template` 为 A/B），观察不同 Backbone 与提示模板对 rollouts 和最终性能的影响。
- **采样超参数探索**：在 `sample_from_variational_posterior.py`、`sample_from_initial_reasoning_model.py` 中调节 `temperature`、`top_p`、`max_tokens`，结合 log-prob 估计脚本分析采样随机度对后续数据筛选与模型训练的影响。
- **重要性权重策略扩展**：在 `build_data_Acc.py` 中试验替代的权重函数（例如加入长度惩罚、置信区间约束），并衡量对最终准确率与 reasoning 深度的影响。
- **验证流程补全与新指标**：补齐 `variational_reasoning.verify` 模块后，可接入额外的验证模型或基准，尝试准确率以外的自动评估信号（如路径一致性、覆盖度），并将结果写回 Hugging Face 数据集供后续分析。
- **评估基准扩展**：利用 SkyThought 的 `recipes/` 与 `skythought/evals/tasks` 添加新的任务 YAML（如 AIME25 新题或代码基准），检验 Variational Reasoning 模型在不同领域的泛化能力。
- **对比经典 SFT/偏置模型**：在相同训练与评估设置下，用常规 SFT 数据（如 Bespoke-Stratos-17k-Reasoning）或开源指令集替代 variational 数据，量化 Variational Reasoning 框架带来的收益。

这些实验可以帮助分析 variational pipeline 中各环节对模型推理质量的具体贡献，并为进一步优化提供方向。
