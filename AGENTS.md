# Repository Guidelines

## Project Structure & Module Organization
Core Python scripts for sampling, likelihood estimation, and dataset curation live in `variational_reasoning/`. Training configs, launchers, and shared utilities are in `LLaMA-Factory/LLaMA-Factory/{src,examples/variational_reasoning}`; keep new configs alongside existing YAML templates. Evaluation flows, metrics, and CLI logic live in `SkyThought/SkyThought/{skythought,evaluation,tests}`; place custom evaluators under `skythought/eval` and register tasks through `recipes/`.

## Build, Test, and Development Commands
Set up the paired Conda environments before running scripts:
```bash
conda create -n llama_factory python=3.10 -y && conda activate llama_factory
cd LLaMA-Factory && pip install -e '.[torch,metrics,deepspeed,vllm,wandb]' --no-build-isolation
conda deactivate
conda create -n skythought python=3.10 -y && conda activate skythought
cd SkyThought && pip install -e . && pip install timeout-decorator==0.5.0
```
Run the canonical pipelines from the repo root:
- `python variational_reasoning/sample_from_variational_posterior.py --seed 0` builds posterior rollouts.
- `deepspeed --num_gpus 8 --master_port=$(bash get_free_port.sh) variational_reasoning/estimate_logp_initial_reasoning_model.py ...` computes log-likelihood slices.
- `bash SkyThought/variational_reasoning/eval/eval.sh` scores checkpoints; edit model and dataset paths before launching.

## Coding Style & Naming Conventions
Follow PEP 8 with four-space indentation and snake_case modules; mirror existing naming like `sample_from_*`. Add type hints on new public functions and keep module-level constants in `UPPER_CASE`. Format before committing: `black .` for layout, `ruff check --fix .` for linting, and `SkyThought/format.sh` for project-wide sanity. Keep long templates or prompts in dedicated helpers instead of embedding them inline.

## Testing Guidelines
SkyThought relies on `pytest`; target coverage for new evaluators, scorers, and CLI glue. Add focused tests under `SkyThought/SkyThought/tests/evals/{tasks,scoring}` using `test_<feature>.py`. Run `pytest SkyThought/SkyThought/tests -k <keyword>` locally; gate GPU-heavy smoke tests with custom markers so they can be skipped in CI. For deterministic samplers, introduce lightweight fixtures or mocked Hugging Face datasets to prevent external calls.

## Commit & Pull Request Guidelines
History favors concise, imperative subjects (e.g., `Add SkyThought as submodule`). Group related changes per commit, and include a short body when touching both training and evaluation stacks. PRs should summarize experiment intent, list runnable commands, and link any Hugging Face artifacts or dashboards. Attach logs, tables, or screenshots for major metric shifts, note dependency bumps, and highlight follow-up work that reviewers should track.
