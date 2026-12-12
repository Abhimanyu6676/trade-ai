# trade-ai Agent Instructions

Last reviewed: 2026-12-08.

## DO

### Before working

- Read this file first, then [context.md](context.md) for project flow and layer responsibilities. After that, inspect only source files relevant to the task.
- Use [readme.md](readme.md) for the user-facing summary, setup, startup, and top-level structure.
- Before refactoring training code, read [training.md](src/trade_ai/model/training/training.md) and the affected module's notes, such as [train_master](src/trade_ai/model/training/train_master/main.md), [LightGBM](src/trade_ai/model/training/train_lgb/main.md), [GRU](src/trade_ai/model/training/train_gru/main.md), or [PPO](src/trade_ai/model/training/train_rl/main.md).
- Before refactoring feature code, read [features.md](src/trade_ai/model/features.md) and any other relevant feature notes.
- Treat [features.md](src/trade_ai/model/features.md) as the source of truth for feature rules, scaling notes, per-model input counts, and complete feature lists.

### Code and refactoring

- Preserve user-written comments and logging when editing files. Do not remove,
  rewrite, or relocate them unless the user explicitly asks; keep changes
  limited to what is necessary for the requested fix.
- Apply SOLID principles and object-oriented programming concepts wherever they fit the task and codebase; use judgment and avoid forcing abstractions where a simpler design is clearer.
- Prefer object-oriented design where it fits the module, and follow Don't Repeat Yourself (DRY) principles by reusing shared logic instead of duplicating it.
- Do not create `__init__.py` files unless the user explicitly asks for them.
- When GRU and LightGBM stages or outputs have the same responsibility, use
  consistent names across both models; choose the shared name that best
  describes the meaning.
- Whenever adding or modifying code, and whenever providing code blocks in responses, include inline comments that explain the workflow, purpose of each meaningful block, and its role in the larger operation. Use comments to clarify intent rather than restate syntax.
- When creating or refactoring functions, add a brief docstring describing the function's purpose and detailed `#` comments explaining its workflow and the specific job of each meaningful code block.
- Keep types with the module they describe in that module's `*Types.py` file. Routes should import and reuse those types when defining request or response contracts; for example, OHLCV candle data and validation belong in [openalgoTypes.py](src/trade_ai/openalgo/openalgoTypes.py).
- When refactoring server/API code or changing anything that may affect frontend integration—including endpoint behavior, request parameters or body, or response values or shape—ask the user whether they want corresponding changes made in the sibling `trade-ai-chat` project. Wait for their answer before making those frontend changes.

### Code quality and refactoring rules

- Break large functions into small, clearly named functions with one
  responsibility. Use functional decomposition and extract-method refactoring
  to make each processing step independently understandable.
- Compose related helpers into a clear pipeline when one stage's output feeds
  the next. Use generators for large-data pipelines when streaming reduces
  memory use; avoid them when they add complexity without a practical benefit.
- Prefer flat guard clauses for invalid or early-exit states so business logic stays shallow and easy to follow.
- When moving a condition to the caller, remove the now-redundant boolean parameter from the helper instead of passing a hardcoded `True`.
- Avoid checking the same boolean condition in both branches of an `if`/`elif`; consolidate the control flow to express each state once.
- Preserve existing failure-isolation behavior unless the user asks to change it. Follow [training.md](src/trade_ai/model/training/training.md), including continuing training with available data after partial ticker-download failures while failing download-only commands when any ticker download fails.
- Do not let decorators or telemetry wrappers run for skipped or no-op stages. Guard the stage call at the call site instead.

### Combined code bundles

- When the user requests a combined code bundle, create or refresh `combined-code.md` in the repository root with only the files relevant to that task. Start with a brief directory tree of relative paths, then include every file in full under a `###` heading with its exact repository-relative path and a correctly tagged fenced code block. Do not truncate, summarize, or omit comments.
- Exclude generated files, caches, virtual environments, logs, and large data or model binaries, including `__pycache__`, `.venv`, `.git`, `*.pt`, `*.pkl`, and `*.csv`.
- Keep the bundle free of commentary between the directory tree and file blocks. When you change a file already included in `combined-code.md`, refresh the bundle to match the complete current file. If the user changes an included file and asks for an update, regenerate the bundle from the current repository contents.

### Documentation and maintenance

- Keep `context.md` at project level: the application flow, model-layer roles, and links to authoritative module notes. Put detailed behavior in the nearest module-specific Markdown file and keep parent notes brief and stable.
- Keep setup and startup instructions in `readme.md`; do not maintain a separate setup guide.
- Update [context.md](context.md) only when project-wide flow, layer responsibilities, or architecture changes. Feature count, names, timeframes, and scaling belong in [features.md](src/trade_ai/model/features.md).
- Whenever features or feature-building behavior change, update [features.md](src/trade_ai/model/features.md) in the same change with the total input count and full feature-name/style list for both models, even if only one model's schema changed.
- For every added feature, assess its normalization and whether it is relative/scale-independent. Tell the user about any feature that is unnormalized or non-relative, and distinguish bounded, binary, or one-hot features from raw scale-dependent values.
- When the user prompts `check/evaluate features`, perform and report a feature audit for every model. For each model, include the total number of actual model input features and list every input feature name with its style in brackets **before** the name (for example, `[relative] ROC_1m`, `[percentage %] Return_1m`, `[one-hot flag 0/1] Cap_Large`, or `[RSI 0-1] RSI_14_1m`). Base counts and lists on the model-specific input schemas; exclude raw OHLCV columns, timestamps, labels, and intermediate calculations. Explicitly flag any unnormalized or non-relative input, including bounded/binary inputs while noting their bounded or categorical nature.
- Update [readme.md](readme.md) when setup/startup instructions, the project summary, or top-level structure changes.
- When training logic or lifecycle steps change, update [training.md](src/trade_ai/model/training/training.md) and directly affected training-module notes. Do not copy training implementation details into [context.md](context.md) or [readme.md](readme.md).
- Treat [server.md](src/trade_ai/server/server.md) as the server module and API guide. Read it before changing server code or endpoints, and update it whenever endpoint or server behavior changes.

### Verification

- Before concluding any task, run `ruff check .`, `pyright` (or `mypy` if `pyright` is unavailable), and relevant `pytest` tests.
- If `compileall` is used for syntax verification, remove any `__pycache__` directories it generated after the check.
- Resolve lint warnings, type errors, and failing tests before concluding. If a required tool is unavailable or no relevant tests exist, state that clearly rather than claiming the check passed.

## DON'T

- Never include raw OHLCV values as model input features. Keep raw OHLCV in the source frame for calculations only.
- Never write credential values, tokens, or private environment values into tracked files or logs.
- Don't touch `codex-accounts.json`
