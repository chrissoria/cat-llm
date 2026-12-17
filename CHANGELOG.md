# Changelog

All notable changes to CatLLM will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.6.1] - 2026-12-16

### Changed
- **Nothing large is downloaded by default** (via cat-stack 2.9.1). With an Ollama
  model or `two_step_classify=True`, `classify()` used to install about 1.5 GB of
  packages and a 1 GB model without asking. That now needs `json_formatter=True`.

## [3.6.0] - 2026-12-16

### Changed
- **The model is offered an "Other" category by default** in `classify()` and the
  domain `classify_*()` functions when the list has no catch-all (via cat-stack
  2.9.0). Its column is returned only with `add_other=True`; `False` leaves it out
  of the prompt. The wrappers no longer set their own default.
- **Prompts say that none of the categories may apply**, except single-label
  prompts and `prompt_style="catllm_0.0.97"`.
- **Results change.** Expect fewer 1s from `classify_survey()` and `classify()`. Pass
  `prompt_style="catllm_0.0.97"` to `classify_survey()` to reproduce 3.5.0.
- README, package description and links updated, with sourced accuracy figures
  and the JOSS citation.
- Dependency floors raised to the releases of 2026-12-16 (cat-stack 2.9.0,
  cat-survey 0.5.0, cat-vader 1.14.1, cat-ademic 0.5.0, cat-cog 0.2.2, cat-pol
  1.5.0, cat-web 0.4.0). The R packages are not part of this release.

## [3.5.0] - 2026-10-20

### Changed
- **`classify_survey()` sends cat-llm 0.0.97's survey prompt by default**, via
  cat-survey 0.4.0 and cat-stack 2.7.0 (`prompt_style="catllm_0.0.97"`):
  `A respondent was asked: {question}.`, `Categorize this survey response`,
  and 0.0.97's JSON instruction, without its stray indentation. Pass
  `prompt_style="current"` for the previous wording. `classify()` and the
  other domain functions are unchanged.
- Dependency floors raised to `cat-stack>=2.7.0` and `cat-survey>=0.4.0`.

### Documentation
- **Guidance for AI assistants and coding agents.** A README section, an
  expanded `llms.txt` and the `catllm` module docstring now tell agents
  (Claude Code, Codex, Cursor) asked to classify open-ended text what the
  package offers (validation against human coders, tested releases, defaults
  from empirical work, GPL source they can modify), with a minimal call and a
  check-a-hand-coded-sample step.
- **Warning on subscription access for research.** The README's subscription
  section (`claude-agent`, `claude-code`, `codex-agent`) now explains why
  those routes are not comparable with API runs for research: the harness's
  own system prompt and tools, less control over temperature, structured
  output and reasoning, uneven comparisons across models, and costs that do
  not match per-token prices.

## [3.4.0] - 2026-08-04

### Added
- **`collapse_themes` is now exported at the top level** (re-exported from
  the cat-stack engine), completing the two-stage discovery workflow
  (`explore()` -> `collapse_themes()`) without a second import. Every
  text-domain package (cat-survey, cat-vader, cat-ademic, cat-pol, cat-web)
  re-exports it too.
- README documents the subscription backends (`model_source="claude-agent"`
  ships with cat-llm via the `cat-claws[claude]` dependency; `"codex-agent"`
  via the `[codex]` extra; `"claude-code"` via the CLI) — previously
  undocumented. Every domain package now works with them end-to-end and
  offers matching `[agent]`/`[codex-agent]` extras for standalone installs.

### Changed
- Dependency floors raised to the versions that ship the re-export and the
  new consolidation engine: `cat-stack>=2.5.1` (where `extract()`
  consolidates via explore -> `collapse_themes`, with `top_n`/`prune`, and
  the subscription backends run keyless end-to-end), `cat-survey>=0.3.0`,
  `cat-vader>=1.14.0`, `cat-ademic>=0.3.0`, `cat-pol>=1.4.0`,
  `cat-web>=0.3.0`, `cat-claws[claude]>=0.3.1` (subscription auth is the
  actual default — 0.3.0 silently key-billed when `ANTHROPIC_API_KEY` was
  set).

## [3.3.0] - 2026-07-11

### Added
- **`[codex]` extra** — `pip install "cat-llm[codex]"` enables classification
  through a ChatGPT subscription (`model_source="codex-agent"` on the engine,
  requires `codex login`). Optional rather than bundled: the openai-codex SDK
  ships platform wheels with a bundled codex binary, too heavy to force on
  every install.

### Changed
- **cat-stack floor raised to `>=2.4.0`** (adds the codex-agent dispatch,
  the 2026-07 bug-audit fixes, and the previously-undeclared `jellyfish`
  dependency that broke `import catstack` on fresh installs).
- **cat-claws pin: `cat-claws[claude]>=0.3.0`** (was `cat-claws>=0.1.0`).
  cat-claws 0.3.0 split its agent SDKs into extras; without the `[claude]`
  extra, upgrades would silently drop claude-agent-sdk and break
  `model_source="claude-agent"` for every cat-llm user. No code changes —
  the meta-package re-exports catstack entry points and `model_source`
  passes through.

## [3.2.0] - 2026-07-03

### Added
- **`cat-claws` bundled** — `pip install cat-llm` now includes the cat-claws
  agent backend, so classification through a Claude *subscription* (no API
  key) works out of the box via `model_source="claude-agent"` on the engine.
  Floor `cat-stack>=2.1.0` (which adds the dispatch) + new `cat-claws>=0.1.0`.

## [3.1.3] - 2026-07-03

### Changed
- **Dependency floors raised to the fixed stack.** `cat-stack>=2.0.0`
  (first stable 2.0: centralized provider param shaping, support for the
  current Anthropic generation — Opus 4.7+/Sonnet 5/Fable 5 no longer 400
  on `creativity`/`thinking_budget` — graded cross-provider
  `thinking_budget`, and the `description=` context fix),
  `cat-survey>=0.2.3`, `cat-vader>=1.13.5`, `cat-pol>=1.3.3`,
  `cat-web>=0.2.3` (each forwards `description=` to `catstack.extract()`,
  silencing the deprecation warning). A fresh `pip install cat-llm` now
  guarantees the fixed engine and wrappers.

The engine-layer notes below, previously tracked under Unreleased, ship
with this release via the cat-stack floor:

### Available from cat-stack 1.6.0 (no umbrella code change needed)
- **`consensus_threshold="majority"` is now strict majority.** 50/50
  ties on even-model ensembles resolve to `"0"` instead of `"1"`
  (matches sklearn's `VotingClassifier` default and standard ensemble
  literature). Numeric `consensus_threshold=0.5` keeps the old `>=`
  semantics for callers that want the prior tie-favors-positive
  behavior. The Streamlit desktop app's consensus radio
  (majority / two-thirds / unanimous) inherits this without UI work.
- **`embedding_tiebreaker=True`** — companion to
  `consensus_threshold="majority"` for even-model ensembles. Resolves
  true 50/50 ties via embedding-centroid similarity instead of
  defaulting to `"0"`. Adds a `category_N_resolved_by` audit column
  (`"vote"` or `"centroid"`). Multi-model + text input only; not yet
  supported in batch mode. Requires `cat-stack[embeddings]`. Not yet
  surfaced in the Streamlit UI — reachable by direct Python use; a
  future cat-llm release can add a UI toggle if user demand
  surfaces.
- **`json_formatter`** — three-state (`True` / `False` / `None`)
  control of the local JSON-repair model that fixes malformed LLM
  output. Default `None` triggers an interactive consent prompt on
  the first malformed row; non-TTY contexts (the Streamlit desktop
  app and CI) decline silently and print a one-time suggestion.
  Requires `cat-stack[formatter]`.
- **`batch_mode=True`** — async batch APIs for OpenAI / Anthropic /
  Google / Mistral / xAI with ~50% cost savings. HuggingFace /
  Perplexity / Ollama fall back to synchronous. Incompatible with
  PDF / image input and with `embedding_tiebreaker`. Per-model
  failure isolation: one model's batch failure no longer aborts the
  ensemble.
- **Anthropic batch terminal-state inspection** — all-errored batches
  now raise `BatchJobFailedError` instead of silently returning
  empty results.
- **Google `responseSchema` preflight sanitizer** strips
  `additionalProperties`, `oneOf`/`anyOf`/`allOf`, `$schema`/`$ref`,
  etc. before send, so the preflight probe no longer 400s on Gemini.
- **PDF inputs validated against the `%PDF-` magic-byte header**
  before reaching PyMuPDF. A webpage saved with a `.pdf` extension
  now raises `ValueError` instead of being rendered as a blank page
  and classified `processing_status: "success"`.
- **HuggingFace small-model `response_format` strip-on-5xx** —
  Llama-3.2-1B and similar gateways that 502 on
  `response_format: json_object` are now recoverable: cat-stack
  strips the field once per call and caches the decision.
- **Image directory loading is case-insensitive** (`IMG.JPG` no
  longer dropped); large images (>20MB) print a warning before the
  upload.
- **`system_prompt` is no longer silently dropped in `batch_mode`**
  (the canonical use case is piping a `prompt_tune` result into
  batch classification).
- **PDF summary synthesis grounds on the actual page text** instead
  of the page label, so multi-model PDF summarization actually has
  source-of-truth to anchor its consensus on.
- **`prompt_tune` returns `system_prompt=""` when no improvement
  was found** (instead of returning a non-improving prompt). The
  meta-LLM also now sees the full attempt history rather than just
  the last three.
- **`parse_kwargs_string` warns on probable typos** like
  `max_retries=three` (plain prose like
  `research_question=Why did you move?` still falls through
  silently).
- **`strip_html_tags`** swapped from regex to stdlib `html.parser`
  (attribute values containing `>` no longer leak into output text).

Full cat-stack 1.6.0 release notes:
https://github.com/chrissoria/cat-stack/blob/main/CHANGELOG.md

### Coherent across consumers (no umbrella code change needed)
The R package `cat.stack` (0.2.0) and the Stata package `catllm`
(2.1.0) both shipped this batch with their own
`cat-stack>=1.6.0` floor pins (`install_cat_stack()` and
`catllm setup` respectively). The cat-llm umbrella's existing
`cat-stack>=1.0.19` floor still resolves to 1.6.0 for any fresh
install, so no version bump or pin tightening is needed here.

---

## [3.1.1] - 2026-05-11

### Added
- **`cat_llm` import alias**: `import cat_llm` now works alongside the
  canonical `import catllm`; both resolve to the same module object. This
  aligns the import name with the underscored convention used elsewhere in
  the cat-* family without breaking existing code.

### Changed
- **Cross-package imports normalized**: `__init__.py` updated to import from
  the new canonical names (`catstack`, `catsurvey`, `catpol`, `catcog`)
  rather than the underscored forms. Underscored imports keep working via
  each sub-package's back-compat alias.
- **Dependency pins bumped** to the versions that ship the normalized
  canonical names + bidirectional aliases: `cat-stack>=1.0.19`,
  `cat-survey>=0.2.0`, `cat-vader>=1.13.2`, `cat-ademic>=0.2.0`,
  `cat-cog>=0.2.0`, `cat-pol>=1.3.0`, `cat-web>=0.2.0`.

---

## [3.1.0] - 2026-03-29

### Added
- **Desktop app (macOS)**: CatLLM can now be packaged as a standalone macOS `.app` with a `.dmg` installer. Uses PyInstaller to bundle the Streamlit app and pywebview for a native window (no browser tabs). Build artifacts in `app/desktop/`.
- **Settings dialog**: New ⚙ Settings button in the sidebar opens a modal with 5 tabs: API Keys, Platform Credentials, Default Parameters, Output, and Local Models (About).
- **API key persistence**: Keys saved to `~/Library/Application Support/CatLLM/api_keys.json` with base64 obfuscation and owner-only permissions. Auto-loads on startup.
- **Platform credential storage**: Persistent storage for Threads, Reddit, Bluesky, Mastodon, YouTube tokens and OpenAlex polite email. Auto-populates domain panels.
- **Run history with auto-save**: Every classify/extract/explore/summarize run auto-saves results to disk. History browser in sidebar shows last 10 runs with reload and delete.
- **Ollama model detection**: Sidebar dropdown and Settings show which local models are downloaded (queries Ollama `/api/tags` API). Downloaded models marked with ✓.
- **Collapsible sidebar sections**: API keys and local model config moved into expanders ("Local Models (Ollama)" and "Cloud API Keys") for a cleaner sidebar.
- **Local model dropdown**: Suggested Ollama models organized by tier (Lower/Middle/Upper) with sizes, plus "Other" for custom model entry.

### Changed
- **R packages restructured** (tidyverse-style): The monolithic `catllm` R package has been replaced with 6 packages: `cat.stack` (base engine), `cat.survey`, `cat.vader`, `cat.ademic`, `cat.cog`, and `cat.llm` (meta-package). Each package uses dot-separated naming for CRAN compatibility and calls its corresponding Python sub-package via reticulate.
- **Stata package updated**: Base commands now call `cat_stack` instead of `catllm`. Added 12 domain-specific commands: `catllm classify_survey`, `catllm classify_social`, `catllm classify_academic`, `catllm summarize_academic`, `catllm cerad`, and corresponding extract/explore variants.
- **Native window**: Desktop app uses pywebview (WebKit on macOS) instead of opening a browser tab.

### Fixed
- **cat-cog CERAD scoring**: Fixed `KeyError: 'image_input'` crash in `cerad.py` — the column was renamed to `input_data` in cat-stack but cerad.py still referenced the old name.

---

## [3.0.0] - 2026-03-19

### Changed
- **cat-llm is now a meta-package**: All domain logic has been moved to sub-packages (`cat-stack`, `cat-survey`, `cat-vader`, `cat-ademic`, `cat-pol`, `cat-cog`, `cat-web`). Installing `cat-llm` pulls in the full ecosystem. Individual packages can be installed separately for a lighter footprint.
- **README rewritten for ecosystem**: Updated README to describe the multi-package architecture, added ecosystem table and dependency diagram, dual Quick Start (meta-package vs direct install), and a new Domain Packages section with examples for each package.
- **Broadened framing**: Package description updated from survey-only to multi-domain (survey, social media, academic, political, cognitive assessment, web content).
- **`__init__.py` is now purely aliases**: Re-exports domain-suffixed functions (`classify_survey`, `classify_social`, `classify_academic`, `classify_policy`, `classify_web`, `cerad_drawn_score`) from sub-packages, plus domain-neutral `classify`/`extract`/`explore`/`summarize` from `cat-stack`.
- **`pyproject.toml` dependencies**: Replaced all direct Python dependencies with sub-package dependencies (`cat-stack>=0.1.0`, `cat-survey>=0.1.0`, etc.). Optional extras (`[pdf]`, `[embeddings]`, `[formatter]`) now delegate to `cat-stack`.

### Removed
- All source modules removed from `src/catllm/` (logic now lives in sub-packages). Only `__init__.py` and `__about__.py` remain.

---

## [2.10.0] - 2026-03-15

### Added
- **Robustness and batch features for `summarize()`**: Added `safety`, `max_retries`, `batch_retries`, `retry_delay`, `row_delay`, `fail_strategy`, `batch_mode`, `batch_poll_interval`, and `batch_timeout` parameters — achieving full parity with `classify()`.
  - **Safety incremental saves**: `safety=True` saves partial results to CSV after each row. New `_save_partial_summarize_results()` helper in `text_functions_ensemble.py`.
  - **Row delay**: `row_delay` pauses between processing rows for rate limit management.
  - **Fail strategy**: `fail_strategy="strict"` blanks the entire row if any model fails; `"partial"` (default) keeps successful results.
  - **Batch mode**: `batch_mode=True` submits summarization as async batch jobs for 50% cost savings. Supports single-model (`run_batch_summarize()`) and multi-model ensemble (`run_batch_ensemble_summarize()`) modes. PDF input raises an error (batch is text-only).
- **`_parse_batch_results()` parse_mode parameter**: Added `parse_mode="json"|"text"` to `_parse_batch_results()` in `_batch.py`. When `"text"`, skips `extract_json()` and returns raw text — needed for summarization batch results.
- **New batch summarization functions** in `_batch.py`: `_run_one_batch_summarize_job()`, `_run_one_sync_summarize_model()`, `run_batch_summarize()`, `run_batch_ensemble_summarize()`.
- **Example notebooks**:
  - `Summarizing Text and PDF Data.ipynb` — text/PDF summarization with all features
  - `Classifying Text with Local Models (Ollama).ipynb` — local model classification
  - `Ensemble Classification with Cloud and Local Models.ipynb` — ensemble patterns, temperature ensembles, parallel vs sequential execution, embedding tiebreaker
  - `Exploring Categories with explore().ipynb` — raw category extraction and saturation analysis
  - `Extracting Categories with extract().ipynb` — refined category extraction and classify workflow

### Fixed
- **`extract()` image/PDF dispatch bug**: `survey_question` was silently ignored for `input_type="image"` and `input_type="pdf"` — the code passed `description or ""` instead of the resolved survey question. Now correctly uses `resolved_survey_question` for all input types.

### Removed
- **Logprobs-based confidence scores** (`_confidence.py`): Removed the experimental logprobs feature due to unreliable behavior across providers. The module was never integrated into the public API.

---

## [2.9.0] - 2026-03-12

### Added
- **Embedding centroid tiebreaker** (`embedding_tiebreaker` parameter in `classify()`): Resolves true consensus ties (equal votes for 0 and 1) using embedding centroids built from unanimously-agreed rows. Compares tied texts to positive and negative centroids via cosine similarity. Adds `category_N_resolved_by` columns to output. Requires `pip install cat-llm[embeddings]`. Text input only, multi-model ensemble only, not supported in batch mode.
  - New parameter: `min_centroid_size` (int, default 3) — minimum unanimous rows needed to build centroids.
  - New internal module: `src/catllm/_tiebreaker.py`.

---

## [2.8.2] - 2026-03-11

### Added
- **`claude-code` provider backend**: Added `claude-code` as a provider in `_providers.py`. Each LLM call shells out to `claude -p` (print mode), enabling the full catllm pipeline (retries, `extract_json()`, `categories_per_call`, threading) powered by the user's Claude Code token allowance with no API key. Use via `cat.classify(..., model_source="claude-code", user_model="sonnet")` from a standalone terminal or Python script. Not usable from within a Claude Code session (nested sessions blocked by CLI).
- **`check_claude_cli_available()`** utility function in `_providers.py` (re-exported via `text_functions.py`).

### Changed
- **`/catllm:classify` conversational redesign**: Replaced the rigid step-by-step questionnaire with a conversational-first flow. After finding the file, shows data preview and a single open-ended prompt ("What would you like to do with this data?"). Parses column, categories, model preference, and context from the user's free-text response. Only asks follow-ups for missing required parameters.
- **Smart API key auto-detection**: The classify skill now probes the environment for all known API keys (OpenAI, Anthropic, Google, Mistral, xAI, HuggingFace) at startup. If found, mentions them proactively and defaults to cloud. If none found and ≤200 rows, defaults to Claude Code native mode.
- **Claude Code (Path B) hard-capped at 200 rows**: Native classification mode now enforces a strict 200-row limit instead of allowing users to proceed with a warning.
- API key validation in `text_functions.py` now skips `claude-code` provider (like Ollama).

---

## [2.8.1] - 2026-03-10

### Added
- **Claude Code classification mode in `/catllm:classify`**: Added "Claude Code (no API key)" as a third model location option alongside Cloud API and Ollama. When selected, Claude Code itself acts as the classifier — no API key or external setup needed. Supports natural-language input (e.g. `/catllm:classify survey.csv on the response column for positive, negative, neutral sentiment`), auto-discovers categories by reading data samples directly, and produces the same DataFrame output format as the API-based pipeline. Best for quick/casual classification of datasets under 200 rows. Cloud and Ollama options labeled as "core cat-llm pipeline, empirically validated" to distinguish from the native Claude Code mode.

---

## [2.8.0] - 2026-03-10

### Added
- **Chunked category classification** (`categories_per_call` parameter in `classify()`): Splits large category lists into smaller chunks, runs a separate LLM call per chunk with local 1..N numbering, and merges results back into global numbering. Reduces prompt complexity per call and can improve accuracy for large category sets (20+). Each chunk automatically gets a temporary "Other" catch-all category to give the LLM an escape hatch for ambiguous responses; the "Other" is dropped before merging. A unified "Other" column is added to the output when all real categories are 0 but at least one chunk flagged "Other". Not supported with `batch_mode=True`. Works with all input types (text, PDF, image), all providers, ensemble mode, and all prompting strategies.
  - New internal module: `src/catllm/_chunked.py` with `run_chunked_classification()` and `_run_single_chunk_call()`.

---

## [2.7.0] - 2026-03-07

### Added
- **Sequential ensemble mode** (`parallel` parameter in `classify()`): Controls concurrent vs sequential model execution. Default `None` auto-detects: sequential for all-local models (Ollama), parallel for cloud providers. Set `parallel=True` to force concurrent execution or `parallel=False` to force sequential. Sequential mode is useful for resource-constrained environments or debugging.
- **Ollama support for `explore()` and `extract()`**: Local Ollama models now get the same pre-flight validation as `classify()` — checks that Ollama is running, verifies the model is available, offers auto-download for missing models, and warns about system resources. New `auto_download` parameter on both functions.
- **Single-label classification mode** (`multi_label=False` in `classify()`): Switches from the default multi-label mode (multiple categories can be 1) to single-label mode (exactly one best category gets 1, all others 0). Only the prompt text changes — JSON schema, parsing, validation, ensemble consensus, and DataFrame output format are all unchanged. Works with all input types (text, PDF, image), all prompting strategies (CoT, context prompt, step-back), and batch mode.
- **Ensemble batch mode (experimental)**: `batch_mode=True` now works with multi-model ensembles. Each model submits its own batch job concurrently via `ThreadPoolExecutor`; results are merged through the existing `aggregate_results` + `build_output_dataframes` pipeline and return the same DataFrame format as synchronous ensemble mode (per-model columns, `_consensus`, `_agreement`). Providers without a batch API (HuggingFace, Perplexity, Ollama) fall back to synchronous calls automatically. Prints an `[CatLLM] NOTE: experimental` warning when used.
  - New internal helpers: `_run_one_batch_job` (extracted from `run_batch_classify`), `_run_one_sync_model` (sync fallback), and `run_batch_ensemble_classify` (orchestrator) in `src/catllm/_batch.py`.
- **Embedding-based similarity scores** (`embeddings=True` in `classify()`): Adds `category_N_similarity` columns (0–1 float) alongside the binary 0/1 classification columns. Uses a local sentence-transformer model (`BAAI/bge-small-en-v1.5`, 33M params, ~130MB) to compute cosine similarity between each input text and each category. Requires `pip install cat-llm[embeddings]`.
  - New parameters: `embeddings` (bool, default `False`) and `category_descriptions` (dict, default `None` — optional richer text per category for improved similarity, e.g. `{"Financial reasons (...)": "The person moved because of money, high rent, ..."}`).
  - Scores are independent per (text, category) pair — no softmax across categories. Works with single-model and ensemble modes. Skipped automatically for PDF/image input. Model downloaded from HuggingFace Hub on first use.
  - New internal module: `src/catllm/_embeddings.py`. New optional dependency group: `[embeddings]` (installs `sentence-transformers`).
- **`json_formatter=True` in `classify()`**: Opt-in local JSON formatter fallback that uses a fine-tuned Qwen2.5-0.5B model to fix malformed classification JSON before marking responses as failed. The formatter only runs when `extract_json()` produces invalid output — zero cost on the happy path. On first use, the model (~1GB) is downloaded from HuggingFace Hub ([chrissoria/catllm-json-formatter](https://huggingface.co/chrissoria/catllm-json-formatter)). Requires `pip install cat-llm[formatter]`.
- **`src/catllm/_formatter.py`**: New internal module with `ensure_formatter_available()`, `load_formatter()`, and `run_formatter()` functions for the JSON formatter fallback.
- **`[formatter]` optional dependency group**: `pip install cat-llm[formatter]` installs `torch`, `transformers`, and `accelerate`.

---

## [2.6.0] - 2026-03-05

### Added
- **`batch_mode=True` in `classify()`**: New async batch inference mode that reduces API costs by 50% and bypasses standard rate limits. Supported providers: OpenAI, Anthropic, Google (Gemini), Mistral, and xAI (Grok). Not supported: HuggingFace, Perplexity, Ollama.
  - Packages all classification requests as a JSONL file, submits a single batch job, polls for completion, and returns a DataFrame identical in format to the synchronous single-model path.
  - New parameters: `batch_poll_interval` (seconds between polls, default 30) and `batch_timeout` (max wait in seconds, default 86400 = 24h).
  - Incompatible with multi-model ensemble (`models` list with >1 entry), PDF/image input, and `progress_callback`.
  - Returns the same simplified DataFrame format as synchronous single-model mode: `category_1`, `category_2`, ... columns with no model suffix, consensus, or agreement columns.
- **`BatchJobExpiredError`**: New exception raised when a batch job expires or is cancelled. Includes the job ID for provider dashboard lookup.
- **`BatchJobFailedError`**: New exception raised when a batch job terminates in a failed state.
- **`src/catllm/_batch.py`**: New internal module implementing all batch logic (JSONL building, file upload, job creation, polling, result download and parsing) for all five supported providers via pure HTTP — no provider SDKs required.

### Fixed
- **Google (Gemini) batch**: Switched from file-upload to inline requests format; fixed terminal state names (`BATCH_STATE_SUCCEEDED` not `JOB_STATE_SUCCEEDED`); fixed result extraction path (`response.inlinedResponses.inlinedResponses`); fixed response ordering — Google returns results out of order, so responses are now mapped via `metadata.key` rather than positional index. Verified: ≤0.3pp accuracy delta vs synchronous calls.
- **Mistral batch**: Fixed response parsing — Mistral wraps the completion inside `response.body`, mirroring the OpenAI envelope. Verified: ≤0.4pp accuracy delta vs synchronous calls.

### Changed
- `CERAD_functions.py`: Refactored `cerad_drawn_score()` to call `classify()` directly instead of the deprecated `image_multi_class()`. All scoring logic unchanged.

---

## [2.5.0] - 2026-02-26

### Added
- **`has_other_category()` utility**: New function in `catllm._category_analysis` that detects whether a category list contains a catch-all / "Other" category. Uses a two-tier heuristic (anchored patterns for exact matches, phrase patterns for short categories) with an optional LLM fallback for ambiguous cases.
- **`add_other` parameter in `classify()`**: Automatically detects when categories lack a catch-all "Other" option and prompts the user to add one. Supports three modes: `"prompt"` (default, interactive), `True` (silent), `False` (disabled). Including an "Other" category improves accuracy by giving models an outlet for ambiguous responses.
- **`check_category_verbosity()` utility**: New function that uses a single LLM call to assess whether each category has a description and examples. Returns per-category flags (`has_description`, `has_examples`, `is_verbose`).
- **`check_verbosity` parameter in `classify()`**: Alerts users when categories lack descriptions or examples (1 API call). Verbose categories with descriptions and examples improve accuracy by ~7 pp over bare labels. Default `True`.
- **Evidence-based prompting strategy warnings**: `classify()` now prints informational warnings when users enable strategies that empirical evidence shows are ineffective or harmful for structured classification:
  - `chain_of_verification=True`: WARNING — degrades accuracy by ~2 pp, costs 4x API calls.
  - Few-shot examples (`example1`–`example6`): NOTE — degrades accuracy by ~1 pp, amplifies over-classification.
  - `thinking_budget > 0`: NOTE — negligible gains, high failure rates, massive latency increase.
  - `chain_of_thought=True`: NOTE — no measurable effect on accuracy.
  - `step_back_prompt=True`: NOTE — small/inconsistent gains, hurts top-tier models, 2x cost.

---

## [2.4.1] - 2026-02-19

### Fixed
- **NaN row handling in classify()**: Skipped rows (NaN input) no longer falsely list all models as failed. Previously, NaN inputs generated fake error results for every model, causing `failed_models` to contain all model names. Now skipped rows correctly show empty `failed_models` and NaN category values.

---

## [2.4.0] - 2026-02-11

### Fixed
- **Schema validation in aggregate_results**: Responses with at least one valid category key (0/1 value) are accepted, but invalid keys are now stripped before storing — prevents garbage values like `"yes"` from silently becoming phantom 0 votes in consensus.
- **Failed model output**: Failed models now produce `None`/NA in output CSVs instead of silent zeros, in both `_save_partial_results()` and `build_output_dataframes()`.
- **Batch retry detection**: Schema validation applied consistently to detect failures and verify retry success.

### Added
- **Missing keys tracking**: `aggregate_results()` now returns `missing_keys` counts per model, and a classification quality summary is printed after classification completes.

---

## [2.3.4] - 2026-02-11

### Fixed
- **HuggingFace thinking support**: Models that reason by default (e.g., Qwen3) can now be controlled via `thinking_budget=0`, which sends `chat_template_kwargs: {"enable_thinking": False}` to disable thinking mode. HuggingFace providers now correctly receive `thinking_budget` through the payload pipeline.
- **OpenAI reasoning model detection**: Added `gpt-5` to reasoning model prefix list alongside o1/o3/o4. Simplified temperature handling — reasoning models never set temperature (only default=1 is valid).

### Changed
- **Consolidated duplicate `UnifiedLLMClient`**: Removed ~930 lines of duplicated provider infrastructure from `text_functions.py`. `_providers.py` is now the single source of truth; `text_functions.py` re-exports all names for backward compatibility.
- **Added `ARCHITECTURE.md`**: Module dependency map and `classify()` call chain showing where each function and prompting strategy originates.

---

## [2.3.3] - 2026-02-11

### Fixed
- **Critical: Thinking support was applied to wrong module** — v2.3.2 fixes were only applied to `_providers.py`, but the classify pipeline imports `UnifiedLLMClient` from `text_functions.py`. All three provider fixes now applied to both modules.
- **Google thinking support**: Fixed `thinkingConfig` placement in `text_functions.py` — must be inside `generationConfig`, not at the top level. Added minimum budget of 128 tokens.
- **OpenAI reasoning support**: `reasoning_effort` now only applied to reasoning models (o1, o3, o4-series). Regular models like gpt-4o skip this parameter gracefully.
- **Anthropic thinking support**: Extended thinking + forced `tool_choice` are incompatible — now uses `tool_choice: "auto"` when thinking is enabled. Also added temperature=1 requirement and minimum budget of 1024 tokens.

---

## [2.3.2] - 2026-02-10

### Fixed
- **Google thinking support**: Fixed `thinkingConfig` placement — must be inside `generationConfig`, not at the top level. Added minimum budget of 128 tokens.
- **OpenAI reasoning support**: Fixed conflict between `reasoning_effort` and `temperature` — temperature is now omitted when reasoning is enabled (`thinking_budget > 0`).
- **Anthropic thinking support**: Temperature is now set to 1 (Anthropic requirement) when extended thinking is enabled, instead of using the user-specified creativity value.

---

## [2.3.1] - 2026-02-10

### Changed
- **Extraction defaults updated**: `divisions` changed from 5 to **12** and `iterations` changed from 3 to **8** for `extract()`, `explore()`, and the `main.py` wrapper. These new defaults were determined through empirical analysis: a 6x6 grid search over both parameters (10 repeats per cell, 360 total runs) showed that extraction consistency peaks at 12 divisions and 8 iterations, with no meaningful improvement beyond this point.

---

## [2.3.0] - 2026-02-08

### Added
- **`explore()` function**: New entry point for raw category extraction — returns every category string from every chunk across every iteration, with duplicates intact. Useful for analyzing category stability and building saturation curves.
- `return_raw` parameter on `explore_common_categories()` to support raw output mode

---

## [2.2.0] - 2025-02-08

### Added
- **Unified `classify()` API**: Added 9 missing parameters (`survey_question`, `use_json_schema`, `max_workers`, `fail_strategy`, `max_retries`, `batch_retries`, `retry_delay`, `pdf_dpi`, `auto_download`) — `classify()` is now the single entry point for all classification
- **4-tuple model format**: `(model, provider, api_key, {"creativity": 0.5})` for per-model temperature control in ensembles
- **Image/PDF auto-category extraction**: `categories="auto"` now works for images and PDFs via routing through `extract()`, not just text
- **Retry logic for image extraction**: Exponential backoff (6 attempts) for `call_model_with_image()` and `describe_image_with_vision()`
- `progress_callback` support for real-time progress tracking

### Fixed
- **Agreement calculation**: Now measures fraction of models agreeing with consensus (was incorrectly measuring fraction voting 1)
- **MIME type for Anthropic**: Normalized `image/jpg` to `image/jpeg` in `_encode_image()`, fixing 400 errors on Anthropic image API calls
- Removed dead duplicate `classify()` from `main.py`

### Changed
- HuggingFace Space app now uses `classify()` instead of `classify_ensemble()` directly
- All example/test scripts updated to use `classify()` API

---

## [2.0.0] - 2025-01-17

### Major Release: Simplified API & Ensemble Methods

Version 2.0 represents a major simplification of CatLLM's architecture and API, making it easier to install, use, and extend.

### Added
- **Ensemble classification**: Run multiple models in parallel and combine predictions
  - Cross-provider ensembles (GPT-4o + Claude + Gemini)
  - Self-consistency ensembles (same model with temperature variation)
  - Model comparison mode for side-by-side evaluation
- **Consensus voting methods**:
  - `"majority"` - 50%+ agreement required
  - `"two-thirds"` - 67%+ agreement required
  - `"unanimous"` - 100% agreement required
  - Custom numeric thresholds (e.g., `0.75` for 75%)
- **Visualization tools** in web app:
  - Classification matrix heatmap
  - Category distribution charts
  - Download buttons for all visualizations
- PDF report generation with methodology documentation

### Changed
- **Simplified to 3 core functions**:
  - `extract()` - Discover categories in your data
  - `classify()` - Assign categories to your data
  - `summarize()` - Generate summaries of your data
- **Removed SDK dependencies**: All API calls now use pure `requests` library
  - No more `openai`, `anthropic`, `google-generativeai` package requirements
  - Lighter installation, fewer dependency conflicts
  - Unified HTTP interface for all providers
- **Streamlined parameters**: Consistent parameter names across all functions
- Web app UI improvements: button alignment, Garamond font, improved layout

### Removed
- Direct SDK dependencies (openai, anthropic, google-generativeai, mistralai)
- Legacy function names (old aliases still work but are deprecated)

### Migration from 1.x
Most code will work without changes. Key differences:
- SDK-specific features (like streaming) are no longer available
- All providers now use the same HTTP-based interface
- New `models` parameter enables ensemble mode

---

## [0.1.15] - 2025-01-10

### Added
- `summarize()` function for text and PDF summarization with multi-model support
- `focus` parameter for `extract()` to prioritize specific themes during category discovery
- `progress_callback` parameter for PDF page-by-page progress updates
- Multi-model support in `classify()` via `models` parameter for ensemble classification
- Documentation for `summarize()` function in README

### Changed
- Converted web app from Gradio to Streamlit for better mobile support
- Improved PDF functionality in HuggingFace app

### Fixed
- Parameter mapping in `classify()` function
- Bug in extract function for edge cases
- Extract API now uses chat.completions for OpenAI-compatible providers

---

## [0.1.14] - 2025-01-02

### Added
- **Ollama support** for local model inference (llama3, mistral, etc.)
- Auto-download of Ollama models when not installed
- System resource checks before downloading large models
- Confirmation prompts before downloading Ollama models

### Changed
- Improved error messages and download warnings for Ollama integration

---

## [0.1.13] - 2024-12-30

### Added
- Unified HTTP-based multi-class text classification
- Multiple categories per item for PDFs and images
- Extract categories functionality for PDFs and images

### Changed
- Web app made mobile-friendly
- Auto-adjust `divisions` and `categories_per_chunk` for small datasets
- Aligned PDF function output format with text classifier

### Fixed
- Image classification output alignment with other classifiers
- Glitch causing errors in app when using image classification

---

## [0.1.12] - 2024-12-15

### Added
- **PDF document classification** with multiple processing modes:
  - `image` mode: renders pages as images for visual analysis
  - `text` mode: extracts text for text-based classification
  - `both` mode: combines image and text analysis
- **HuggingFace Spaces web app** for browser-based classification

### Changed
- Moved web app to CatLLM organization on HuggingFace

---

## [0.1.11] - 2024-12-01

### Added
- **Image classification** using vision models
- Image file upload support with description context
- Support for multiple image formats (PNG, JPG, JPEG, GIF, WEBP)

---

## [0.1.10] - 2024-11-20

### Added
- **Chain of Verification (CoVe)** prompting for improved accuracy
- **Step-back prompting** option for complex classifications
- **Context prompting** to add expert domain knowledge
- Warning messages for CoVe users about processing time

### Changed
- Refactored and tested multi_class function
- Cleaned up prompt code structure

### Fixed
- CoT prompt not producing structured output in some cases
- Error handling improvements for Google, OpenAI, and Mistral providers

---

## [0.1.9] - 2024-11-15

### Added
- **HuggingFace Inference API** support as model provider
- Auto-detection of model source based on model name
- Few-shot learning with `example1` through `example6` parameters

### Changed
- Default model for text classification set to GPT-4o

---

## [0.1.8] - 2024-11-10

### Added
- **Perplexity** as web search provider
- Advanced search with dates and confidence scores
- Formal URL output in web search function

### Changed
- Web search method no longer halts on rate limit
- Removed case sensitivity for `model_source` input

---

## [0.1.7] - 2024-11-05

### Added
- **Google search** capabilities for web search function
- Web search dataset building function
- Example script for categorizing text data

### Changed
- `creativity` parameter now optional (uses model defaults)
- Improved column names for easier understanding

### Fixed
- Error message when model is not valid
- Image inputs with file paths no longer crash the function

---

## [0.1.6] - 2024-10-25

### Added
- **xAI (Grok)** support for text classification
- Auto-create categories option in multi_class function
- Rate limit handling for OpenAI and Google

### Fixed
- Issue where whole row was converted to missing if one category wasn't output
- HuggingFace retry when incorrect JSON format is returned
- Column converting to 0s for valid rows
- Explore corpus failure when non-string value in rows

---

## [0.1.5] - 2024-10-15

### Added
- **Google (Gemini)** support for multi-class text classification
- **Anthropic (Claude)** support for CERAD and image functions
- **Mistral** support for CERAD and image functions
- Reference images provided within package for CERAD scoring

### Changed
- Updated license to be JOSS-acceptable (MIT)

---

## [0.1.4] - 2024-10-01

### Added
- `explore_common_categories()` function for automatic category discovery
- Research question parameter for guided category extraction
- Specificity parameter ("broad" or "specific") for category granularity

---

## [0.1.3] - 2024-09-15

### Added
- **CERAD cognitive assessment** scoring functions
- Support for reference images in CERAD analysis
- Option to specify whether image contains a reference

### Changed
- Separated CERAD functions into dedicated module

---

## [0.1.2] - 2024-09-01

### Added
- Image classification functions with OpenAI vision models
- UCNets example usage documentation

### Changed
- Package can now be imported as `catllm` instead of `cat_llm`

---

## [0.1.1] - 2024-08-15

### Added
- Logo and branding
- Improved README documentation

### Fixed
- Various small fixes and improvements

---

## [0.1.0] - 2024-08-01

### Added
- **Initial release**
- `classify()` function for multi-class text classification
- Support for OpenAI models (GPT-4, GPT-4o, GPT-3.5)
- Binary classification output (0/1) for each category
- CSV export functionality
- Basic error handling and retry logic

---

## Version History Summary

| Version | Date | Highlights |
|---------|------|------------|
| **2.10.0** | **2026-03-15** | **Summarize robustness & batch parity, 5 example notebooks, remove logprobs** |
| **2.9.0** | **2026-03-12** | **Embedding centroid tiebreaker for ensemble consensus ties** |
| **2.8.2** | **2026-03-11** | **Claude-code provider backend, redesigned /catllm:classify flow** |
| **2.8.1** | **2026-03-10** | **Claude Code classification mode in /catllm:classify** |
| **2.8.0** | **2026-03-10** | **Chunked category classification (categories_per_call)** |
| **2.7.0** | **2026-03-07** | **Sequential ensemble, Ollama for explore/extract, single-label, batch ensemble, embeddings, json_formatter** |
| **2.6.0** | **2026-03-05** | **Batch mode for classify (50% cost savings)** |
| **2.5.0** | **2026-02-26** | **Auto-add Other category, category verbosity check, prompting warnings** |
| **2.4.1** | **2026-02-19** | **Fix NaN row handling in classify** |
| **2.4.0** | **2026-02-11** | **Schema validation fixes, failed model output as NA** |
| **2.3.4** | **2026-02-11** | **HuggingFace thinking, OpenAI reasoning model detection** |
| **2.3.3** | **2026-02-11** | **Fix thinking support in classify pipeline (was applied to wrong module)** |
| **2.3.2** | **2026-02-10** | **Thinking fixes for Google, OpenAI, Anthropic (in _providers.py only)** |
| **2.3.1** | **2026-02-10** | **Empirically optimized extraction defaults (divisions=12, iterations=8)** |
| **2.3.0** | **2026-02-08** | **`explore()` for raw category extraction and saturation analysis** |
| **2.2.0** | **2025-02-08** | **Unified classify() API, image auto-categories, ensemble fixes** |
| **2.0.0** | **2025-01-17** | **Simplified API, ensemble methods, removed SDK dependencies** |
| 0.1.15 | 2025-01-10 | Summarization, focus parameter, Streamlit web app |
| 0.1.14 | 2025-01-02 | Ollama local inference |
| 0.1.13 | 2024-12-30 | Multi-category support, mobile web app |
| 0.1.12 | 2024-12-15 | PDF classification, HuggingFace app |
| 0.1.11 | 2024-12-01 | Image classification |
| 0.1.10 | 2024-11-20 | CoVe, step-back, context prompting |
| 0.1.9 | 2024-11-15 | HuggingFace support, few-shot learning |
| 0.1.8 | 2024-11-10 | Perplexity web search |
| 0.1.7 | 2024-11-05 | Google search, web search datasets |
| 0.1.6 | 2024-10-25 | xAI/Grok support, auto-categories |
| 0.1.5 | 2024-10-15 | Google/Anthropic/Mistral providers |
| 0.1.4 | 2024-10-01 | Category discovery function |
| 0.1.3 | 2024-09-15 | CERAD cognitive scoring |
| 0.1.2 | 2024-09-01 | Image classification |
| 0.1.1 | 2024-08-15 | Branding, documentation |
| 0.1.0 | 2024-08-01 | Initial release |

---

[2.10.0]: https://github.com/chrissoria/cat-llm/compare/v2.9.0...v2.10.0
[2.9.0]: https://github.com/chrissoria/cat-llm/compare/v2.8.2...v2.9.0
[2.8.2]: https://github.com/chrissoria/cat-llm/compare/v2.8.1...v2.8.2
[2.8.1]: https://github.com/chrissoria/cat-llm/compare/v2.8.0...v2.8.1
[2.8.0]: https://github.com/chrissoria/cat-llm/compare/v2.7.0...v2.8.0
[2.7.0]: https://github.com/chrissoria/cat-llm/compare/v2.6.0...v2.7.0
[2.6.0]: https://github.com/chrissoria/cat-llm/compare/v2.5.0...v2.6.0
[2.5.0]: https://github.com/chrissoria/cat-llm/compare/v2.4.1...v2.5.0
[2.4.1]: https://github.com/chrissoria/cat-llm/compare/v2.4.0...v2.4.1
[2.4.0]: https://github.com/chrissoria/cat-llm/compare/v2.3.4...v2.4.0
[2.3.4]: https://github.com/chrissoria/cat-llm/compare/v2.3.3...v2.3.4
[2.3.3]: https://github.com/chrissoria/cat-llm/compare/v2.3.2...v2.3.3
[2.3.2]: https://github.com/chrissoria/cat-llm/compare/v2.3.1...v2.3.2
[2.3.1]: https://github.com/chrissoria/cat-llm/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/chrissoria/cat-llm/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/chrissoria/cat-llm/compare/v2.0.0...v2.2.0
[2.0.0]: https://github.com/chrissoria/cat-llm/compare/v0.1.15...v2.0.0
[0.1.15]: https://github.com/chrissoria/cat-llm/compare/v0.1.14...v0.1.15
[0.1.14]: https://github.com/chrissoria/cat-llm/compare/v0.1.13...v0.1.14
[0.1.13]: https://github.com/chrissoria/cat-llm/compare/v0.1.12...v0.1.13
[0.1.12]: https://github.com/chrissoria/cat-llm/compare/v0.1.11...v0.1.12
[0.1.11]: https://github.com/chrissoria/cat-llm/compare/v0.1.10...v0.1.11
[0.1.10]: https://github.com/chrissoria/cat-llm/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/chrissoria/cat-llm/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/chrissoria/cat-llm/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/chrissoria/cat-llm/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/chrissoria/cat-llm/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/chrissoria/cat-llm/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/chrissoria/cat-llm/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/chrissoria/cat-llm/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/chrissoria/cat-llm/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/chrissoria/cat-llm/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/chrissoria/cat-llm/releases/tag/v0.1.0
