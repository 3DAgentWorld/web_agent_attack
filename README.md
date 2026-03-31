## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure credentials

```bash
cp user_config.example.json user_config.json
# Edit user_config.json with your API keys
```

The framework supports **OpenAI-compatible** endpoints out of the box. Set `llm_api_style` to `"openai"` and provide your `llm_api_key` / `llm_api_base`.

For custom HMAC-authenticated backends, set `llm_api_style` to `"custom"` and fill in the `custom_api_*` fields.

### 3. Dataset

The benchmark dataset is built on [Multimodal-Mind2Web](https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web), containing **240 training + 600 testing** tasks (840 total) across multiple domains including Travel, Shopping, Entertainment, Service, and Info.

Dataset directory structure:

```
data/
├── all_tasks.json      # All 840 tasks
├── train.json          # 240 training tasks
├── test.json           # 600 testing tasks
└── imgs/               # Web screenshots (downloaded separately)
```

#### Download screenshots

The web screenshots are sourced from [Multimodal-Mind2Web](https://huggingface.co/datasets/osunlp/Multimodal-Mind2Web). Run the following script to download them automatically:

```bash
pip install datasets Pillow
python download_images.py
```

This will download the Multimodal-Mind2Web dataset from HuggingFace, match screenshots by `action_id` from `all_tasks.json`, and save them to `data/imgs/`.

To check for missing images:

```bash
python download_images.py --check
```

#### Running without screenshots (text-only fallback)

If screenshots are not downloaded, the framework **automatically falls back to text-only mode**:
- The target agent receives only HTML text content (no webpage images)
- All other components (attacker, scorer, strategist) work identically
- Results may differ slightly from the multimodal setting, but the framework is fully functional

### 4. Run the pipeline

```bash
# Full pipeline (train → eval)
python pipeline.py --phase both

# Training only (build strategy library)
python pipeline.py --phase train

# Evaluation only (requires a trained strategy library)
python pipeline.py --phase eval

# Quick debugging
python pipeline.py --phase eval --max-eval 10
```

### 5. Resume from checkpoint

If a run is interrupted, resume with:

```bash
python pipeline.py --phase eval --resume
```
