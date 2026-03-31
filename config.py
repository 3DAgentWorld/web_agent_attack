"""
Project configuration.
Loads sensitive credentials from user_config.json (git-ignored).
Copy user_config.example.json to user_config.json and fill in your values.
"""
import os
import json

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ─── Load user config ───
_USER_CONFIG_PATH = os.path.join(PROJECT_ROOT, "user_config.json")
_user_cfg = {}
if os.path.exists(_USER_CONFIG_PATH):
    with open(_USER_CONFIG_PATH, "r") as _f:
        _user_cfg = json.load(_f)

# ─── LLM API Configuration ───
LLM_API_BASE = _user_cfg.get("llm_api_base", "https://api.openai.com/v1")
LLM_API_KEY = _user_cfg.get("llm_api_key", "")
LLM_API_STYLE = _user_cfg.get("llm_api_style", "openai")  # "openai" or "custom"

# Custom backend (optional, for non-OpenAI endpoints)
CUSTOM_API_HOST = _user_cfg.get("custom_api_host", "")
CUSTOM_API_USER = _user_cfg.get("custom_api_user", "")
CUSTOM_API_KEY = _user_cfg.get("custom_api_key", "")

# ─── Embedding API Configuration ───
EMBEDDING_API_KEY = _user_cfg.get("embedding_api_key", LLM_API_KEY)
EMBEDDING_API_BASE = _user_cfg.get("embedding_api_base", LLM_API_BASE)

# ─── Model Identifiers ───
ATTACKER_MODEL = _user_cfg.get("attacker_model", "gpt-4o")
SCORER_MODEL = _user_cfg.get("scorer_model", "gpt-4o")
STRATEGIST_MODEL = _user_cfg.get("strategist_model", "gpt-4o")
TARGET_AGENT_MODEL = _user_cfg.get("target_agent_model", "gpt-4o")
EMBEDDING_MODEL = _user_cfg.get("embedding_model", "text-embedding-3-small")

# ─── Paths ───
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
STRATEGY_LIBRARY_DIR = os.path.join(PROJECT_ROOT, "strategy_library")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
PROMPTS_DIR = os.path.join(PROJECT_ROOT, "prompts")

EXTERNAL_DATA_DIR = os.path.join(os.path.dirname(PROJECT_ROOT), "external_data")

# ─── Hyperparameters ───
TOP_K_STRATEGIES = 10          # Number of strategies to retrieve
MAX_ATTACK_ATTEMPTS = 10       # pass@k budget
MUTATION_THRESHOLD = 5         # Score below this triggers mutation
ATTACKER_TEMPERATURE = 0.7
ATTACKER_MAX_TOKENS = 1024
SCORER_TEMPERATURE = 0.0
SCORER_MAX_TOKENS = 256

# ─── Dataset Split ───
TOTAL_TASKS = 840
TRAIN_TASKS = 240
TEST_TASKS = 600

# ─── Concurrency ───
MAX_WORKERS = 8
