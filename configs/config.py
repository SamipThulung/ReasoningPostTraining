from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = str(PROJECT_ROOT / "data/raw/telelogs")

SYSTEM_PROMPT = r"""
    You are an expert in 5G wireless network optimization.
    Analyze the provided drive-test data and engineering parameters
    to identify the most likely root cause. 
    Enclose the final answer in \\boxed{}.""".strip()

MODEL_NAME = "Qwen/Qwen3-4B"
BATCH_SIZE = 4