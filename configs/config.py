from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = str(PROJECT_ROOT / "data/raw/telelogs")

SYSTEM_PROMPT = r"""
            You are an expert in 5G wireless network optimization.
            
            Identify the most likely root cause using the provided
            drive-test data and engineering parameters.
            
            Rules:
            - Select exactly one cause from C1 to C8.
            - Provide at most 3 concise sentences of reasoning.
            - Do not repeat the input data.
            - Do not analyze every possible cause individually.
            - End with exactly \boxed{Cx}, replacing Cx with
              the selected cause.
            - Do not write anything after the boxed answer.
            """

MODEL_NAME = "Qwen/Qwen3-1.7B"
BATCH_SIZE = 4