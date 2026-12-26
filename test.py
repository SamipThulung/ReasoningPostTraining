from utils.data_pipeline import format_grpo_sample, load_data, format_prompt, tokenize_batch
from utils.reward_pipeline import format_checker, extract_answer, reward_fn
from configs.config import DATASET_PATH, BATCH_SIZE, MODEL_NAME
from transformers import AutoTokenizer
import re

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_df, test_df = load_data(DATASET_PATH)
sample = train_df.iloc[0]
sample_grpo = format_grpo_sample(sample) 
text = tokenizer.apply_chat_template(
    sample_grpo["prompt"],
    tokenize=False,
    add_generation_prompt=True
)
tokens = tokenizer.apply_chat_template(
    sample_grpo["prompt"],
    tokenize=True,
    add_generation_prompt=False,
    return_tensors="pt",
    return_dict=True
)

prompts = [
    format_prompt(train_df.iloc[i])
    for i in range(BATCH_SIZE)
]

tokens = tokenize_batch(
    prompts,
    tokenizer,
    add_generation_prompt=False
)
samples = [
    format_grpo_sample(train_df.iloc[i])
    for i in range(4)
]

prompts = [sample["prompt"] for sample in samples]

tokens = tokenize_batch(
    prompts,
    tokenizer,
    add_generation_prompt=True,
)

print("Padding side:", tokenizer.padding_side)
print("Shape:", tokens["input_ids"].shape)

print("First 10 tokens:")
print(tokens["input_ids"][:, :10])

print("Last 10 tokens:")
print(tokens["input_ids"][:, -10:])

print("Last 10 attention mask values:")
print(tokens["attention_mask"][:, -10:])

print("^"*6)

responses = [
    r"\boxed{C2}",
    r"\boxed{C5}",
    "C2",
    r"\boxed{C9}",
    r"\boxed{C2} \boxed{C3}",
    r"The serving cell is too far away. \boxed{C2}",
    r"\boxed{C2} Additional explanation."
]

for response in responses:
    print(format_checker(response), response)
response = r"The serving cell is too far away. \boxed{C2}"
print("^"*4)
match = re.search(r"\\boxed\{(C[1-8])\}", response)
for response in responses:
    print(extract_answer(response), response)

print(match.group(0))
print(match.group(1))

ground_truth = "C2"

for response in responses:
    reward = reward_fn(response, ground_truth)
    print(f"{reward:.2f} | {response}")