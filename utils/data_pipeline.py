import sys
from pathlib import Path
from datasets import load_from_disk
from configs.config import SYSTEM_PROMPT
from sklearn.model_selection import train_test_split


def split_data(
    train_df,
    val_size=0.1,
    seed=42):

    train_split, val_split = train_test_split(
        train_df,
        test_size=val_size,
        random_state=seed,
        stratify=train_df["answer"]
    )

    train_split = train_split.reset_index(drop=True)
    val_split = val_split.reset_index(drop=True)

    return train_split, val_split

def load_data(path):
    dataset = load_from_disk(path)
    train, test = dataset["train"], dataset["test"]
    train_df, test_df = train.to_pandas(), test.to_pandas()
    return train_df, test_df

def format_prompt(sample):
    formatted_prompt = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": sample["question"]},
        {
            "role": "assistant",
            "content": rf"\boxed{{{sample['answer']}}}"}]
    return formatted_prompt

def format_grpo_sample(sample):
    formatted_prompt = {
        "prompt": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": sample["question"]}],
        "answer": sample["answer"]}
    return formatted_prompt

def tokenize_batch(prompts, tokenizer, add_generation_prompt=True):

    tokenizer.padding_side = (
        "left" if add_generation_prompt else "right"
    )

    tokens = tokenizer.apply_chat_template(
        prompts,
        tokenize=True,
        padding=True,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True
    )
    return tokens

