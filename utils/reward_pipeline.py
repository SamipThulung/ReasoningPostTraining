import re
import torch

def format_checker(response):
    pattern = r"\\boxed\{C[1-8]\}"

    matches = re.findall(pattern, response)

    return (
        len(matches) == 1
        and response.count(r"\boxed") == 1
        and response.strip().endswith(matches[0])
    )

def extract_answer(response):
    if not format_checker(response):
        return None

    pattern = r"\\boxed\{(C[1-8])\}"
    match = re.search(pattern, response)

    return match.group(1)

def reward_fn(response, ground_truth, format_weight=0.1):

    predicted_answer = extract_answer(response)

    correctness_reward = float(
        predicted_answer == ground_truth
    )

    format_reward = float(format_checker(response))

    reward = correctness_reward + format_weight * format_reward

    return reward



def compute_advantages(rewards, eps=1e-8):
    '''
    Rewards = (Batch, Rewards)
    For example:
    rewards = [
        [0, 1.1, 0, 1],
        [1, 0, 0, 0]],
        [1.1, 0, 0, 1],
    ]
    '''
    mean = rewards.mean(dim=-1, keepdim=True)

    std = rewards.std(
        dim=-1,
        keepdim=True,
        unbiased=False
    )

    advantages = (rewards - mean) / (std + eps)

    return advantages

def extract_diagnostic_answer(response):

    pattern = r"\\boxed\{(C[1-8])\}"

    matches = re.findall(pattern, response)

    if len(matches) != 1:
        return None

    return matches[0]