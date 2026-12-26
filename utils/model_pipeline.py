import torch
import torch.nn.functional as F

#PCB PKT AA
def compute_log_probs(logits, input_ids):
    '''
    return individual token log probability. 
    '''
    shifted_logits = logits[:, :-1, :]
    shifted_ids = input_ids[:, 1:]

    log_probs = F.log_softmax(
        shifted_logits.float(),
        dim=-1
    )

    #gathers the log_prob of the token at index
    token_log_probs = torch.gather(
        log_probs,
        dim=-1,
        index=shifted_ids.unsqueeze(-1)).squeeze(-1)

    return token_log_probs
    
def compute_prob_ratio(current_log_probs, old_log_probs):
    '''
    returns the ratio from new_probs to old probs
    '''
    ratio = torch.exp(
        current_log_probs - old_log_probs.detach()
    )
    return ratio

def compute_advantages(rewards, eps=1e-8):

    mean = rewards.mean(dim=-1, keepdim=True)

    std = rewards.std(
        dim=-1,
        keepdim=True,
        unbiased=False
    )

    advantages = (rewards - mean) / (std + eps)

    return advantages

def compute_kl(current_log_probs, ref_log_probs):

    # log(Q/P)
    log_ratio = (
        ref_log_probs.detach() - current_log_probs
    )

    # Q/P - log(Q/P) - 1
    kl = torch.expm1(log_ratio) - log_ratio

    return kl

def grpo_loss_fn(
    current_log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    completion_mask,
    epsilon=0.2,
    beta=0.04):

    # PCB PKT AA

    # 1. Probability ratio
    # current_log_probs = [B, G, T]
    # old_log_probs = [B, G, T]
    # output = [B, G, T]
    ratio = compute_prob_ratio(
        current_log_probs,
        old_log_probs
    )

    # 2. Clipped ratio
    # output = [B, G, T]
    clipped_ratio = torch.clamp(
        ratio,
        1 - epsilon,
        1 + epsilon
    )

    # 3. Broadcast response-level advantages
    # output = [B, G, 1]
    advantages = advantages.detach().unsqueeze(-1)

    # 4. Policy objective
    # output = [B, G, T]
    objective = torch.minimum(
        ratio * advantages,
        clipped_ratio * advantages
    )

    # 5. KL regularization
    # output = [B, G, T]
    kl = compute_kl(
        current_log_probs,
        ref_log_probs
    )

    # 6. Token-level loss
    # output = [B, G, T]
    token_loss = -objective + beta * kl

    # 7. Average over valid completion tokens
    # output: [B, G]
    response_loss = (
        (token_loss * completion_mask).sum(dim=-1)
        / completion_mask.sum(dim=-1).clamp(min=1)
    )

    # 8. Average over responses and prompts
    loss = response_loss.mean()

    return loss

def soft_gate(ratio, tau):

    # ratio: [B, G, T]
    # tau: scalar or [B, G, 1]

    x = tau * (ratio - 1)
    # [B, G, T]
    # Center the sigmoid around ratio = 1

    gate = torch.sigmoid(x)
    # [B, G, T]
    # Values between 0 and 1

    soft_ratio = (4 / tau) * gate
    # [B, G, T]
    # Normalize the derivative at ratio = 1

    return soft_ratio

def sapo_loss_function(
    current_log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    completion_mask,
    tau_pos=1.0,
    tau_neg=1.05,
    beta=0.04
):

    # B = Number of original prompts
    # G = Generated responses per prompt
    # T = Padded completion length

    # 1. Probability ratio
    ratio = compute_prob_ratio(
        current_log_probs,
        old_log_probs
    )
    # [B, G, T]

    # 2. Broadcast advantages
    advantages = advantages.detach().unsqueeze(-1)
    # [B, G] -> [B, G, 1]

    # 3. Select temperature
    tau = torch.where(
        advantages > 0,
        tau_pos,
        tau_neg
    )
    # [B, G, 1]

    # 4. Apply soft gate
    soft_ratio = soft_gate(ratio, tau)
    # [B, G, T]

    # 5. Policy objective
    objective = soft_ratio * advantages
    # [B, G, T]

    # 6. KL regularization
    kl = compute_kl(
        current_log_probs,
        ref_log_probs
    )
    # [B, G, T]

    # 7. Token-level loss
    token_loss = -objective + beta * kl
    # [B, G, T]

    # 8. Average over valid completion tokens
    response_loss = (
        (token_loss * completion_mask).sum(dim=-1)
        / completion_mask.sum(dim=-1).clamp(min=1)
    )
    # [B, G]

    # 9. Average over responses and prompts
    loss = response_loss.mean()
    # [] Scalar

    return loss