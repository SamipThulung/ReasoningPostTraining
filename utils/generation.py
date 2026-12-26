import torch
from utils.model_pipeline import compute_log_probs

@torch.no_grad()
def model_generate(
    model,
    tokenizer,
    batch,
    max_new_tokens=128,
    do_sample=False
):
    print("Requested max_new_tokens:", max_new_tokens)
    
    model.eval()

    device = next(model.parameters()).device

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    # [B, P]
    prompt_length = input_ids.shape[1]

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "pad_token_id": tokenizer.pad_token_id
    }

    # if do_sample:
    #     generation_kwargs.update({
    #         "temperature": 1.0,
    #         "top_p": 1.0,
    #         "top_k": 0
    #     })
    
    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        **generation_kwargs
    )
    generated_length = output_ids.shape[1] - input_ids.shape[1]

    print("Requested tokens:", max_new_tokens)
    print("Generated tokens:", generated_length)
    
    assert generated_length <= max_new_tokens
    # [B, P + T]

    completion_ids = output_ids[:, prompt_length:]
    # [B, T]

    responses = tokenizer.batch_decode(
        completion_ids,
        skip_special_tokens=True
    )
    # List[str], length B

    return output_ids, completion_ids, responses

def generate_group(
    model,
    tokenizer,
    batch,
    group_size=4,
    max_new_tokens=512 ):

    # Original batch dimensions
    B, P = batch["input_ids"].shape
    G = group_size

    # 1. Expand each prompt G times
    expanded_batch = {
        "input_ids": batch["input_ids"].repeat_interleave(
            G, dim=0
        ),
        "attention_mask": batch["attention_mask"].repeat_interleave(
            G, dim=0
        )
    }
    # [B*G, P]

    # 2. Generate sampled responses
    output_ids, completion_ids, responses = model_generate(
        model,
        tokenizer,
        expanded_batch,
        max_new_tokens=max_new_tokens,
        do_sample=True
    )

    # output_ids:     [B*G, P+T]
    # completion_ids: [B*G, T]
    # responses:      List[str], length B*G

    # 3. Group decoded responses by prompt
    grouped_responses = [
        responses[i * G:(i + 1) * G]
        for i in range(B)
    ]
    # Nested list [B][G]

    return (
        expanded_batch,
        output_ids,
        completion_ids,
        grouped_responses
    )

def create_completion_mask(
    completion_ids,
    eos_token_ids):

    # completion_ids: [B*G, T]

    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]

    eos_token_ids = torch.tensor(
        eos_token_ids,
        device=completion_ids.device
    )
    # [E]

    is_eos = torch.isin(
        completion_ids,
        eos_token_ids
    )
    # [B*G, T]

    eos_before = (
        is_eos.cumsum(dim=-1) - is_eos.long()
    )
    # [B*G, T]

    completion_mask = (eos_before == 0).long()
    # [B*G, T]

    return completion_mask




def get_completion_log_probs(
    model,
    output_ids,
    prompt_attention_mask,
    completion_mask):

    device = next(model.parameters()).device

    output_ids = output_ids.to(device)
    prompt_attention_mask = prompt_attention_mask.to(device)
    completion_mask = completion_mask.to(device)

    # 1. Get prompt length
    P = prompt_attention_mask.shape[1]

    # 2. Construct full attention mask
    full_attention_mask = torch.cat(
        [prompt_attention_mask, completion_mask],
        dim=-1
    )
    # [B*G, P+T]

    # 3. Construct position IDs for left padding
    position_ids = full_attention_mask.long().cumsum(-1) - 1

    position_ids.masked_fill_(
        full_attention_mask == 0, 1
    )

    # 4. Forward pass
    outputs = model(
        input_ids=output_ids,
        attention_mask=full_attention_mask,
        position_ids=position_ids,
        use_cache=False
    )

    logits = outputs.logits
    # [B*G, P+T, V]

    # 5. Retain the last prompt position
    #    and all completion positions
    selected_logits = logits[:, P-1:, :]
    selected_ids = output_ids[:, P-1:]

    # selected_logits: [B*G, T+1, V]
    # selected_ids:    [B*G, T+1]

    # 6. Reuse our existing shifted log-prob function
    completion_log_probs = compute_log_probs(
        selected_logits,
        selected_ids
    )
    # [B*G, T]

    return completion_log_probs