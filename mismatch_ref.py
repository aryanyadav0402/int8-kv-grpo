"""Reference math for the mismatch study. Tested on CPU; see test_mismatch_ref.py."""
import torch


def truncate_logits_like_vllm(logits: torch.Tensor, top_k: int = -1, top_p: float = 1.0) -> torch.Tensor:
    """Mask logits with vLLM's top-k/top-p semantics (mirrors vllm apply_top_k_top_p_pytorch).

    logits: [T, V] float tensor, already divided by temperature.
    Returns a new tensor with excluded vocab entries set to -inf.
    """
    if top_k in (-1, 0, None) and (top_p is None or top_p >= 1.0):
        return logits.clone()
    out = logits.clone()
    logits_sort, logits_idx = out.sort(dim=-1, descending=False)
    if top_k not in (-1, 0, None):
        k = torch.full((out.size(0),), top_k, dtype=torch.long, device=out.device)
        kth = logits_sort.gather(1, (logits_sort.size(1) - k).unsqueeze(1))
        logits_sort = logits_sort.masked_fill(logits_sort < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        probs_sum = torch.cumsum(logits_sort.softmax(dim=-1), dim=-1)
        mask = probs_sum <= 1 - top_p
        mask[:, -1] = False  # keep at least one token
        logits_sort = logits_sort.masked_fill(mask, float("-inf"))
    return out.scatter(dim=-1, index=logits_idx, src=logits_sort)


def trainer_token_logprobs(logits: torch.Tensor, tokens: torch.Tensor, temperature: float = 1.0,
                           top_k: int = -1, top_p: float = 1.0):
    """Log-probs of the sampled tokens as the trainer would compute them.

    logits: [T, V] raw logits at the positions that predicted each response token.
    tokens: [T] sampled response token ids.
    Returns (full, truncated): full-vocab log-probs, and log-probs renormalised over the
    top-k/top-p kept set (what vLLM reports under logprobs_mode='processed_logprobs').
    A token outside the kept set gets -inf in `truncated`; that should never happen for
    tokens vLLM actually sampled, so count it as a diagnostic.
    """
    scaled = logits.float() / temperature
    full = torch.log_softmax(scaled, dim=-1).gather(-1, tokens[:, None]).squeeze(-1)
    trunc_logits = truncate_logits_like_vllm(scaled, top_k=top_k, top_p=top_p)
    truncated = torch.log_softmax(trunc_logits, dim=-1).gather(-1, tokens[:, None]).squeeze(-1)
    return full, truncated


def mismatch_stats(logp_rollout: torch.Tensor, logp_trainer: torch.Tensor, is_threshold: float = 2.0):
    """Per-sequence mismatch statistics for one response.

    Both inputs: [T] log-probs of the same sampled tokens.
    Ratio convention (as in verl rollout correction, decoupled mode): r_t = pi_trainer / pi_rollout.
    Samples come from pi_rollout, so these estimate KL(pi_rollout || pi_trainer):
      k1 = mean(-log r)   (unbiased, can be negative per sample)
      k3 = mean(r - 1 - log r)   (non-negative, lower variance)
    """
    log_r = (logp_trainer - logp_rollout).double()
    r = torch.exp(log_r)
    return {
        "len": int(log_r.numel()),
        "abs_diff_mean": log_r.abs().mean().item(),
        "abs_diff_max": log_r.abs().max().item(),
        "k1": (-log_r).mean().item(),
        "k3": (r - 1 - log_r).mean().item(),
        "seq_log_ratio": log_r.sum().item(),
        "token_is_trunc_frac": (r > is_threshold).double().mean().item(),
    }


def ess_fraction(weights: torch.Tensor) -> float:
    """Normalised effective sample size (sum w)^2 / (n * sum w^2), in (0, 1]."""
    w = weights.double()
    return ((w.sum() ** 2) / (w.numel() * (w ** 2).sum())).item()


def seq_is_ess(seq_log_ratios: torch.Tensor, threshold: float | None = None) -> float:
    """ESS fraction of sequence-level IS weights exp(sum log r), optionally truncated (Seq-TIS)."""
    w = torch.exp(seq_log_ratios.double().clamp(-20, 20))  # same +/-20 safety bound as verl
    if threshold is not None:
        w = w.clamp(max=threshold)
    return ess_fraction(w)
