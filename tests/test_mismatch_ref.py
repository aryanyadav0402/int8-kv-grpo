import math
import torch
from mismatch_ref import (truncate_logits_like_vllm, trainer_token_logprobs, mismatch_stats,
                          ess_fraction, seq_is_ess)


def vllm_oracle(logits, k, p):
    """Verbatim logic of vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p_pytorch (main, Sep 2026)."""
    logits = logits.clone()
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    if k is not None:
        top_k_mask = logits_sort.size(1) - k.to(torch.long)
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -float("inf"))
    if p is not None:
        probs_sort = logits_sort.softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def test_matches_vllm_oracle():
    torch.manual_seed(0)
    for _ in range(50):
        T, V = 7, 300
        logits = torch.randn(T, V) * 3
        for top_k, top_p in [(-1, 0.9), (20, 1.0), (20, 0.8), (5, 0.5), (-1, 0.99)]:
            ours = truncate_logits_like_vllm(logits, top_k=top_k, top_p=top_p)
            k = None if top_k == -1 else torch.full((T,), top_k)
            p = None if top_p >= 1.0 else torch.full((T,), top_p)
            ref = vllm_oracle(logits, k, p)
            assert torch.equal(torch.isinf(ours), torch.isinf(ref))
            assert torch.allclose(ours[~torch.isinf(ours)], ref[~torch.isinf(ref)])
    if torch.cuda.is_available():
        logits = torch.randn(7, 300, device="cuda")
        ours = truncate_logits_like_vllm(logits, top_k=20, top_p=0.9)
        ref = vllm_oracle(
            logits,
            torch.full((7,), 20, device="cuda"),
            torch.full((7,), 0.9, device="cuda"),
        )
        assert torch.equal(torch.isinf(ours), torch.isinf(ref))
        assert torch.allclose(ours[~torch.isinf(ours)], ref[~torch.isinf(ref)])


def test_no_truncation_equals_full():
    torch.manual_seed(1)
    logits = torch.randn(10, 50)
    toks = torch.randint(0, 50, (10,))
    full, trunc = trainer_token_logprobs(logits, toks, temperature=1.0)
    assert torch.allclose(full, trunc)


def test_truncated_is_renormalised_and_ge_full():
    torch.manual_seed(2)
    logits = torch.randn(12, 80) * 2
    kept = truncate_logits_like_vllm(logits, top_p=0.9)
    probs = torch.softmax(kept, dim=-1)
    assert torch.allclose(probs.sum(-1), torch.ones(12, dtype=probs.dtype))
    # pick tokens inside the kept set: truncated logprob >= full logprob
    toks = kept.argmax(-1)
    full, trunc = trainer_token_logprobs(logits, toks, top_p=0.9)
    assert torch.all(trunc >= full - 1e-6)


def test_identical_policies_give_zero_mismatch():
    lp = torch.log(torch.rand(100) * 0.9 + 0.05)
    s = mismatch_stats(lp, lp.clone())
    assert s["abs_diff_mean"] == 0 and abs(s["k1"]) < 1e-12 and abs(s["k3"]) < 1e-12
    assert s["seq_log_ratio"] == 0 and s["token_is_trunc_frac"] == 0


def test_k3_nonnegative():
    torch.manual_seed(3)
    for _ in range(100):
        a = torch.log(torch.rand(64) * 0.9 + 0.05)
        b = a + 0.01 * torch.randn(64)
        assert mismatch_stats(a, b)["k3"] >= 0


def test_ess_bounds():
    assert math.isclose(ess_fraction(torch.ones(32)), 1.0)
    w = torch.zeros(10); w[0] = 1.0
    assert math.isclose(ess_fraction(w), 0.1)


def test_seq_ess_falls_with_length():
    # iid per-token log-ratio noise: sequence log-ratio variance grows with T, so ESS should fall
    torch.manual_seed(4)
    sigma = 0.02
    ess = []
    for T in [100, 1000, 10000]:
        seq = torch.randn(512, T).mul(sigma).sum(-1)
        ess.append(seq_is_ess(seq))
    assert ess[0] > ess[1] > ess[2]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
