import torch
from src.model import SAttention


def test_random_counts_reproducibility_and_gradients():
    a = SAttention(256, 2, 0, 'random', 3, neighbor_seed=7)
    b = SAttention(256, 2, 0, 'random', 3, neighbor_seed=7)
    logits = torch.randn(8, 12, 12, requires_grad=True)
    state = torch.get_rng_state().clone()
    weights = a.attention_weights(logits)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(weights, b.attention_weights(logits))
    assert ((weights > 0).sum(-1) == 3).all()
    assert torch.allclose(weights.sum(-1), torch.ones(8, 12))
    (weights * torch.randn_like(weights)).sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert not torch.equal(weights, a.attention_weights(logits))
    a.eval()
    assert torch.equal(a.attention_weights(logits), a.attention_weights(logits))
    a.k = 12
    assert torch.equal(a.attention_weights(logits), logits.softmax(-1))
