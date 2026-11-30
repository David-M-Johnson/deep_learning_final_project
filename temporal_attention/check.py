"""Check soft-recency attention against explicit algebra and finite gradients."""
import json
import time
import torch
from .model import TAttention


def main():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    layer = TAttention(256, 4, 0).eval()
    x = torch.randn(12, 8, 256, requires_grad=True)
    z = layer.norm1(x)
    q, k, v = layer.qtrans(z), layer.ktrans(z), layer.vtrans(z)
    position = torch.arange(8)
    bias = -torch.log(torch.tensor(2.0)) * (7-position) / 4
    chunks=[]
    for qh,kh,vh in zip(q.chunk(4,-1),k.chunk(4,-1),v.chunk(4,-1)):
        weights=((qh@kh.transpose(-1,-2))+bias).softmax(-1)
        chunks.append(weights@vh)
    expected=layer.norm2(z+torch.cat(chunks,-1))
    expected=expected+layer.ffn(expected)
    actual=layer(x)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert torch.isclose((bias[0]-bias[4]).exp(), torch.tensor(0.5))
    actual.square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
    print(json.dumps({'checks':'passed', 'width':256, 'history':8, 'half_life':4}))

if __name__=='__main__': main()
