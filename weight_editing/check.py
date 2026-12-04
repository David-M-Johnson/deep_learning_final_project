"""Check the mathematical edits and tensor boundaries on a real checkpoint."""
import torch
from explore import apply, load_model


def main():
    torch.manual_seed(0)
    _,cp,_=load_model(2)
    original=cp['model_state_dict'];before={k:v.clone() for k,v in original.items()}
    u=torch.randn(256);u/=u.norm()
    diag={'directions':{'temporal':{'error':u}},
          'neurons':{'temporal':[7,2,1]},'gate_features':{'mean':[7,2,1]}}
    edit={'kind':'project','label':'temporal','mode':'error','alpha':.3}
    state=apply(original,edit,diag)
    x=torch.randn(7,256);w=original['layers.2.ffn.3.weight'];b=original['layers.2.ffn.3.bias']
    y=x@w.T+b
    expected=y-.3*(y@u)[:,None]*u
    actual=x@state['layers.2.ffn.3.weight'].T+state['layers.2.ffn.3.bias']
    assert torch.allclose(expected,actual,atol=1e-6,rtol=1e-5)
    for key in original:
        if key not in ['layers.2.ffn.3.weight','layers.2.ffn.3.bias']:
            assert torch.equal(state[key],original[key])
    state=apply(original,{'kind':'qk','layer':2,'head':1,'factor':.5},{})
    for part in ['qtrans','ktrans']:
        key=f'layers.2.{part}.weight'
        assert torch.equal(state[key][64:128],original[key][64:128]*.5)
        assert torch.equal(state[key][:64],original[key][:64])
        assert torch.equal(state[key][128:],original[key][128:])
    state=apply(original,{'kind':'neurons','label':'temporal','count':2,'factor':0.},diag)
    key='layers.2.ffn.3.weight'
    assert (state[key][:,[7,2]]==0).all()
    keep=[i for i in range(256) if i not in [7,2]]
    assert torch.equal(state[key][:,keep],original[key][:,keep])
    state=apply(original,{'kind':'gate_rows','rank':'mean','count':2,'factor':0.},diag)
    for suffix in ['weight','bias']:
        key=f'feature_gate.trans.{suffix}';keep=[i for i in range(158) if i not in [7,2]]
        assert (state[key][[7,2]]==0).all()
        assert torch.equal(state[key][keep],original[key][keep])
    for kind,edit in [('project',{'kind':'project','label':'temporal','mode':'error','alpha':0.}),
                      ('qk',{'kind':'qk','layer':2,'head':1,'factor':1.})]:
        state=apply(original,edit,diag)
        assert all(torch.equal(v,state[k]) for k,v in original.items()),kind
    assert all(torch.equal(v,original[k]) for k,v in before.items())
    print('PASS: projection formula, head/gate/neuron boundaries, no-op identity, source immutability')


if __name__=='__main__':main()
