"""Transfer reference weights; check width-256 outputs, input gradients and reload."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(__file__).resolve().parent/'.cache'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import json
import numpy as np
import tensorflow as tf
import torch
from model import MASTER
from reference_master import MASTER as TorchMASTER


def dense(dst, src):
    weights=[src.weight.detach().numpy().T]
    if src.bias is not None: weights.append(src.bias.detach().numpy())
    dst.set_weights(weights)


def block(dst, src):
    for name in ['q','k','v']: dense(getattr(dst,name),getattr(src,name+'trans'))
    for name in ['norm1','norm2']:
        layer=getattr(src,name)
        getattr(dst,name).set_weights([layer.weight.detach().numpy(),layer.bias.detach().numpy()])
    dense(dst.ffn.layers[0],src.ffn[0]); dense(dst.ffn.layers[2],src.ffn[3])


def main():
    torch.set_num_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    torch.manual_seed(0); tf.keras.utils.set_random_seed(0)
    source=TorchMASTER(158,256,4,2,.5,.5,158,221,5).eval()
    target=MASTER(256); target(tf.zeros([2,8,221]))
    dense(target.gate,source.feature_gate.trans)
    dense(target.projection,source.layers[0])
    block(target.temporal,source.layers[2]); block(target.stock,source.layers[3])
    dense(target.pool,source.layers[4].trans); dense(target.decoder,source.layers[5])
    x=np.random.default_rng(0).normal(size=(11,8,221)).astype('float32')
    tx=torch.tensor(x,requires_grad=True); fx=tf.Variable(x)
    pred=source(tx); loss=pred.square().mean(); loss.backward()
    with tf.GradientTape() as tape:
        actual=target(fx,training=False); tloss=tf.reduce_mean(actual**2)
    grad=tape.gradient(tloss,fx).numpy()
    np.testing.assert_allclose(actual.numpy(),pred.detach().numpy(),atol=2e-5,rtol=2e-4)
    np.testing.assert_allclose(grad,tx.grad.numpy(),atol=2e-5,rtol=2e-3)
    assert target.count_params()==775041
    out=Path(__file__).parent/'runs/verification';out.mkdir(parents=True,exist_ok=True)
    target.save_weights(out/'reload.weights.h5')
    restored=MASTER(256);restored(tf.zeros([2,8,221]));restored.load_weights(out/'reload.weights.h5')
    np.testing.assert_array_equal(restored(x,training=False).numpy(),actual.numpy())
    # On a fixed synthetic batch, verify that this architecture can reduce MSE.
    labels=tf.constant(np.random.default_rng(1).normal(size=11).astype('float32'))
    optimizer=tf.keras.optimizers.Adam(1e-4,epsilon=1e-8)
    initial=float(tf.reduce_mean((target(x,training=False)-labels)**2))
    for _ in range(12):
        with tf.GradientTape() as tape:
            fit_loss=tf.reduce_mean((target(x,training=False)-labels)**2)
        gradients=tape.gradient(fit_loss,target.trainable_variables)
        optimizer.apply_gradients(zip(gradients,target.trainable_variables))
    final=float(tf.reduce_mean((target(x,training=False)-labels)**2))
    assert final < initial, (initial,final)
    report={'passed':True,'parameters':target.count_params(),'synthetic_initial_mse':initial,'synthetic_final_mse':final,'prediction_max_abs_error':float(np.max(np.abs(actual.numpy()-pred.detach().numpy()))),'input_gradient_max_abs_error':float(np.max(np.abs(grad-tx.grad.numpy())))}
    (out/'report.json').write_text(json.dumps(report,indent=2));print(report)


if __name__=='__main__': main()
