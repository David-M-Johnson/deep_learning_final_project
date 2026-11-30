"""One-seed dense MASTER proof of concept; no test-set tuning."""
import argparse
import json
import os
from pathlib import Path
import pickle
import shutil
import time
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(__file__).resolve().parent/'.cache'))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import tensorflow as tf
from model import MASTER
from data import daily_groups, get_batch, training_batch, evaluate, digest, write_json

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, default=ROOT.parent/'milestone_work/data/opensource')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--max-dates', type=int, default=0)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    if not a.output.resolve().is_relative_to(ROOT): p.error('Outputs must stay inside master_tensorflow')
    if a.epochs < 1: p.error('epochs must be positive')
    a.output.mkdir(parents=True, exist_ok=False)
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    datasets, manifests = {}, {}
    for split in ['train', 'valid']:
        path = a.data_dir/f'csi300_dl_{split}.pkl'
        with path.open('rb') as f: ds = pickle.load(f)
        index, groups, info = daily_groups(ds, split, a.max_dates)
        datasets[split] = ds, index, groups
        manifests[split] = {**info, 'sha256':digest(path), 'path':str(path)}
    model = MASTER(a.width)
    model(tf.zeros([2, 8, 221]))
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5, epsilon=1e-8)
    optimizer.build(model.trainable_variables)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    write_json(a.output/'config.json', {**vars(a), 'parameters':model.count_params(),
        'tensorflow':tf.__version__, 'threshold':.95, 'learning_rate':1e-5,
        'sources':{p.name:digest(p) for p in [ROOT/'model.py', ROOT/'data.py', ROOT/'train.py']}})
    write_json(a.output/'data_manifest.json', manifests)
    snapshot=a.output/'source'; snapshot.mkdir()
    for name in ['model.py','data.py','train.py','requirements.txt']:
        shutil.copy2(ROOT/name,snapshot/name)

    @tf.function(input_signature=[tf.TensorSpec([None,8,221],tf.float32), tf.TensorSpec([None],tf.float32)])
    def update(x, y):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(model(x, training=True)-y))
        gradients = tape.gradient(loss, model.trainable_variables)
        tf.debugging.assert_all_finite(loss, 'Nonfinite loss')
        for gradient in gradients: tf.debugging.assert_all_finite(gradient, 'Nonfinite gradient')
        optimizer.apply_gradients(zip([tf.clip_by_value(g,-3.,3.) for g in gradients], model.trainable_variables))
        return loss

    history, best = [], -float('inf')
    started = time.perf_counter()
    for epoch in range(1, a.epochs+1):
        write_json(a.output/'status.json', {'state':'training', 'epoch':epoch})
        losses=[]; ds, _, groups=datasets['train']
        for step, j in enumerate(rng.permutation(len(groups))):
            losses.append(float(update(*training_batch(*get_batch(ds, groups[j][1])))))
            if step % 250 == 0:
                print(json.dumps({'epoch':epoch,'step':step,'mean_train_mse':float(np.mean(losses))}),flush=True)
        frame, daily, metrics = evaluate(model, *datasets['valid'])
        row={'epoch':epoch,'train_mse':float(np.mean(losses)), 'validation':metrics, 'elapsed_seconds':time.perf_counter()-started}
        history.append(row); write_json(a.output/'history.json',history)
        checkpoint.write(str(a.output/'latest'))
        frame.to_csv(a.output/'valid_predictions.csv',index=False)
        daily.to_csv(a.output/'valid_daily_metrics.csv',index=False)
        if metrics['IC'] is not None and metrics['IC'] > best:
            best=metrics['IC']; checkpoint.write(str(a.output/'best_validation'))
        print(json.dumps(row),flush=True)
        if row['train_mse'] <= .95: break
    checkpoint.write(str(a.output/'selected'))
    write_json(a.output/'status.json',{'state':'complete','epochs':epoch,'smoke_only':bool(a.max_dates), 'stopping_reason':'threshold' if row['train_mse']<=.95 else 'epoch_budget'})


if __name__ == '__main__': main()
