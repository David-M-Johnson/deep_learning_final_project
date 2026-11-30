"""NumPy port of verified_reproduction data/split/metric helpers; see README."""
import hashlib
import json
import numpy as np
import pandas as pd

SPLITS = {'train': ('2008-01-01', '2020-03-31'),
          'valid': ('2020-04-01', '2020-06-30'),
          'test': ('2020-07-01', '2022-12-31')}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def daily_groups(dataset, split, limit=0, purge=True):
    index = dataset.get_index()
    if not isinstance(index, pd.MultiIndex) or not {'datetime', 'instrument'} <= set(index.names):
        raise ValueError('Expected MultiIndex with datetime and instrument')
    if not index.is_unique:
        raise ValueError('Duplicate date/instrument rows')
    dates = pd.DatetimeIndex(index.get_level_values('datetime'))
    start, end = map(pd.Timestamp, SPLITS[split])
    # Released samplers include historical context rows before split start.
    # Retain that history in the sampler, but never train/score those rows.
    in_split = (dates >= start) & (dates <= end)
    unique = dates[in_split].unique().sort_values()
    # Conservative: discard last 5 observed dates before next split, ensuring
    # five-trading-observation forward labels cannot enter the next segment.
    dropped = unique[-5:] if purge and split != 'test' else unique[:0]
    keep = unique[:-5] if len(dropped) else unique
    if limit:
        keep = keep[:limit]
    if not len(keep):
        raise ValueError(f'No dates left in {split}')
    groups = [(date, np.flatnonzero(dates == date)) for date in keep]
    return index, groups, {'actual_start': str(dates.min()), 'actual_end': str(dates.max()),
                           'rows': len(index), 'context_or_outside_rows_excluded': int((~in_split).sum()),
                           'scored_start': str(keep[0]), 'scored_end': str(keep[-1]),
                           'rows_used': sum(len(p) for _, p in groups), 'dates_used': len(groups),
                           'boundary_dates_removed': [str(x) for x in dropped]}


def get_batch(dataset, positions):
    a = np.asarray(dataset[positions], dtype=np.float32)
    if a.shape != (len(positions), 8, 222):
        raise ValueError(f'Expected [N,8,222], got {a.shape}')
    x, y = a[:, :, :-1].copy(), a[:, -1, -1].copy()
    if not np.isfinite(x).all(): raise ValueError('Nonfinite input')
    return x, y


def training_batch(x, y):
    finite = np.isfinite(y)
    x, y = x[finite], y[finite]
    order = np.argsort(y, kind='stable')
    trim = int(.025 * len(y))
    order = order[trim:-trim] if trim else order
    keep = np.sort(order)
    x, y = x[keep], y[keep]
    if len(y) < 2 or y.std(ddof=1) == 0: raise ValueError('Invalid labels')
    return x, (y-y.mean())/y.std(ddof=1)


def score_frame(frame):
    rows = []
    for date, g in frame.groupby('datetime', sort=True):
        valid = g[['prediction', 'label']].replace([np.inf, -np.inf], np.nan).dropna()
        good = len(valid) >= 2 and valid.prediction.nunique() > 1 and valid.label.nunique() > 1
        rows.append({'datetime': date, 'n_scored': len(valid),
                     'IC': valid.prediction.corr(valid.label) if good else np.nan,
                     'RankIC': valid.prediction.corr(valid.label, method='spearman') if good else np.nan})
    daily = pd.DataFrame(rows)
    metrics = {'dates': len(daily), 'undefined_dates': int(daily.IC.isna().sum())}
    for col in ['IC', 'RankIC']:
        values = daily[col].dropna()
        metrics[col] = float(values.mean()) if len(values) else None
        std = float(values.std(ddof=0)) if len(values) else 0
        metrics[col + 'IR'] = float(values.mean() / std) if std > 0 else None
    return daily, metrics


def evaluate(model, dataset, index, groups):
    frames = []
    for _, positions in groups:
        x, y = get_batch(dataset, positions)
        pred = model(x, training=False).numpy()
        if not np.isfinite(pred).all(): raise ValueError('Nonfinite predictions')
        frame = index[positions].to_frame(index=False)
        frame['prediction'], frame['label'] = pred, y
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    daily, metrics = score_frame(frame)
    return frame, daily, metrics
