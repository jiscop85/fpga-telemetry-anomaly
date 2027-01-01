"""Bit-exact integer reference of the RTL: quantisation, features, tree walk."""
import numpy as np
import pandas as pd

N_FEATURES = 24
FEATURE_BITS = 10
OFFSET = 512  # centre of the relative (difference of logarithms) features
LEAF_SHIFT = 10  # leaf values are stored as round(value * 2**LEAF_SHIFT)


def lg(x):
    """8*log2 approximation: exponent and the three bits below the leading one."""
    if x == 0:
        return 0
    msb = x.bit_length() - 1
    return ((msb + 1) << 3) | (((x << 3) >> msb) & 7)


def features(values, gaps, channel, sampling):
    """values: signed 24-bit samples; gaps: seconds since the previous sample."""
    n = total = biggest = total2 = biggest2 = flat = run = best_run = 0
    zrun = best_zrun = turns = max_gap = 0
    low = high = previous = diff = sign = 0
    for v, gap in zip(values, gaps):
        v, gap = int(v), int(gap)
        zrun = zrun + 1 if v == 0 else 0
        best_zrun = max(best_zrun, zrun)
        if n == 0:
            low = high = v
        else:
            low, high = min(low, v), max(high, v)
            d = v - previous
            total += abs(d)
            biggest = max(biggest, abs(d))
            max_gap = max(max_gap, gap)
            run = run + 1 if abs(d) <= 1 else 0
            flat += abs(d) <= 1
            best_run = max(best_run, run)
            if n > 1:
                total2 += abs(d - diff)
                biggest2 = max(biggest2, abs(d - diff))
            if d:
                turns += sign != 0 and (d > 0) != (sign > 0)
                sign = 1 if d > 0 else -1
            diff = d
        previous = v
        n += 1
    f = [channel, sampling, lg(n), lg(high - low), lg(total), lg(biggest),
         lg(total2), lg(biggest2), lg(flat), lg(best_run), lg(best_zrun),
         lg(turns), lg(max_gap), lg(abs(high)), lg(abs(low))]
    pairs = [(f[5], f[3]), (f[4], f[3] + f[2]), (f[6], f[4]), (f[7], f[5]),
             (f[8], f[2]), (f[9], f[2]), (f[11], f[2]), (f[10], f[2]),
             (f[5] + f[2], f[4])]
    return f + [min(max(a - b + OFFSET, 0), 1023) for a, b in pairs]


def quantise(samples, train_segments):
    """Per-segment integer streams. The scale of a channel comes from training."""
    train = samples[samples.segment.isin(train_segments)]
    scale = (2**22) / train.groupby("channel")["value"].apply(lambda v: v.abs().max())
    channels = {c: i for i, c in enumerate(sorted(samples.channel.unique()))}
    out = {}
    for segment, part in samples.groupby("segment", sort=True):
        part = part.sort_values("timestamp")
        channel = part.channel.iloc[0]
        values = np.clip(np.rint(part.value.to_numpy() * scale[channel]),
                         -2**23, 2**23 - 1).astype(np.int64)
        seconds = part.timestamp.diff().dt.total_seconds().fillna(0).to_numpy()
        gaps = np.clip(np.rint(seconds), 0, 2**16 - 1).astype(np.int64)
        out[segment] = (values, gaps, channels[channel], int(part.sampling.iloc[0]))
    return out


def feature_table(streams):
    return pd.DataFrame.from_dict(
        {k: features(*v) for k, v in streams.items()}, orient="index")


def export_trees(model, depth):
    """Complete binary trees: node words (feature, threshold) and leaf values."""
    nodes, leaves = [], []
    for estimator in model.estimators_[:, 0]:
        tree = estimator.tree_
        level = [0]
        for _ in range(depth):
            following = []
            for node in level:
                if tree.children_left[node] < 0:  # early leaf: pad downwards
                    nodes.append((0, 1023))
                    following += [node, node]
                else:
                    nodes.append((int(tree.feature[node]),
                                  int(np.floor(tree.threshold[node]))))
                    following += [tree.children_left[node], tree.children_right[node]]
            level = following
        leaves += [int(round(model.learning_rate * tree.value[n, 0, 0]
                             * 2**LEAF_SHIFT)) for n in level]
    prior = model.init_.class_prior_[1]
    base = int(round(np.log(prior / (1 - prior)) * 2**LEAF_SHIFT))
    return nodes, leaves, base


def predict(x, nodes, leaves, base, depth):
    inner, outer = 2**depth - 1, 2**depth
    score = base
    for t in range(len(leaves) // outer):
        i = 0
        for _ in range(depth):
            feature, threshold = nodes[t * inner + i]
            i = 2 * i + 1 + (x[feature] > threshold)
        score += leaves[t * outer + i - inner]
    return score
