"""Content isolation and deterministic stratified IMDb ordering."""
import hashlib
from pathlib import Path

import numpy as np


def digest_texts(text):
    return [hashlib.sha256(value.encode('utf-8')).digest() for value in text.to_pylist()]


def isolated_training_pool(train_texts, train_labels, test_texts):
    train = digest_texts(train_texts)
    test = digest_texts(test_texts)
    test_hashes = set(test)
    groups = {}
    for index, fingerprint in enumerate(train):
        groups.setdefault(fingerprint, []).append(index)
    shared = test_hashes.intersection(groups)
    eligible = []
    leaked_rows = conflicting_rows = duplicate_train_rows = 0
    for fingerprint, indices in groups.items():
        if fingerprint in shared:
            leaked_rows += len(indices)
        elif len(set(train_labels[indices])) != 1:
            conflicting_rows += len(indices)
        else:
            eligible.append(indices[0])
            duplicate_train_rows += len(indices) - 1
    rows = np.array(eligible, dtype=np.int64)
    details = {'match': 'exact UTF-8 SHA-256', 'train_rows': len(train), 'test_rows': len(test),
               'train_unique_strings': len(groups), 'test_unique_strings': len(test_hashes),
               'shared_unique_strings': len(shared), 'excluded_cross_partition_train_rows': leaked_rows,
               'excluded_conflicting_label_train_rows': conflicting_rows,
               'excluded_same_label_duplicate_train_rows': duplicate_train_rows,
               'retained_train_rows': len(rows),
               'retained_label_counts': np.bincount(train_labels[rows], minlength=2).tolist()}
    return rows, np.array(train, dtype='V32'), np.array(test, dtype='V32'), details


def ordered_indices(labels, seed, pool=None):
    rng = np.random.default_rng(seed)
    if pool is None:
        pool = np.arange(len(labels))
    classes = [rng.permutation(pool[labels[pool] == label]) for label in (0, 1)]
    count = min(map(len, classes))
    return np.column_stack([indices[:count] for indices in classes]).ravel()


def fingerprint(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()
