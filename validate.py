import argparse
from pathlib import Path

import numpy as np

from solution import dataset, evaluate, fit, load, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('.'))
    args = parser.parse_args()
    rows = load(args.data / 'train.csv')
    data = dataset(rows)
    index, spans, features = data
    scores = np.zeros(len(index))
    for fold in range(3):
        held_out = index % 3 == fold
        training = (index[~held_out],
                    [s for s, test in zip(spans, held_out) if not test],
                    features[~held_out])
        model = fit(rows, training, fold)
        scores[held_out] = model.predict_proba(features[held_out])[:, 1]
    evaluate(rows, predict(rows, data, scores))


if __name__ == '__main__':
    main()
