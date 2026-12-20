import argparse
import json
import re
from pathlib import Path

import numpy as np

from solution import MONEY, VERTICALS, clean, dataset, fit, load, predict, rerank, write_answer


def metrics(rows, predictions, mask=None):
    if mask is None:
        mask = np.ones(len(rows), dtype=bool)
    result = {}
    for category in VERTICALS:
        pairs = [(r["target"], p) for r, p, keep in zip(rows, predictions, mask, strict=True)
                 if keep and r["vertical"] == category]
        correct = sum(t == p != "NONE" for t, p in pairs)
        denom = sum((t != "NONE") + (p != "NONE") for t, p in pairs)
        result[category] = 2 * correct / denom if denom else 0.
    result["macro"] = float(np.mean(list(result.values())))
    return result


def refine(row, predicted):
    if predicted == 'NONE':
        return predicted
    discard = []
    for msg in json.loads(row['payload']):
        if msg['side'] or predicted not in msg['text']:
            continue
        text = clean(msg['text'])
        for m in MONEY.finditer(text):
            if msg['text'][m.start():m.end()] != predicted:
                continue
            left, right = text[:m.start()].rstrip(), text[m.end():].lstrip()
            before = re.search(
                r'(?:залог|комисси[яю]|доплат[ауыеой]+|скидк[уаи]|поднять цену|оценил|'
                r'ценю (?:ее|его)|предоплат[ау]|скинуть|скинете|сбросить|снизить цену|'
                r'скидочк[ау]|первый взнос|прие[дз]\w* смотреть|продана|купил[аи]?)'
                r'(?: (?:за|на|можно|в размере|в|еще|её|его|будет|по)){0,3}\W*$', left)
            after = re.search(
                r'^\W*(?:не осил|не потян|не интересн[оа][,. ]+спасибо|могу добавить|'
                r'(?:я )?сам(?:остоятельно)? (?:сделаю|куплю)|буду продавать|продам сам|выставлять буду|'
                r'я бы продал|продал бы|скидк|доплат|за (?:оба|все|пару) или)', right)
            discard.append(bool(before or after))
    return 'NONE' if discard and all(discard) else predicted


FINAL_WEIGHTS = {'Goods': .5, 'Transport': .6, 'Realty': .7, 'Services': .5}
FINAL_THRESHOLDS = {'Goods': .45, 'Transport': .45, 'Realty': .45, 'Services': .50}


def select_prices(rows, data, cat_scores, neural_scores):
    index, spans = data[:2]
    weights = np.array([FINAL_WEIGHTS[rows[i]["vertical"]] for i in index])
    mixed = (1-weights) * cat_scores + weights * neural_scores
    primary = rerank(rows, data, mixed)
    secondary = [(0., "NONE")] * len(rows)
    for i, span, score in zip(index, spans, .1 * cat_scores + .9 * neural_scores, strict=True):
        if score > secondary[i][0]:
            secondary[i] = (score, span)
    predictions = []
    for row, (score, span), (other, second) in zip(rows, primary, secondary, strict=True):
        category = row["vertical"]
        accept = score >= FINAL_THRESHOLDS[category]
        if category == 'Services' and span == second and other >= .60:
            accept = True
        predictions.append(refine(row, span) if accept else 'NONE')
    return predictions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--folds", type=Path, default=Path("."))
    parser.add_argument("--copies", action="store_true")
    args = parser.parse_args()
    suffix = ".copy.csv" if args.copies else ".csv"
    tr, va, te = [load(args.data / (part + suffix)) for part in ("train", "val", "test")]
    a, b, c = map(dataset, (tr, va, te))
    fold_id = np.full(len(tr), -1)
    oof_cat, oof_bert = np.full((2, len(a[0])), np.nan)
    val_parts, test_parts = [], []
    cat_v, cat_t = [], []
    for k in range(3):
        with np.load(args.folds / f"fold_{k+1}.npz", allow_pickle=False) as f:
            ix, held = f["ix"], f["held"]
            if np.any(fold_id[held] != -1) or not np.array_equal(ix, np.flatnonzero(np.isin(a[0], held))):
                raise ValueError("Разбиения не соответствуют обучающей выборке")
            fold_id[held] = k
            oof_cat[ix] = f["cat"]
            oof_bert[ix] = f["neural"]
            val_parts.append(f["val"])
            test_parts.append(f["test"])
        model = fit(tr, a, k)
        cat_v.append(model.predict_proba(b[2])[:, 1])
        cat_t.append(model.predict_proba(c[2])[:, 1])
    if (fold_id < 0).any() or any(not np.isfinite(x).all() for x in (oof_cat, oof_bert, val_parts, test_parts)):
        raise ValueError("В прогнозах есть пропуски")
    cat_val, cat_test = np.mean(cat_v, axis=0), np.mean(cat_t, axis=0)
    base_test = predict(te, c, cat_test)
    train_pred = select_prices(tr, a, oof_cat, oof_bert)
    val_pred = select_prices(va, b, cat_val, np.mean(val_parts, axis=0))
    test_pred = select_prices(te, c, cat_test, np.mean(test_parts, axis=0))
    result = {
        "weights": FINAL_WEIGHTS,
        "thresholds": FINAL_THRESHOLDS,
        "oof": metrics(tr, train_pred),
        "val": metrics(va, val_pred),
        "folds": [metrics(tr, train_pred, fold_id == k) for k in range(3)],
        "changed_vs_cat": sum(x != y for x, y in zip(test_pred, base_test, strict=True))
    }
    write_answer(Path.cwd() / "answer_optimized.csv", te, test_pred)
    with (Path.cwd() / "metrics_optimized.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
