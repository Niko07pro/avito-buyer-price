import argparse
import json
import re
from pathlib import Path

import numpy as np

from replay import metrics, refine
from solution import MONEY, adjust, choose, clean, dataset, fit, load, matches, number, write_answer


SETTINGS = {
    'Goods': (.55, .75, .35, .50),
    'Transport': (.60, .50, .55, .45),
    'Realty': (.70, .50, .50, .40),
    'Services': (.70, .60, .45, .45),
}


def context_score(category, text, left, right, prev, span, adjusted):
    local = left[-55:] + ' @ ' + right[:55]
    if re.search(r'(?:приедут|приезжают|другие будут) смотреть за\s*@|@\s*я .{0,38}купить сам|'
                 r'@\s*(?:в связи с чем|почему) такая|(?:откажусь|нет конечно|спасибо не надо).{0,35}за\s*@.{0,30}(?:поживу|снимать)|'
                 r'@\s*(?:у вас )?в профиле|что за \d+ и за\s*@|получить кредит\W*@|бюджет не позволяет.{0,12}@', local):
        return 0.
    if re.search(r'@\s*налич\w* и (?:ноут|телефон|машин)|уступите\s*@', local):
        if re.search(r'налич\w* и |скидк|сброс|уступите на', text):
            return 0.
    if re.search(r'^\W*(?:час|утра|вечера|дн[яе]|недел|минут|чел|метр|кв\b)', right):
        return adjusted
    if re.search(r'(?:как будто|ей цена|реально цена|его цена)\W*$', left):
        return adjusted
    if re.search(r'@\s*(?:это )?(?:прям )?(?:край|потолок)\b(?!\s*(?:будет|[?]))|'
                 r'(?:договориться|сойдетесь) на\s*@|(?:если )?по\s*@\s*меня устраивает|'
                 r'\bмакс\.?\s*\d+\s*[-–]\s*@|готов[ыа]? платить\s*@\s*за аренду', local):
        if number(span) >= 5 and not re.search(r'\b(?:высота|метр|срок|дней)\b', local):
            return max(adjusted, .72)
    if category == 'Realty' and re.search(r'готов[ыа]? платить', text) and re.search(r'итого\W*@', local):
        return .95
    if category == 'Realty' and re.search(r'торг на\s*@', local):
        return 0.
    if category == 'Realty':
        if re.search(r'оценива\w* (?:ваш\w* )?(?:авто|машин)', prev[-95:]):
            return 0.
        if re.search(r'вас (?:не )?интересует (?:квартир|студи|дом)', text) and re.search(r'цена\W*@', local):
            return 0.
    if category == 'Services':
        if re.search(r'какая ваша .*цен|крайняя цен|какой бюджет|сколько .*готовы (?:за)?платить', prev[-80:]):
            if re.fullmatch(r'\d+[.,]\d', text.strip()) or re.search(r'\bза\s*@', local):
                return max(adjusted, .65)
        if re.search(r'думал[аи]? (?:в )?ра[йеи]о?не\s*@|край (?:это )?@|@\s*не продам|'
                     r'\bза\s*@\s*предложили', local):
            return max(adjusted, .78)
        if re.search(r'(?:получается|выходит) за (?:\d+\W+){2,}@', local) and '?' in right:
            return 0.
        if re.search(r'(?:был[аи]? |делал[аи]? |запускал[аи]? ).{0,140}(?:запуск|реклам).{0,180}бюджет', text, re.S):
            return 0.
        if re.search(r'бюджет|сколько готовы (?:платить|заплатить)', prev[-90:]) and not left:
            if re.search(r'руб|₽|тыс|\bр\b', span) and not re.search(r'дорого|не готов', right):
                return max(adjusted, .78)
        if re.search(r'по цене планирую\s*@|вижу цену\s*@|записаться.{0,45}за\s*@', local):
            return max(adjusted, .68)
    return adjusted


def select(rows, data, cat, bert, roberta):
    result = []
    pos = 0
    for row in rows:
        category = row['vertical']
        neural, ratio, raw_weight, threshold = SETTINGS[category]
        messages = json.loads(row['payload'])
        texts = [clean(m['text']) for m in messages]
        offers = []
        shipping = set()
        for j, (msg, text) in enumerate(zip(messages, texts)):
            if msg['side']:
                continue
            for m in MONEY.finditer(text):
                prev = ' '.join(texts[max(0, j-2):j]).strip()
                net = (1 - ratio) * bert[pos] + ratio * roberta[pos]
                raw = (1 - neural) * cat[pos] + neural * net
                score = adjust(text, *m.span(), raw, category, prev)
                span = data[1][pos]
                if matches(r'^доставк[аиу]\b', text[m.end():].strip()):
                    shipping.add(number(span))
                if number(span) in shipping and matches(r'тоже самое|столько же', text):
                    score *= .25
                if row['vertical'] == 'Services' and not text[:m.start()].strip() and not text[m.end():].strip():
                    if matches(r'т[./]р|т\.р\.|тыс|₽', m[0]) and matches(r'цен[ау]\b', ' '.join(texts[:j])[-300:]):
                        score += .5 * (1-score)
                    if j+1 < len(texts) and not messages[j+1]['side'] and matches(r'^готов\b', texts[j+1]):
                        score += .55 * (1-score)
                score = raw_weight * raw + (1 - raw_weight) * score
                score = context_score(category, text, text[:m.start()].rstrip(),
                                      text[m.end():].lstrip(), prev, m[0], score)
                if score >= threshold and refine(row, span) != "NONE":
                    offers.append((score, span))
                pos += 1
        score, best = choose(offers, category)
        if category == 'Realty' and re.fullmatch(r'\d+', best):
            for value, span in offers:
                if value >= score - .15 and number(span) == number(best) and re.search(r'млн|миллион', span.lower()):
                    best = span
                    break
        result.append(best)
    assert pos == len(cat) == len(bert) == len(roberta) == len(data[1])
    return result


def read_folds(folder, data, nrows, suffix):
    fold = np.full(nrows, -1)
    oof = np.full((3, len(data[0][0])), np.nan)
    val, test = [], []
    for k in range(3):
        with np.load(folder / f'fold_{k+1}.npz{suffix}', allow_pickle=False) as bert, \
                np.load(folder / f'roberta_{k+1}.npz{suffix}', allow_pickle=False) as roberta:
            ix, held = bert['ix'], bert['held']
            expected = np.flatnonzero(np.isin(data[0][0], held))
            if np.any(fold[held] != -1) or not np.array_equal(ix, expected):
                raise ValueError('Нарушена нумерация диалогов или кандидатов')
            if not all(np.array_equal(bert[key], roberta[key]) for key in ('ix', 'held')):
                raise ValueError('Разбиения моделей различаются')
            if not np.allclose(bert['cat'], roberta['cat']):
                raise ValueError('Прогнозы CatBoost на разбиениях различаются')
            fold[held] = k
            oof[:, ix] = np.stack([bert['cat'], bert['neural'], roberta['neural']])
            val.append(np.stack([bert['val'], roberta['val']]))
            test.append(np.stack([bert['test'], roberta['test']]))
    if (fold < 0).any():
        raise ValueError('Пропущена часть обучающих диалогов')
    for scores, (idx, _, _) in zip([oof, np.stack(val), np.stack(test)], data, strict=True):
        if scores.shape[-1] != len(idx) or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
            raise ValueError('Некорректные вероятности')
    return fold, oof, np.mean(val, axis=0), np.mean(test, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--folds', type=Path, default=Path('folds'))
    parser.add_argument('--output', type=Path, default=Path('answer.csv'))
    parser.add_argument('--copies', action='store_true')
    args = parser.parse_args()
    suffix = '.copy.csv' if args.copies else '.csv'
    train, val, test = [load(args.data / (name + suffix)) for name in ('train', 'val', 'test')]
    print('Извлечение кандидатов', flush=True)
    data = [dataset(rows) for rows in (train, val, test)]
    fold, oof, v, t = read_folds(args.folds, data, len(train), '.work' if args.copies else '')
    if len(set((row['chat_id'], k) for row, k in zip(train, fold))) != len(set(row['chat_id'] for row in train)):
        raise ValueError('Диалог встречается в нескольких разбиениях')
    cat_val, cat_test = [], []
    for k in range(3):
        print('CatBoost', k + 1, flush=True)
        model = fit(train, data[0], k)
        cat_val.append(model.predict_proba(data[1][2])[:, 1])
        cat_test.append(model.predict_proba(data[2][2])[:, 1])
    train_pred = select(train, data[0], *oof)
    val_pred = select(val, data[1], np.mean(cat_val, axis=0), *v)
    test_pred = select(test, data[2], np.mean(cat_test, axis=0), *t)
    report = {
        'oof': metrics(train, train_pred),
        'val': metrics(val, val_pred),
        'folds': [metrics(train, train_pred, fold == k) for k in range(3)]
    }
    if len(set(row['chat_id'] for row in test)) != len(test):
        raise ValueError('Повторяющиеся идентификаторы в test')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_answer(args.output, test, test_pred)
    summary = json.dumps(report, ensure_ascii=False, indent=2)
    args.output.with_suffix('.metrics.json').write_text(summary, encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
