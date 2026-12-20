import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from ensemble import read_folds, select
from replay import metrics
from solution import MONEY, clean, dataset, fit, load, number, write_answer


EXTRA = re.compile(
    r'(?<!\d)(?:\d+[.,]\d{3} +\d{3}|\d{1,3} {2,}\d{3}|\d{2,3} 00(?= *[₽р])|'
    r'\d+ *(?:м[ие]ли{1,2}он(?:а|ов)?|ти[сc]{1,2}[ия]?ч|ты[чщ]|тсч)\b)'
    r'(?: *(?:рублей|рубля|руб|₽|р)(?!\w))?', re.I)
MONTH = re.compile(r'^ */ *(?:месяц|мес)\b')
DEAL = re.compile(
    r'(?:предлага\w*|выкуп|готов\w*|хочу|предложить|куплю|отдадите|заберу|за|есть|возьму)\W*@|'
    r'@\W*(?:предлагаю|могу предложить|заберу|возьму|расс?м[ао]три|готов\w* (?:забрать|купить))')


def repair(row, prediction):
    messages = json.loads(row['payload'])
    texts = [clean(msg['text']) for msg in messages]
    category = row['vertical']
    offers = []
    rejected = []
    exchange = set()
    for msg, text in zip(messages, texts):
        if not msg['side']:
            for hit in MONEY.finditer(text):
                if re.search(r'(?:ваш|мо|наш)\w+ доплат\w+\W*$', text[:hit.start()]):
                    exchange.add(number(hit[0]))
    for j, (msg, text) in enumerate(zip(messages, texts)):
        if msg['side']:
            continue
        prev = texts[j-1] if j and messages[j-1]['side'] else ''
        original = msg['text']
        for hit in EXTRA.finditer(text):
            left, right = text[:hit.start()].rstrip(), text[hit.end():].lstrip()
            raw = original[hit.start():hit.end()]
            if prediction != 'NONE' and prediction not in raw:
                continue
            if re.search(r'дорого|доплат|покупал|предлагали|дешевле|у других|нашел объявление', text):
                continue
            if re.search(r'\b(?:пр[оа]даете|стоило|купил[аи]?|отдали|предлагали) за$', left):
                continue
            if DEAL.search(left[-35:] + ' @ ' + right[:40]) and not re.search(r'купил[аи]?|брал[аи]?|продал[аи]?|взял[аи]?', right[:20]):
                offers.append((raw, 'spelling'))
        for hit in MONEY.finditer(text):
            raw = original[hit.start():hit.end()]
            left, right = text[:hit.start()].rstrip(), text[hit.end():].lstrip()
            if prediction == raw:
                local = left[-55:] + ' @ ' + right[:55]
                unrelated = re.search(
                    r'на авито.{0,18}за\s*@\s*(?:отдают|продают|стоят)|'
                    r'за\s*@\s*(?:како[йяе]|что входит|в чем разница)|'
                    r'(?:другой|другие|кто|кто-то|которые|и)\s+(?:за)?хочет\s*@|'
                    r'\b(?:случайно|разве) не \w+\s*@\s*\?', local)
                trade = number(raw) in exchange and not re.search(
                    r'заберу|отдадите|куплю|могу предложить|готов (?:купить|приехать)', local)
                rejected.append(bool(unrelated or trade))
            if category == 'Realty' and prediction in ('NONE', raw):
                suffix = MONTH.match(text[hit.end():])
                if suffix and re.search(r'наш[её]л|объявлени[еи]|платил|зарплат|доход', text):
                    continue
                if suffix and (prediction == raw or re.search(r'\bза$|рассмотр\w* (?:вариант|цену)$', left)):
                    full = original[hit.start():hit.end()+suffix.end()]
                    offers.append((full, 'monthly'))
            if prediction != 'NONE' or not number(raw):
                continue
            if re.search(r'доплат|комисси|скидк[ауи]|доставк[аиу] (?:стоит|выйдет)|первый взнос', left[-40:]):
                continue
            if re.search(r'(?:скин(?:уть|ете|ешь)|уступить|уступите|подвинетесь|сбросить|сбросите|снизить|снизите) (?:цену )?до$', left):
                offers.append((raw, 'reduce_to'))
            if category == 'Services' and re.search(r'бюджет|на какую сумму|сколько готовы (?:за)?платить', prev[-80:]):
                if re.fullmatch(r'(?:ну\s+)?тысяч[иу]?\s+\d+', text.strip()) or re.search(r'у меня(?: просто)?$', left) and re.match(r'^есть\b', right):
                    offers.append((raw, 'budget'))
                if re.search(r'(?:для начала|могу предложить|максимум|пока|готовы платить)\s*$', left) and re.match(r'^по\b', right):
                    offers.append((raw, 'budget'))
            if re.match(r'^(?:это )?(?:норма|нормально|приемлемо|еще куда б[ы]? не шло)\W*$', right):
                if not re.search(r'размер|рост|кг|час|заказов|штук|\b(?:после|в|к|на|до|с)\s+\d{1,2}\b', text) and number(raw) >= 10:
                    offers.append((raw, 'acceptable'))
            if re.search(r'\bза$', left) and re.match(r'^(?:в деньги )?(?:прошу |можете |готовы )?рассмотр', right):
                offers.append((raw, 'consider'))
            if re.search(r'(?:поставить|поставьте|ставьте|сделайте|поставите)\s*$', left) and re.match(r'^\W*(?:я )?(?:сразу )?(?:закажу|оплачу|куплю|заберу)', right):
                offers.append((raw, 'order'))

    if len(set(offers)) == 1:
        return offers[0]
    if rejected and all(rejected):
        return 'NONE', 'other_context'
    return prediction, ''


def apply_rules(rows, predictions):
    return [repair(row, price)[0] for row, price in zip(rows, predictions, strict=True)]


def predict_final(rows, data, *probabilities):
    return apply_rules(rows, select(rows, data, *probabilities))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--base', type=Path)
    parser.add_argument('--folds', type=Path, default=Path('folds'))
    parser.add_argument('--output', type=Path, default=Path('answer.csv'))
    parser.add_argument('--copies', action='store_true')
    args = parser.parse_args()
    suffix = '.copy.csv' if args.copies else '.csv'
    if args.base is not None:
        test = load(args.data / ('test.copy.csv' if args.copies else 'test.csv'))
        if args.base.resolve() == args.output.resolve():
            raise ValueError('Укажите отдельный выходной файл')
        with args.base.open(encoding='utf-8-sig', newline='') as src:
            reader = csv.DictReader(src)
            if reader.fieldnames != ['chat_id', 'target_price']:
                raise ValueError('Неверные названия колонок')
            pairs = [(r['chat_id'], r['target_price']) for r in reader]
        answers = dict(pairs)
        if len(pairs) != len(test) or set(answers) != {r['chat_id'] for r in test}:
            raise ValueError('Идентификаторы должны совпадать с test')
        before = [answers[r['chat_id']] for r in test]
        after = apply_rules(test, before)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        write_answer(args.output, test, after)
        print('Изменено ответов', sum(a != b for a, b in zip(before, after)))
        return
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
    train_pred = predict_final(train, data[0], *oof)
    val_pred = predict_final(val, data[1], np.mean(cat_val, axis=0), *v)
    test_pred = predict_final(test, data[2], np.mean(cat_test, axis=0), *t)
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
