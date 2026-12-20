import argparse
import csv
import json
import re
from pathlib import Path

from solution import MONEY, clean, load, write_answer


CURRENT = re.compile(r'\b(?:сейчас|теперь|сегодня)\s+(?:(?:по низу рынка|хочу|отдам|продам|готов отдать|цена|за)\W+){0,3}$')
PAST = re.compile(r'\b(?:продавал[аи]?|выставлял[аи]?|просил[аи]?|хотел[аи]?)\b')
REJECT = re.compile(r'дорого|не подходит|не устраивает|не соглас|не могу|не потян|не готов|не буду|скидк|доплат|залог')
MONEY_UNIT = re.compile(r'тыс|руб|₽|т\.?р|[ктр]$')


def review(row, previous):
    if row['vertical'] != 'Services' or previous != 'NONE':
        return previous
    messages = json.loads(row['payload'])
    texts = [clean(m['text']) for m in messages]
    offers = set()
    for msg, text in zip(messages, texts, strict=True):
        if msg['side'] or REJECT.search(text):
            continue
        for match in MONEY.finditer(text):
            if not MONEY_UNIT.search(match[0]):
                continue
            left, right = text[:match.start()], text[match.end():]
            revised = PAST.search(left) and CURRENT.search(left) and not right.strip(' .!\n')
            if revised:
                offers.add(msg['text'][match.start():match.end()])
    return offers.pop() if len(offers) == 1 else previous


def main():
    parser = argparse.ArgumentParser(description='Уточнение заявленной клиентом цены при выкупе после precision.py')
    parser.add_argument('--test', type=Path, default=Path('data/test.csv'))
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.base.resolve(), args.test.resolve()):
        raise ValueError('Укажите отдельный выходной файл')
    rows = load(args.test)
    with args.base.open(encoding='utf-8-sig', newline='') as f:
        source = list(csv.DictReader(f))
    previous = {r['chat_id']: r['target_price'] for r in source}
    if len(source) != len(rows) or set(previous) != {r['chat_id'] for r in rows}:
        raise ValueError('Проверьте идентификаторы диалогов')
    prices = [review(row, previous[row['chat_id']]) for row in rows]
    print('Изменений', sum(previous[row['chat_id']] != price for row, price in zip(rows, prices)))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_answer(args.output, rows, prices)


if __name__ == '__main__':
    main()
