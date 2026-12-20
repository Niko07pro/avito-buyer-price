import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
MASKS = re.compile(r'<[^<>]{1,60}>|\\u[0-9a-fA-F]{4}')
CURRENCY = r'(?:руб(?:лей|ля|ль|лю|ли)?|рубл[яей]+|р|₽|рэ|доллар(?:ов|а)?|\$|евро|€)'
SCALE = (r'(?:тысяч(?:и|у|а)?|тыщ[аиу]?|тысч?|т|к|k|т[ыи]с[яа]ч[иу]?|млн|миллион(?:а|ов)?|'
         r'милион(?:а|ов)?|лям(?:а|ов)?|мил|мл|м|мульт(?:а|ов)?|кк|ка|ть|тиш|ток|тысч|лур)')
NUM_WORD = (r'(?:один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|'
            r'двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|'
            r'девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|'
            r'девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|'
            r'сотен|тысяч[аиу]?|тыщ[аиу]?|миллион(?:а|ов)?|лям(?:а|ов)?|полтора|полмиллиона|'
            r'сотку|десятку|полтинник|косарь|тр[её]хсот|пятисот|двухсот|пятерку|пятёрку)')
NUM = r'\d{1,4}(?:[ \xa0\u202f]\d{3}){1,3}(?!\d)|\d+(?:[.,’\x27]\d+){0,3}'
SIMPLE_MONEY = re.compile(
    rf'(?<!\d)(?:{NUM})(?:\s*(?:т[./] *р\.?|млн\. *руб\.|\.?т\.р\.?|{SCALE}(?:\.?\s*{CURRENCY})?|{CURRENCY})(?![а-яёa-z]))?'
    rf'|\b{NUM_WORD}\b(?: +{NUM_WORD}\b){{0,6}}(?: +{CURRENCY}(?!\w))?', re.I)
RANGE = r'(?:[-–—/]|до|или)'
BUDGET = r'бюдж|бюжд|расс?чит|расс?чет|располага|улож|вписа|предел|потолок|макс|не более|не больше|крайн|последн|на руках|по карман|потян|могу позвол|больше нет|всего есть|лимит'
OFFER = r'заб[ие]р|забрат|купл|купить|отда|отдо|отд[аеё]т|прода[дтшм]|сойдем|возьм|готов|договор|предл[оа]|уступ|рассмотр|дава[йт]|соглас|устро|отпуст|заб[еэ]ру|выкуп|заберу|отпра|интересно|забира|беру|сделае|получится|пойдет|вариант|налич|запла|оплачу|дам\b|дадите'
NO = r'нет|не[та]\b|мало|отказ|не (?:интерес|отда|прода|готов|смог|могу|устро|хочу|получит)|неа\b|смешно|низк|дешев|миним|крайн|торг|последн|ниже|больше|сами|ищите|удачи'
UNIT = (r'^(?:час|мин|дн|ден|недел|месяц|год|лет|сут|чел|гост|взросл|реб|эт|комн|штук|шт|'
        r'куб|соток|кв|км|мм|см|гб|gb|кг|тон|раз|метр|сант|л\.с|янв|фев|мар|апр|ма[яй]|ию[нл]|авг|'
        r'сен|окт|ноя|дек|числ|спал|мест|ноч|[xх*%:/²]|[чглм]\b)')
CONTEXT = [
    BUDGET, OFFER, r'\bза\b', r'\bдо\b', r'\bпо\b', r'\bна\b', r'\bв\b', r'\bс\b',
    r'отда|отдо|прода[дтшм]|уступ', r'заб|куп|возьм|беру', r'предл[оа]|давай|готов|могу|могли|дам\b',
    r'торг|скид|скин|сбро|сниж|сбив|дешев|подвин', r'достав|пересыл|отправ', r'обмен|меня[ют]|доплат|бартер',
    r'дорог|много|жалко|не стоит|купил|брал|продал|объявлен|у вас|у других|стоят|стоит',
    r'стоим|цен|сумм|ден[ье]|оплат|налич|рассроч', r'хоч|хотел|дума|нуж|ищу|интересу',
    r'сколько|поч[её]м|какая|какой|подскаж|уточн', r'можно|может|возмож|если|хотя бы',
    r'сегодня|сразу|завтра|сейчас|приед|приеду|подъед|прие[хд]', r'здрав|добры|привет|доброго',
    r'\?', r'\d', r'площад|размер|длина|ширин|высот|пробег|ремонт|машин|телефон|айфон|iphone'
]
CONTEXT = [re.compile(x) for x in CONTEXT]


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if 'target' not in rows[0] and len(set(r['chat_id'] for r in rows)) != len(rows):
        raise ValueError(f'Некорректные идентификаторы в {path}')
    return rows


def clean(text):
    return MASKS.sub(lambda m: ' ' * len(m[0]), text).lower().replace('ё', 'е')


def number(span):
    parts = re.findall(r'\d+', span)
    if not parts:
        return 0
    if len(parts) == 2 and len(parts[1]) < 3:
        return float('.'.join(parts))
    return float(''.join(parts)[:12])


def matches(pattern, value):
    return int(bool(re.search(pattern, value)))




INTENT = re.compile(
    r'(?:могу|можем|готов\w*|хотел\w*|хочу|можно|дава[йт]\w*|прошу|сможете|если|хотя бы|отдам|'
    r'заберу|куплю|взять|беру|возьму|реально|предл[оа]\w*|выкуп\w*|договор\w*|уступ\w*|'
    r'рассмотр\w*|сможем|соглас\w*|сойдемся|продам|купите|примете|отда\w*|заплачу|дам|даю)\b')
LIMIT = re.compile(
    r'бюджет(?!н)|бюждет|расс?чит[ыа]|располага|улож|вписа|пределах|потолок|максим|макс\b|'
    r'не более|не больше|не выше|не ниже|не меньше|край(?:няя|ний)?\b|на руках|по карман|потян|'
    r'позволить|больше нет|всего есть|лимит|в район|в райн|ближе к|цена моя|мо[яи] цен|'
    r'цену вижу|хочу за|на сумму|дешевле .{0,12}не (?:продам|отдам)|денег есть|наличн\w* есть')
REJECT = re.compile(
    r'(?:^|\W)(?:не (?:готов|потян|осил|дам|заберу|буду|могу|куплю|стоит|возьму)|дорог|'
    r'много|уже (?:взял|наш[её]л)|брал[аи]? |было |была |раньше|уехал|покупал|предоплат|'
    r'доплат|комисси|переплат|перв(?:ый|оначальн\w+) взнос|скидк|сброс|скин|снизить на|'
    r'доставк\w* (?:стоит|выходит|обойдется)|продавал|купил|в объявлен|написано|оценка|'
    r'вышло|итого|выходит|получается|правильно (?:ли|я|понял)|уточнить|все верно)')
ITEM = re.compile(
    r'(?:модель|размер|памят|пробег|высот|ширин|длин|площад|метраж|метр|квадрат|вес|сколько лет|'
    r'возраст|диаметр|время|срок|двигател|видеокарт|iphone|айфон|самсунг|samsung|xiaomi|'
    r'rtx|gtx|ryzen|redmi|psp|ваз|бмв|мазда|киа|сери[ия]|год[ау]?\b|суток|взрослы|детей|'
    r'ноябр|декабр|апрел|март[ае]|феврал|завтра в|после \d|до обеда)')
ASK = re.compile(
    r'како\w* (?:у вас )?(?:бюдж|цен|сумм)|сколько (?:вы )?(?:хот|готов|предл|даете|рассчит)|'
    r'ваш[аиу]? (?:цен|предл|сумм)|за сколько|почем|предлагайте|бюджет|какую сумму|'
    r'сколько дадите|како\w* (?:у вас )?предлож|по цене|ваш вариант|^цен[ау]\W*$')
MILLIONS = r'(?:млн|миллион(?:а|ов)?|лям(?:а|ов)?|мил|мл|м)'
COMPOUND = (
    rf'(?:\d{{1,2}} *{MILLIONS}|миллион|лям) *\d{{1,3}}(?!\d)(?: *(?:тысяч[иу]?|тыс|т|к)(?![а-я]))?'
    rf'|тысяч[иу]? +\d{{1,3}}(?!\d)')
MONEY = re.compile(rf'(?<!\w)(?:{COMPOUND})|{SIMPLE_MONEY.pattern}', re.I)


def magnitude(span):
    raw = number(span)
    multiplier = re.search(MILLIONS, span)
    if multiplier:
        a, b = number(span[:multiplier.start()]) or 1, number(span[multiplier.end():])
        return (a + (b / 1000 if b else 0)) * 1e6
    if re.search(r'[ткk]', span) and raw < 1000:
        return raw * 1000
    return raw


def cues(l, r, span, prev, reply, v):
    near = l[-30:] + ' @ ' + r[:30]
    prefix = l[-25:]
    tail = r[:25]
    context = l[-65:] + ' @ ' + r[:65]
    explicit = matches(r'руб|₽|тыс|млн|мил|тр|лям|[крт]$', span)
    for pattern in (INTENT, LIMIT, REJECT, ITEM):
        yield from [bool(pattern.search(x)) for x in (prefix, tail, context, prev, reply)]
    yield from [
        explicit, bool(ASK.search(prev)), bool(ASK.search(reply)),
        matches(r'(?:бюджет|за|до|хочу|край|предлагаю|могу дать|готов|хотел|есть|сумму|дам|'
                r'на руках|отдам|уложиться|рассчитывал|наличными|цена|за все|стоимость)\W*$', l),
        matches(r'(?:могу|хотел|готов|сделать|отдам|куплю|можно|продам|возьму|заберу|уступите|'
                r'примете|выкупите|договоримся|можете|давайте|хотя бы|даю)\w*.{0,12}\bза\W*$', l),
        matches(r'^\W*(?:готов|отда|прода|уступ|забер|договор|предл|даю|дам|налич|возьм|'
                r'беру|можем|могу|сделае|устро|рассмотр|возмож|интерес|смож|выкуп|не как|никак)', r),
        matches(r'\b(?:у меня|у нас|в наличии|есть|деньги|финансы|за все|наличк|больше|дума[лю])', prefix),
        matches(r'\b(?:есть|только|хотя бы|если|сейчас|сегодня|было бы|пишите|надум|по рукам|прие[хд])', near),
        matches(r'^\W*(?:дорог|не готов|не дам|не потян|не буду|не заберу|не возьму|не хочу|это много|'
                r'доставк|покупал|купил|стоят|стоит|взял|продавал|брал|продал|нашел|берут)', r),
        matches(r'(?:доплат|пробег|оценк|покупал|купил|скин|скидк|сброс|доставк|продавал|платил|брал)\w*.{0,8}$', l),
        matches(r'(?:сколько|уточн|стои[тм]|считат|обойдется|прайс|правильно|получается|это цена)', context),
        matches(r'^\W*(?:за|в|на) (?:кв|шту|мес|сут|час|день|метр|чел|единиц|работ|все|всё)', r),
        matches(r'\d\s*(?:[xх*:/]|на)\s*[@]|@\s*(?:[xх*:/]|на)\s*\d', near),
        matches(r'^(?:\W*(?:здравствуй\w*|добр\w* (?:вечер|утро|день)|привет|доброе утро))?\W*$', l),
        matches(r'^\W*$', r), matches(r'\bза\s*\d+[\s.,\d]*[-–—]\s*$', l),
        matches(r'\b(?:за|до|по)\W*$', l) and v >= 100,
        matches(r'\b(?:не ниже|не меньше|дешевле|меньше|минимум|не отдам|не продам|отдам|выкуп|купите|возьмете)', context),
        matches(r'предложили|предлагают|нашел|уже|в другом месте|другие|могу найти|варианты', context),
        matches(r'заявка|анкете|подробности|услугу (?:от|до)', l),
        matches(r'м²|метр|кв\.?|пробег|состояние|память|сколько штук|размер|год|ширина|высота', prev[-50:]),
        matches(r'скуп|выкуп|оценк|сколько хот|предложить|дорого|дешево|бюджет|стоимост|сумм', reply),
        matches(r'\bнет\b|откаж|не интерес|не получ|дешев|мало|не (?:могу|смогу|отдам)', reply[:60]),
        matches(r'\d{3,}|тыс|млн|руб|₽', reply), matches(r'\d{3,}|тыс|млн|руб|₽', prev),
        matches(r'\d+\s*(?:р|руб|₽|тыс|[кKт])\b', prev), matches(r'\d+\s*(?:р|руб|₽|тыс|[кKт])\b', reply),
    ]


def extract(row):
    messages = json.loads(row['payload'])
    texts = [clean(m['text']) for m in messages]
    sides = [m['side'] for m in messages]
    candidates = [(i, m) for i, t in enumerate(texts) if not sides[i] for m in MONEY.finditer(t)]
    if not candidates:
        return
    values = [number(m[0]) for i, m in candidates]
    amounts = [magnitude(m[0]) for i, m in candidates]
    counts = Counter(i for i, m in candidates)
    buyer = ' '.join(x for x, s in zip(texts, sides) if not s)
    seller = ' '.join(x for x, s in zip(texts, sides) if s)
    for j, (i, m) in enumerate(candidates):
        span = messages[i]['text'][m.start():m.end()]
        v = values[j]
        digits = re.sub(r'\D', '', m[0])
        suffix = re.sub(r'[\d.,\s]', '', m[0])
        text = texts[i]
        left, right = text[:m.start()], text[m.end():]
        l, r = left.rstrip(), right.lstrip()
        prev = ' '.join(texts[max(0, i-2):i]).strip()
        reply = ' '.join(texts[i+1:i+3]).strip()
        before = ' '.join(x for x, s in zip(texts[:i], sides[:i]) if s)
        after = ' '.join(x for x, s in zip(texts[i+1:], sides[i+1:]) if s)
        features = [
            *(row['vertical'] == name for name in VERTICALS),
            v, len(digits), len(digits) - len(digits.rstrip('0')), v % 5 == 0, v % 10 == 0,
            1950 <= v <= 2030, digits.startswith('0'), len(m[0]), len(suffix), bool(digits and suffix),
            'р' in suffix or '₽' in suffix, 'м' in suffix, 'т' in suffix, 'к' in suffix,
            suffix in ('м', 'т', 'к'), '.' in m[0], ',' in m[0], ' ' in m[0], v % 1 != 0,
            len(candidates), j, len(candidates)-1-j, counts[i], v == max(values), v == min(values),
            v > max(values[:j], default=-1), v >= max(values[j+1:], default=-1), values.count(v),
            i, len(texts), len(texts)-i, len(buyer), len(seller), len(prev), len(reply),
            i > 0 and sides[i-1], i+1 < len(sides) and sides[i+1], len(l), len(r), len(text.strip()),
            len(re.findall(r'\w+', l)), len(re.findall(r'\w+', r)),
            bool(left and not left[-1].isspace()), bool(right and not right[0].isspace()),
            r[:1].isalpha(), l[-1:].isalpha(), r.startswith('?'), l.endswith('?'),
            matches(r'\bза\W*$', l), matches(r'\bдо\W*$', l), matches(r'\b[вкс]\W*$', l),
            matches(r'\b(?:от|на|по)\W*$', l), matches(UNIT, r), matches(r'[хx*:/]$', l),
            matches(rf'\d[\s\w.,]{{0,7}}{RANGE}\s*$', l), matches(rf'^{RANGE}\s*\d', r),
            matches(r'\d\D{0,6}$', l), matches(r'^\D{0,6}\d', r),
            m[0] in before, m[0] in after, matches(NO, reply), matches(NO, after),
            matches(BUDGET, prev), matches(r'сколько|ваш[аиу]? (?:цен|предл)|предла|почем|торг', prev),
            matches(r'забира|давай|хорошо|приезжа|соглас|ок\b|готов|устроит', reply),
            matches(r'доплат|обмен', seller), matches(r'доплат|обмен', buyer),
            matches(r'торг|скид|скин|крайн|последн', buyer), matches(BUDGET, buyer),
            matches(r'торг|цен|миним|крайн|последн|скид|уступ', seller),
            matches(r'\d', reply), matches(r'\d', prev), matches(r'\d', seller),
        ]
        amount = amounts[j]
        features.extend([amount, amount == max(amounts), amount > max(amounts[:j], default=-1),
                         amount >= max(amounts[j+1:], default=-1), amounts.count(amount)])
        features.extend(cues(l, r, m[0], prev, reply, v))
        for context in (l[-36:], r[:36], prev[-75:], reply[:75]):
            features.extend(bool(p.search(context)) for p in CONTEXT)
        yield span, features


def dataset(rows):
    index, spans, features = [], [], []
    for i, row in enumerate(rows):
        for span, f in extract(row):
            index.append(i)
            spans.append(span)
            features.append(f)
    return np.array(index), spans, np.asarray(features, dtype=np.float32)


def fit(rows, data, seed):
    index, spans, X = data
    y = [rows[i]['target'] == s for i, s in zip(index, spans)]
    model = CatBoostClassifier(iterations=450, learning_rate=0.075, depth=6, l2_leaf_reg=3,
                               random_seed=seed, verbose=False, allow_writing_files=False, thread_count=6)
    return model.fit(X, np.array(y, dtype=int))


def evaluate(rows, predictions):
    scores = []
    for name in VERTICALS:
        pairs = [(r['target'], p) for r, p in zip(rows, predictions) if r['vertical'] == name]
        t = sum(a != 'NONE' for a, b in pairs)
        p = sum(b != 'NONE' for a, b in pairs)
        c = sum(a == b != 'NONE' for a, b in pairs)
        scores.append(2*c/(p+t) if p+t else 0)
        print(f'{name:10} P={p:4} T={t:4} C={c:4} F1={scores[-1]:.5f}')
    print(f'Macro F1 = {np.mean(scores):.5f}')


DIRECT = re.compile(
    r'(?:\b(?:могу|можем|готов[ыа]?|хотел[аи]? бы|хотел[аи]? за|хочу|давайте|куплю|беру|заберу|возьму|'
    r'отдам|выкупите|примете|предлагаю|предложить|предложил|заплачу|дам|даю|арендовать|взять|договорились|договоримся на|сделать за|готовы на)'
    r'(?:\s+(?:бы|его|вас|у|купить|дать|отдать|забрать|предложить|взять|арендовать|снять|за|на|по|в)){0,4}\W*@'
    r'|\bза\s*@\W*(?:(?:вы|не|сегодня|его|я|бы|мне|можем|сможем|сами|готовы|сейчас)\s+){0,3}'
    r'(?:могу купить|было бы интересно|отда|прода[дтшм]|уступ|забер|договор|возьм|вариант|рассмотр|дади|куп|сделае|сда[дт]|сним)'
    r'|(?:забрать|отдать|купить|беру|куплю|забрал|взял|готов взять|предлагаю|заберу|заказать|снять|арендовать|отдам)[^.!?\d@]{0,20}\bза\s*@'
    r'|@\W*(?:даю|дам\b|заберу|договоримся|готов купить|готов забрать|куплю|беру\b|могу дать|отдам если|по рукам|возьму))')
BUDGET_CUE = re.compile(
    r'(?:бюджет(?!н)|бюждет|расс?читыва|располага|уложи|в пределах|н[ер] более|не больше|'
    r'максимум|позволить себе|на руках|цену вижу|вижу цену|наскреб|у (?:меня|нас) налич|всего на руках|моя цена|крайн[яи]|'
    r'в район|в райн|на сумму|край это|ближе к)[^\d@]{0,20}@'
    r'|@\W*(?:это |мой |наш |сейчас )?(?:макс|бюджет|на руках|предел для|потолок|у меня на руках|могу позволить|не больше)'
    r'|у (?:нас|меня)\s*@\s*есть')
EXCLUDE = re.compile(
    r'\b(?:доплат[ауыеой]+|скидк[уаи]|скидочк[уаи]|сбросите|скинете|снизить|скинуть|'
    r'пробег|предоплат[ауыеой]+|комиссия|рассрочку|оценка|покупал[аи]?|купил[аи]?|'
    r'доставк[ауи]|доставка стоит|доставку|нашел|нашли|нашла|торг на|скидку процентов|написано|указано|стояла|продавал[аи]?|стоил[аои]?|цена была|брал[аи]?)'
    r'\s*(?:(?:на|за|по|от|в|максимум|до|в размере|буквально)\s*){0,3}@'
    r'|@\W*(?:не готов|не дам|не заберу|не возьму|не потян|не куплю|не буду|'
    r'дорог|это много|это дорого|агентск|скидк|на доставку|доставк[аиу]\b|доплат|покупал|продавал|'
    r'нашли\b|нашла\b|купил[аи]?\b(?! бы)|брал[аи]?\b(?! бы)|берут\b|нашел уже|стоят\b|комисси|предоплат)'
    r'|@\W*уступите на |@\W*(?:км|гектар|соток|кв\.? ?м|квадратов|кг\b|метров|сантиметр|'
    r'м[²2]|гб\b|gb\b|см\b|штук|человек|пачек|листов|заготовок|в[её]чера|утра|роз\b|досок|павильон|средства|запас хода|в наличии|какой размер|я здесь|комнат|часа\b|год[ау]?\b|лет\b|дней\b|'
    r'январ|февра|март[ае]|апрел|ию[лн]я|август|сентябр|октябр|ноябр|декабр)'
    r'|(?:пачек|скидку процентов в|nokia|gtx|rtx|ryzen|iphone|айфон|ваз|после|класс|площадь|метраж|размер)\W*@')
UPPER = re.compile(r'\b(?:за|до|бюджет|пределах|районе|предлагаю|готов)\W*\d[\d., ]{0,10}\w{0,3}\s*[-–—]\s*@')


def adjust(text, start, end, prob, vertical, prev):
    left, right = text[:start].rstrip(), text[end:].lstrip()
    span = text[start:end]
    local = left[-52:] + ' @ ' + right[:48]
    numeric = number(span)
    money = matches(r'руб|₽|тыс|мил|млн|лям|тр|[крт]$', span)
    if matches(r'что (?:именно )?входит|стоимость доставки|запас хода', local) and not BUDGET_CUE.search(local):
        return prob * .25
    if matches(r'доставк.{0,14}не (?:более|больше)\W*$|авито оценка[^,\n]{0,20}$|в объявлении стоит цена\W*$', left):
        return prob * .18
    if matches(r'(?:бери за|в районе|сделал[аи]? за)\W*@', local) and matches(r'итого|смет[аеуы]|стоимость|материал|монтаж|бери за|зависит от', text):
        return prob * .5
    if matches(r'^\W*(?:но|а)\s+(?:могу|готов|отдам)\b', right) and matches(r'хотел|просил|думал', left):
        return prob * .25
    if matches(r'не готов|не буду|не потян|не мож[еу]|не могу', left[-18:]) and prob < .4:
        return prob
    if matches(r'@\W*(?:так(?:их|ой|ие)|средств|листовок|макет|шарик)|(?:бери|ищите|купи|делала) за [^@]{0,10}@', local):
        return prob * .35
    if matches(r'какой день|по времени|который час|во сколько|на какое число|\d+:\d+', prev[-55:]) and numeric <= 31 and not money:
        return prob * .3
    if matches(r'\bза\W*$', left) and matches(r'^купил[аи]? бы|^взял[аи]? бы', right):
        return .72 + .28 * prob
    if EXCLUDE.search(local) or matches(r'^\W*(?:\d+\W*)?я правильно (?:все )?понял', right):
        return prob * .18
    if matches(r'^\W*[-–—]\s*\d', right):
        return prob * .35
    if matches(r'\d\s*(?:[xх*:/]|на)\s*[@]|@\s*(?:[xх*:/]|на)\s*\d', local) and not money:
        return prob * .6
    if matches(UNIT, right) and not money and not re.search(r'^\W*(?:за|по)\b', right):
        return prob
    if matches(r'потол(?:ок|ки)|площадь|метраж|высот', prev[-45:]) and not money and not DIRECT.search(local):
        return prob * .35
    if DIRECT.search(local) and (money or prob > .12 or numeric >= 100 or
                                 (numeric and re.search(r'\bза\W*@', local))):
        prob += .55 * (1 - prob)
    if BUDGET_CUE.search(local) and (money or prob > .08 or numeric >= 5):
        prob += .7 * (1 - prob)
    if UPPER.search(local) and (money or prob > .08) and not ITEM.search(local):
        prob += .51 * (1 - prob)
    if matches(r'\bдо\W*$', left) and money and numeric and not ITEM.search(local):
        prob += .56 * (1 - prob)
    if matches(r'@\W*(?:ни вам|не вам|и по рукам)|(?:ни вам.{0,8}ни мне|ошибся.{0,10}хотел)\W*@', local):
        prob += .84 * (1 - prob)
    if matches(r'за\W*@\W*(?:могу купить|сдела[еий]|сда[тд]|арендова)|(?:арендовать|снять|сдать|аренд[ауы])[^@]{0,17}\b(?:по|за) @', local):
        prob += .55 * (1 - prob)
    if vertical == 'Services':
        if matches(r'^(?:[\d.,]+) *(?:т|мл)$', span) and matches(r'груз|газел|вес|объем|перевез|банка|литр|тонн', text):
            return prob * .25
        if matches(r'^(?:\W*если |при )?(?:здавать|сдавать)', left) or matches(r'оплатить.{0,30}через', left):
            return prob * .25
        if matches(r'предложили за\s*@|за\s*@\s*предложили', local) and prob >= .13:
            prob += .4 * (1 - prob)
        if matches(r'\b(?:примете|отдам|хотел|выкупите) за\W*$', left) or matches(r'^\W*(?:сделаете|поедете|даю)\b', right):
            prob += .5 * (1 - prob)
        if matches(r'^(?:можно|за)\W*$', left) and not right.strip('?!,. ') and numeric >= 10:
            prob += .32 * (1 - prob)
        if matches(r'цен[ау]\W*$|ваш[аиу]? цен|сколько хотите|бюджет', prev[-48:]) and not left and not right and numeric and (money or prob > .4 or numeric % 1):
            prob += .57 * (1 - prob)
        if matches(r'\bза\s*$', left) and numeric >= 1000 and prob >= .10 and not REJECT.search(local) and not matches(r'что входит|в процедуру|в объявлен|смотреть|стоит|кто|уже|предложили|входит|мы делали|стоимость|\.руб', local):
            prob += .43 * (1 - prob)
        if not right.strip('?!,. ') and not left and (money or numeric >= 10) and ASK.search(prev):
            prob += .22 * (1 - prob)
        if matches(r'^\W*(?:если .{0,12}пишите|торг уместен|не меньше|минимум|не продам|не отдам)', right):
            prob += .4 * (1 - prob)
    return prob


def comparable(amount, anchor):
    if not amount or not anchor:
        return amount
    while amount < anchor / 50:
        amount *= 1000
    return amount


def choose(offers, vertical):
    best = max(offers, default=(0., 'NONE'), key=lambda item: item[0])
    if len(offers) < 2:
        return best
    score, span = best
    tolerance = .1 if vertical == 'Services' else .27
    anchor = max((magnitude(s.lower()) for p, s in offers if p >= max(.5, score - tolerance)), default=0)
    if not anchor:
        return best
    value = comparable(magnitude(span.lower()), anchor)
    for p, s in offers:
        amount = comparable(magnitude(s.lower()), anchor)
        if p >= max(.5, score - tolerance) and value < amount <= 1.55 * value:
            span, value = s, amount
    return score, span


def rerank(rows, data, scores):
    result = []
    pos = 0
    for row in rows:
        messages = json.loads(row['payload'])
        texts = [clean(m['text']) for m in messages]
        offers = []
        shipping = set()
        for j, (msg, text) in enumerate(zip(messages, texts)):
            if msg['side']:
                continue
            for m in MONEY.finditer(text):
                prev = ' '.join(texts[max(0, j-2):j]).strip()
                score = adjust(text, *m.span(), scores[pos], row['vertical'], prev)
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
                offers.append((score, span))
                pos += 1
        result.append(choose(offers, row['vertical']))
    assert pos == len(scores)
    return result


THRESHOLDS = {'Goods': .45, 'Transport': .40, 'Realty': .45, 'Services': .50}


def predict(rows, data, scores):
    results = rerank(rows, data, scores)
    return [span if p >= THRESHOLDS[row['vertical']] else 'NONE'
            for row, (p, span) in zip(rows, results, strict=True)]


def write_answer(path, rows, predictions):
    output = list(zip((row['chat_id'] for row in rows), predictions, strict=True))
    for row, (chat_id, price) in zip(rows, output):
        if not chat_id or not price or price.strip() != price:
            raise ValueError(f'Некорректная строка {chat_id}')
        if price != 'NONE' and not any(not m['side'] and price in m['text']
                                       for m in json.loads(row['payload'])):
            raise ValueError(f'Цена отсутствует у покупателя {chat_id}')
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['chat_id', 'target_price'])
        writer.writerows(output)
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        if next(reader) != ['chat_id', 'target_price'] or list(map(tuple, reader)) != output:
            raise ValueError('Ошибка проверки CSV после записи')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=Path('answer.csv'))
    parser.add_argument('--copies', action='store_true')
    args = parser.parse_args()
    suffix = '.copy.csv' if args.copies else '.csv'
    paths = [args.data / (name + suffix) for name in ('train', 'val', 'test')]
    if args.output.resolve() in {path.resolve() for path in paths}:
        parser.error('Выходной файл совпадает с исходным')
    train, val, test = map(load, paths)
    print('Извлечение признаков', flush=True)
    training, validation, testing = map(dataset, (train, val, test))
    val_scores, test_scores = [], []
    for seed in range(3):
        print(f'Обучение модели {seed + 1} из 3', flush=True)
        model = fit(train, training, seed)
        val_scores.append(model.predict_proba(validation[2])[:, 1])
        test_scores.append(model.predict_proba(testing[2])[:, 1])
    evaluate(val, predict(val, validation, np.mean(val_scores, axis=0)))
    predictions = predict(test, testing, np.mean(test_scores, axis=0))
    write_answer(args.output, test, predictions)
    print(f'{args.output}  {len(predictions)} строк')


if __name__ == '__main__':
    main()
