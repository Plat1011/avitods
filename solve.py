import csv
import json
import math
import re
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import lightgbm as lgb
import numpy as np
from llama_cpp import Llama, LlamaGrammar
from scipy.sparse import hstack
from scipy.special import expit, logit
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


UNICODE_ESCAPE = r"\\u[0-9A-Fa-f]{4}"
CHAT_TAG = r"<[A-Z_]+(?:-#\d+)?>"
TOKEN = re.compile(rf"{CHAT_TAG}|{UNICODE_ESCAPE}|\d+|[^\W\d_]+|\s+|.", re.S)
CHAT_MARKUP = re.compile(rf"<[^>]*>|{UNICODE_ESCAPE}")
WORD = re.compile(r"\d+|[а-яёa-z]+|[^\w\s]", re.I)
THOUSANDS_GROUP = r"[ \xa0]\d{3}(?!\d)"
NUMBER = re.compile(rf"\d+(?:[.,]\d+|{THOUSANDS_GROUP})*")
AMOUNT = rf"\d+(?:[.,’']\d+|{THOUSANDS_GROUP})*"
MILLION = r"(?:миллион(?:а|ов)?|лям(?:а|ов)?|млн|мил|м)"
THOUSAND = r"(?:тыс(?:яч(?:а|и|у|ей)?)?|тыщ(?:а|и|у)?|тыр|тр|[ткk])"
RUBLE = r"(?:руб(?:л(?:ей|ь|я|и))?|[рp₽])"
SPACE = r"[ \xa0]*"
MONEY_END = rf"(?:{SPACE}(?:{MILLION}|{THOUSAND}))?(?:\.?{SPACE}{RUBLE})?(?!\w)"
WORDED_END = re.compile(MONEY_END, re.I)
FULL_AMOUNT = re.compile(rf"(?<!\w){AMOUNT}(?:{SPACE}{MILLION}\.?{SPACE}{AMOUNT})?{MONEY_END}", re.I)
FEE_NAMES = "доставка|за доставку|стоимость доставки|скидка|скидку|доплата|доплату|доплатой"
FEE_LINKS = "стоит|стоила|обойдется|выйдет|составит|будет|в размере|за|в|на"
FEE_BEFORE = re.compile(rf"\b(?:{FEE_NAMES})(?:\s+(?:{FEE_LINKS}))?\s*[:=—-]?\s*$", re.I)
FEE_AFTER = re.compile(r"^\s+(?:за доставку|скидки|доплаты)\b", re.I)
DECIMAL = r"\d+(?:[.,]\d+)?"
RANGE = re.compile(rf"({DECIMAL})\s*[-–—]\s*({DECIMAL})(\D*)")
LOG_TWO = math.log10(2)
THRESHOLD = 0.4
TREE_WEIGHT = {"Goods": 0.5, "Transport": 0.5, "Realty": 0.65, "Services": 0.8}
MODEL = Path(__file__).parent / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
VOTE = 0.5
LETTERS = "ABCDEF"
TASK = (
    "Ты размечаешь переговоры на Авито. Определи максимальную цену, которую покупатель сам предложил "
    "за товар или услугу либо обозначил как свой бюджет. В диапазоне бери верхнюю границу. "
    "Предложение засчитывается даже при отказе. Цену продавца, размер скидки, цену доставки, "
    "доплату за обмен, время, количество и характеристики товара пропускай. Если покупатель лишь "
    "спросил, сколько стоит, выбери A. В ответе напиши одну букву варианта."
)


def read_split(name):
    with open(name + ".csv", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["payload"] = json.loads(row["payload"])
    return rows


def token_key(token):
    if token.isdecimal():
        return "#"
    if token.isspace():
        return " "
    return token.lower()


def price_patterns(rows):
    prices = {row["target"] for row in rows} - {"NONE"}
    patterns = {tuple(map(token_key, TOKEN.findall(price))) for price in prices}
    numeric_forms = {p for p in patterns if p[0] == p[-1] == "#" and set(p) <= {"#", ".", ",", " "}}
    suffixes = {p[1:] for p in patterns if p[0] == "#" and "#" not in p[1:]}
    patterns.update(form + ending for form in numeric_forms for ending in suffixes)
    number_words = (
        "один два две три четыре пять шесть семь восемь девять десять двадцать тридцать сорок "
        "пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста "
        "пятьсот шестьсот семьсот восемьсот девятьсот"
    ).split()
    patterns.update((word,) for word in number_words)
    patterns.update((word, " ", unit) for word in number_words for unit in ("тысяч", "тысячи", "миллиона", "миллионов", "сотен"))
    scaled = [p for p in patterns if p[-1] in {"тысяч", "тысячи", "тыс", "миллиона", "млн"}]
    patterns.update(p + (" ", unit) for p in scaled for unit in ("руб", "рублей", "₽"))
    prefixes = {pattern[:i] for pattern in patterns for i in range(1, len(pattern) + 1)}
    return patterns, prefixes


def candidate_ends(message, patterns, prefixes):
    tokens = list(TOKEN.finditer(message))
    keys = [token_key(t[0]) for t in tokens]
    for i, token in enumerate(tokens):
        j = i + 1
        pattern = (keys[i],)
        ends = []
        while pattern in prefixes:
            if pattern in patterns:
                ends.append(tokens[j - 1].end())
            if j == len(keys):
                break
            pattern += (keys[j],)
            j += 1
        if not ends:
            continue
        if FEE_BEFORE.search(message[:token.start()]) or FEE_AFTER.match(message[ends[-1]:]):
            continue
        yield token.start(), ends


def words(text):
    return ["#" if word.isdecimal() else word[:6].lower() for word in WORD.findall(text)]


def magnitude(number):
    parts = re.findall(r"\d+", number)
    if len(parts) == 2 and len(parts[-1]) != 3:
        value = float(".".join(parts))
    else:
        value = float("".join(parts))
    return math.log10(max(value, 0.001))


def compare_amounts(number, index, amounts):
    value = magnitude(number)
    differences = defaultdict(list)
    for turn, seller, other in amounts:
        if turn == index:
            continue
        delta = other - value
        delta -= 3 * round(delta / 3)
        side = "seller" if seller else "buyer"
        when = "later" if turn > index else "earlier"
        differences[side + "_" + when].append(delta)
    result = {"magnitude": value}
    for key, values in differences.items():
        result[key + "_closest"] = min(values, key=abs)
        result[key + "_higher"] = any(0.001 < x < LOG_TWO for x in values)
        result[key + "_lower"] = any(-LOG_TWO < x < -0.001 for x in values)
    return result


def context_features(label, sequence):
    result = {label + ":" + word: 1 for word in sequence}
    for size in (1, 2, 3):
        result[label + str(size)] = " ".join(sequence[:size])
    return result


def message_features(vertical, messages, index):
    text = messages[index]
    result = {
        "vertical": vertical, "first": index == 0, "last": index == len(messages) - 1,
        "message_length": np.log1p(len(text)), "turn": np.log1p(index),
        "position": index / len(messages), "chat_length": np.log1p(len(messages)),
    }
    result.update(("message:" + word, 1) for word in words(text))
    previous = messages[index - 1][-220:] if index else ""
    reply = messages[index + 1][:220] if index + 1 < len(messages) else ""
    result.update(context_features("previous", words(previous)))
    result.update(context_features("reply", words(reply)))
    return result


def span_features(text, price, start, end, longest, left):
    right = words(text[end:end + 100])
    before = left[-1] if left else "^"
    after = right[0] if right else "$"
    digits = re.findall(r"\d+", price)
    shape = re.sub(r"\d+", "#", price.lower())
    extension = text[end:longest].lower()
    result = {
        "shape": shape, "extension": extension,
        "group_lengths": str([len(d) for d in digits]), "first_digit": digits[0][:1] if digits else "",
        "ends_in_zero": bool(digits and digits[-1].endswith("0")),
        "whole_message": not left and not right, "longest": end == longest,
        "left": before, "right": after, "neighbors": before + "|" + after,
        "suffix_context": shape + "|" + after, "shape_extension": shape + "|" + extension,
        "left_char": text[start - 1:start], "right_char": text[end:end + 1],
        "offset": start / len(text), "amount_length": len(price),
        "left_length": len(left), "right_length": len(right),
        "digit_count": sum(map(len, digits)), "remaining": len(extension),
        "next_to_number": before == "#" or after == "#",
    }
    result.update(context_features("after", right[:8]))
    return result


def examples(rows, grammar, spans):
    for i, row in enumerate(rows):
        messages = [m["text"] for m in row["payload"]]
        amounts = [(turn, m["side"], magnitude(number))
                   for turn, m in enumerate(row["payload"])
                   for number in NUMBER.findall(CHAT_MARKUP.sub("|", m["text"]))]
        for index, message in enumerate(row["payload"]):
            if message["side"]:
                continue
            text = message["text"]
            groups = list(candidate_ends(text, *grammar))
            if not groups:
                continue
            shared = message_features(row["vertical"], messages, index)
            comparisons = {}
            for start, ends in groups:
                left = words(text[max(0, start - 100):start])
                context = shared | context_features("before", left[-8:][::-1])
                for end in ends:
                    price = text[start:end]
                    fields = span_features(text, price, start, end, ends[-1], left)
                    match = NUMBER.search(price)
                    if match:
                        number = match[0]
                        if number not in comparisons:
                            comparisons[number] = compare_amounts(number, index, amounts)
                        fields.update(comparisons[number])
                    spans.append((i, index, start, end, price))
                    yield context | fields


def dialogue_texts(rows, seller):
    for row in rows:
        text = " | ".join(m["text"] for m in row["payload"] if m["side"] == seller)
        text = re.sub(r"\d+", "#", CHAT_MARKUP.sub(" ", text))
        yield re.sub(r"\s+", " ", text).strip()


def offer_evidence(train, rows, train_chats):
    train_parts, prediction_parts = [], []
    for seller in (False, True):
        train_text = list(dialogue_texts(train, seller))
        prediction_text = list(dialogue_texts(rows, seller))
        for analyzer, ngrams in (("char", (2, 5)), ("word", (1, 2))):
            vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, min_df=3,
                                         max_features=60000, sublinear_tf=True, dtype=np.float32)
            train_parts.append(vectorizer.fit_transform(train_text))
            prediction_parts.append(vectorizer.transform(prediction_text))
    has_offer = np.array([row["target"] != "NONE" for row in train])
    model = LogisticRegression(C=8, max_iter=400)
    model.fit(hstack(train_parts, format="csr")[train_chats], has_offer[train_chats])
    probability = model.predict_proba(hstack(prediction_parts, format="csr"))[:, 1]
    by_vertical = defaultdict(list)
    for i in train_chats:
        by_vertical[train[i]["vertical"]].append(has_offer[i])
    candidate_chat_prior = {vertical: np.mean(labels) for vertical, labels in by_vertical.items()}
    return logit(np.clip(probability, 0.005, 0.995)) - logit([candidate_chat_prior[row["vertical"]] for row in rows])


class Offer(NamedTuple):
    price: str
    turn: int
    start: int
    end: int
    log_odds: float


def shortlist(offers):
    choices = []
    for offer in sorted(offers, key=lambda x: -x.log_odds):
        if any(offer.price == c.price or
               (offer.turn == c.turn and offer.start < c.end and c.start < offer.end) for c in choices):
            continue
        choices.append(offer)
        if len(choices) == len(LETTERS) - 1:
            break
    return choices


def prompt(messages, choices, markup):
    nearby = {i for c in choices for i in range(c.turn - 2, c.turn + 3)}
    lines = []
    for i, message in enumerate(messages):
        if i not in nearby:
            continue
        text = message["text"]
        text = re.sub(r"\s+", " ", markup.sub(" ", text)).strip()
        if text:
            role = "Продавец" if message["side"] else "Покупатель"
            lines.append(f"{role}: {text}")
    lines.extend(["", "A. Покупатель не назвал подходящую ему сумму."])
    lines.extend(f"{letter}. {offer.price}" for letter, offer in zip(LETTERS[1:], choices))
    dialog = "\n".join(lines)
    return f"<|im_start|>system\n{TASK}<|im_end|>\n<|im_start|>user\n{dialog}<|im_end|>\n<|im_start|>assistant\n"


def review_services(rows, offers, best, threshold, markup):
    pending = {}
    cutoff = logit(threshold)
    for i, candidates in offers.items():
        choices = shortlist(candidates)
        top = choices[0].log_odds
        may_cross_cutoff = top - VOTE < cutoff <= top + VOTE
        may_change_winner = len(choices) > 1 and choices[1].log_odds + VOTE >= max(cutoff, top - VOTE)
        if may_cross_cutoff or may_change_winner:
            pending[i] = choices
    if not pending:
        return
    with closing(Llama(model_path=str(MODEL), n_ctx=4096, n_threads=5, n_threads_batch=5,
                       n_batch=256, verbose=False)) as model:
        for i, choices in pending.items():
            letters = LETTERS[:len(choices) + 1]
            grammar = LlamaGrammar.from_string(f"root ::= [{letters}]", verbose=False)
            text = prompt(rows[i]["payload"], choices, markup)
            tokens = model.tokenize(text.encode(), add_bos=False, special=True)
            response = model.create_completion(tokens, grammar=grammar, max_tokens=1, temperature=0)
            vote = response["choices"][0]["text"].strip()
            scores = [c.log_odds + (VOTE if letter == vote else -VOTE)
                      for letter, c in zip(letters[1:], choices)]
            winner = max(range(len(scores)), key=scores.__getitem__)
            best[i] = expit(scores[winner]), choices[winner]


def fit_predict(train, rows):
    grammar = price_patterns(train)
    vectorizer = DictVectorizer(dtype=np.float32)
    spans = []
    matrix = vectorizer.fit_transform(examples(train, grammar, spans))
    labels = [span[-1] == train[span[0]]["target"] for span in spans]
    train_chats = np.unique([span[0] for span in spans])
    linear = LogisticRegression(C=0.3, max_iter=800)
    linear.fit(matrix, labels)
    model = lgb.train({"objective": "binary", "learning_rate": 0.06, "num_threads": 5,
                       "verbosity": -1, "force_col_wise": True},
                      lgb.Dataset(matrix, label=labels), num_boost_round=550)
    spans = []
    matrix = vectorizer.transform(examples(rows, grammar, spans))
    weights = np.array([TREE_WEIGHT[rows[span[0]]["vertical"]] for span in spans])
    probabilities = weights * model.predict(matrix, num_threads=5) + (1 - weights) * linear.predict_proba(matrix)[:, 1]
    evidence = offer_evidence(train, rows, train_chats)
    log_odds = logit(np.clip(probabilities, 1e-8, 1 - 1e-8)) + 0.3 * evidence[[span[0] for span in spans]]
    best = [(0.0, None)] * len(rows)
    services = defaultdict(list)
    for (i, turn, start, end, price), odds, probability in zip(spans, log_odds, expit(log_odds)):
        offer = Offer(price_fragment(price), turn, start, end, odds)
        if probability > best[i][0]:
            best[i] = probability, offer
        if rows[i]["vertical"] == "Services":
            services[i].append(offer)
    review_services(rows, services, best, THRESHOLD, CHAT_MARKUP)
    return [full_price(row["payload"][offer.turn]["text"], offer) if score >= THRESHOLD else "NONE"
            for row, (score, offer) in zip(rows, best)]


def full_price(text, offer):
    start, end = offer.start, offer.end
    if text[start:end].isalpha():
        suffix = WORDED_END.match(text, end)
        if suffix:
            return text[start:suffix.end()]
    for match in FULL_AMOUNT.finditer(text):
        if match.start() <= start and end <= match.end():
            return match[0]
    return offer.price


def price_fragment(price):
    price = re.sub(r"\s+максимум$", "", price.strip(), flags=re.I)
    bounds = RANGE.fullmatch(price)
    if bounds:
        left, right, unit = bounds.groups()
        if float(left.replace(",", ".")) > float(right.replace(",", ".")):
            return left
        return right + unit
    return price


def evaluate(rows, prices):
    counts = defaultdict(lambda: [0, 0, 0])
    for row, price in zip(rows, prices):
        count = counts[row["vertical"]]
        count[0] += price != "NONE" and price == row["target"]
        count[1] += price != "NONE"
        count[2] += row["target"] != "NONE"
    scores = []
    for vertical, (correct, predicted, total) in sorted(counts.items()):
        score = 2 * correct / (predicted + total)
        scores.append(score)
        print(f"{vertical:10s} {score:.4f}  C={correct} P={predicted} T={total}")
    print(f"Macro-F1   {np.mean(scores):.4f}")


def main():
    train, val, test = [read_split(name) for name in ("train", "val", "test")]
    evaluate(val, fit_predict(train, val))
    prices = fit_predict(train + val, test)
    with open("answer.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((row["chat_id"], price) for row, price in zip(test, prices))


if __name__ == "__main__":
    main()
