"""Number words as a speech recognizer writes them (Vosk: words, whisper:
digits), for the arithmetic training data and the Vosk grammar."""

DE_ONES = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf",
           "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"]
DE_TENS = {2: "zwanzig", 3: "dreißig", 4: "vierzig", 5: "fünfzig", 6: "sechzig", 7: "siebzig", 8: "achtzig",
           9: "neunzig"}
EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
           "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
EN_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def de_words(n, split=False):
    """0..9999 in German as Vosk writes it: 'einundzwanzig', 'hundertzwölf'.
    The small German model knows only some compounds above 100; with a
    grammar it chains 'dreihundert' + 'acht' instead (split=True)."""
    if n < 20:
        return DE_ONES[n]
    if n < 100:
        ones, tens = n % 10, n // 10
        if not ones:
            return DE_TENS[tens]
        return "%sund%s" % ("ein" if ones == 1 else DE_ONES[ones], DE_TENS[tens])
    if n < 1000:
        head = "hundert" if n // 100 == 1 else DE_ONES[n // 100] + "hundert"
        return head + ((" " if split else "") + de_words(n % 100) if n % 100 else "")
    head = "tausend" if n // 1000 == 1 else DE_ONES[n // 1000] + "tausend"
    return head + ((" " if split else "") + de_words(n % 1000, split) if n % 1000 else "")


def en_words(n):
    """0..9999 in English as Vosk writes it: 'twenty one', 'one hundred twelve'."""
    if n < 20:
        return EN_ONES[n]
    if n < 100:
        return EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + EN_ONES[n % 10])
    if n < 1000:
        return EN_ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + en_words(n % 100))
    return en_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + en_words(n % 1000))


# --- words -> digits (for arithmetic before FunctionGemma) -------------------
# The 270M model copies digits well but turns "zweiundvierzig" into 24 and
# "half of ninety" into 9 / 2 (de-round6, en-round2): the numbers of a
# calculation are made digits here, by rule, before the model sees them.

DE_VALUES = {de_words(n): n for n in range(1000)}
DE_VALUES.update({"hundert": 100, "tausend": 1000, "eins": 1})
# "einhundertvierundvierzig", "einhundert vierundvierzig", "eintausend" (real voice, 2026-12-12)
DE_VALUES.update({"ein" + de_words(n): n for n in range(100, 200)})
DE_VALUES["eintausend"] = 1000
EN_VALUES = {w: n for n, w in enumerate(EN_ONES)}
EN_VALUES.update({w: n * 10 for n, w in EN_TENS.items()})
MATH_CUES = {
    "de": {"plus", "minus", "mal", "geteilt", "durch", "hoch", "weniger", "addiert", "multipliziert", "hälfte",
           "doppelte", "quadrat", "drittel", "rechne", "ergibt"},
    "en": {"plus", "minus", "times", "divided", "over", "power", "half", "double", "twice", "squared", "third",
           "calculate", "x", "multiplied", "added", "away"},
}
DECIMAL = {"de": "komma", "en": "point"}


def _split(token):
    """'achtzig?' -> ('', 'achtzig', '?')"""
    start = len(token) - len(token.lstrip("\"'(¿¡"))
    end = len(token.rstrip(".,!?;:\"')"))
    return token[:start], token[start:end], token[end:]


def _de_number(words):
    """Longest run of German number words at the start -> (value, used) or None."""
    value, used, last = None, 0, None
    for i, w in enumerate(words):
        w = w.lower()
        n = DE_VALUES.get(w)
        if n is None:
            break
        if value is None:
            value = n
        elif last is not None and last < 10 and w.startswith("hundert") and n >= 100:
            value = last * 100 + (n - 100)       # "drei hundertacht" (Vosk's split)
        elif n == 1000 and value < 1000:
            value *= 1000
        elif value % 100 == 0 and value >= 100 and n < 100 and last != n:
            value += n                            # "dreihundert acht", "hundert einundzwanzig"
        elif value % 1000 == 0 and value >= 1000 and n < 1000:
            value += n
        else:
            break
        used, last = i + 1, n
    return (value, used) if value is not None else None


def _en_number(words):
    """Longest run of English number words at the start -> (value, used) or None."""
    total, current, used, seen = 0, 0, 0, False
    for i, w in enumerate(words):
        w = w.lower()
        nxt = words[i + 1].lower() if i + 1 < len(words) else ""
        if w == "for" and nxt == "hundred" and not seen:
            w = "four"                            # Vosk heard "four hundred" as "for hundred"
        if w in EN_VALUES:
            n = EN_VALUES[w]
            if seen and current % 100 and (n >= 10 or current % 10):
                if not (current % 10 == 0 and n < 10):
                    break                         # "two three": two numbers
            current += n
        elif w == "hundred" and seen:
            current = (current or 1) * 100
        elif w == "thousand" and seen:
            total += (current or 1) * 1000
            current = 0
        elif w == "and" and seen and nxt in EN_VALUES:
            used = i + 1
            continue
        else:
            break
        seen, used = True, i + 1
    return (total + current, used) if seen else None


def to_digits(text, language):
    """Number words of `text` as digits ("was ist zweiundvierzig durch
    sieben" -> "was ist 42 durch 7"); everything else is kept as it is."""
    tokens = text.split()
    parse = _de_number if language == "de" else _en_number
    out, i = [], 0
    while i < len(tokens):
        pre, word, post = _split(tokens[i])
        words = [word] + [_split(t)[1] for t in tokens[i + 1:]]
        found = parse(words) if word else None
        if not found:
            out.append(tokens[i])
            i += 1
            continue
        value, used = found
        post = _split(tokens[i + used - 1])[2]
        number = str(value)
        rest = [_split(t)[1].lower() for t in tokens[i + used:i + used + 2]]
        if len(rest) == 2 and rest[0] == DECIMAL.get(language) and rest[1] in (DE_VALUES if language == "de" else EN_VALUES) \
                and (DE_VALUES if language == "de" else EN_VALUES)[rest[1]] < 10 and not post:
            number += ("," if language == "de" else ".") + str((DE_VALUES if language == "de" else EN_VALUES)[rest[1]])
            post = _split(tokens[i + used + 1])[2]
            used += 2
        out.append(pre + number + post)
        i += used
    return " ".join(out)


def math_digits(text, language):
    """to_digits() only for a calculation (an operator or "half", "rechne"...
    in the text); other sentences are left to the model as trained."""
    words = {_split(t)[1].lower() for t in text.split()}
    if not words & MATH_CUES.get(language, set()):
        return text
    return to_digits(text, language)
