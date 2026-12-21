"""Spell out numbers in Nepali text before a local voice (Piper, MMS) speaks it.

The Nepali Piper voices read digits with English number names ("9851234567" comes out as
"nine billion..."), so every number has to become Nepali words first:

    phone numbers (7+ digits)  9851234567      -> नौ आठ पाँच, एक दुई तीन, चार पाँच छ सात
    prices                     रु 1,500 / Rs. 1500 -> एक हजार पाँच सय रुपैयाँ
    times                      10:30           -> दस बजेर तीस मिनेट
    percent, decimals          20%, 2.5        -> बीस प्रतिशत, दुई दशमलव पाँच
    plain numbers              250000          -> दुई लाख पचास हजार
    Devanagari digits (०-९) are handled the same way.

ElevenLabs reads digits itself, so this is only used for the local voices.
"""
import re

ONES = (
    "शून्य एक दुई तीन चार पाँच छ सात आठ नौ "
    "दस एघार बाह्र तेह्र चौध पन्ध्र सोह्र सत्र अठार उन्नाइस "
    "बीस एक्काइस बाइस तेइस चौबिस पच्चिस छब्बिस सत्ताइस अठ्ठाइस उनन्तिस "
    "तीस एकतिस बत्तिस तेत्तिस चौँतिस पैँतिस छत्तिस सैँतिस अठतिस उनन्चालिस "
    "चालिस एकचालिस बयालिस त्रिचालिस चवालिस पैँतालिस छयालिस सतचालिस अठचालिस उनन्चास "
    "पचास एकाउन्न बाउन्न त्रिपन्न चउन्न पचपन्न छपन्न सन्ताउन्न अन्ठाउन्न उनन्साठी "
    "साठी एकसट्ठी बयसट्ठी त्रिसट्ठी चौसट्ठी पैँसट्ठी छयसट्ठी सतसट्ठी अठसट्ठी उनन्सत्तरी "
    "सत्तरी एकहत्तर बहत्तर त्रिहत्तर चौहत्तर पचहत्तर छयहत्तर सतहत्तर अठहत्तर उनासी "
    "असी एकासी बयासी त्रियासी चौरासी पचासी छयासी सतासी अठासी उनान्नब्बे "
    "नब्बे एकान्नब्बे बयान्नब्बे त्रियान्नब्बे चौरान्नब्बे पन्चानब्बे छयान्नब्बे सन्तान्नब्बे अन्ठान्नब्बे उनान्सय"
).split()
assert len(ONES) == 100

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# South Asian grouping: करोड (10^7), लाख (10^5), हजार (10^3), सय (10^2)
UNITS = ((10**7, "करोड"), (10**5, "लाख"), (1000, "हजार"), (100, "सय"))


def number_words(n: int) -> str:
    if n < 100:
        return ONES[n]
    if n >= 10**9:  # अर्ब and up are rare on a call: read digit by digit
        return digits_words(str(n))
    parts = []
    for size, name in UNITS:
        if n >= size:
            parts.append(f"{number_words(n // size)} {name}")
            n %= size
    if n:
        parts.append(ONES[n])
    return " ".join(parts)


def digits_words(d: str) -> str:
    return " ".join(ONES[int(c)] for c in d)


def phone_words(d: str) -> str:
    """Digit by digit, in groups so the voice pauses: 985 123 4567, 01 4412345."""
    if len(d) == 10:
        groups = (d[:3], d[3:6], d[6:])
    elif len(d) > 4:
        groups = (d[:-4], d[-4:])
    else:
        groups = (d,)
    return ", ".join(digits_words(g) for g in groups)


def _decimal(int_part: str, frac: str) -> str:
    return f"{number_words(int(int_part))} दशमलव {digits_words(frac)}"


CURRENCY = r"(?:रु\.?|रू\.?|Rs\.?|NPR|NRs\.?)"
NUM = r"\d[\d,]*(?:\.\d+)?"


def _plain(s: str) -> str:
    s = s.replace(",", "")
    if "." in s:
        a, b = s.split(".", 1)
        return _decimal(a, b)
    if len(s) >= 7 or (s.startswith("0") and len(s) > 1):
        return phone_words(s)
    return number_words(int(s))


def spell_numbers(text: str) -> str:
    if not re.search(r"[\d०-९]", text):
        return text
    t = text.translate(DEV_DIGITS)
    # phone numbers written with spaces or dashes: 985-123-4567, +977 9851234567
    t = re.sub(r"\+?977[\s-]?", "", t)
    t = re.sub(r"(?<![\d.])(\d{2,4})[\s-](\d{3})[\s-](\d{3,4})(?![\d.])",
               lambda m: phone_words(m.group(1) + m.group(2) + m.group(3)), t)
    # landlines: 01-4412345, 061 523456
    t = re.sub(r"(?<![\d.])(0\d{1,2})[\s-](\d{6,7})(?![\d.])",
               lambda m: f"{digits_words(m.group(1))}, {phone_words(m.group(2))}", t)
    # money: रु 1,500 / Rs. 1500/- / 1500/- (the word goes after the number in Nepali)
    t = re.sub(rf"{CURRENCY}\s*({NUM})(?:\s*/-)?", lambda m: f"{_plain(m.group(1))} रुपैयाँ", t)
    t = re.sub(rf"({NUM})\s*/-", lambda m: f"{_plain(m.group(1))} रुपैयाँ", t)
    # clock times: 10:30, 9:00 बजे
    def clock(m):
        h, mi = int(m.group(1)), int(m.group(2))
        said = f"{number_words(h)} बजे" if mi == 0 else f"{number_words(h)} बजेर {number_words(mi)} मिनेट"
        return said
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b(?:\s*बजे)?", clock, t)
    # percent
    t = re.sub(rf"({NUM})\s*%", lambda m: f"{_plain(m.group(1))} प्रतिशत", t)
    # everything else
    t = re.sub(NUM, lambda m: _plain(m.group(0)), t)
    return t


if __name__ == "__main__":
    import sys
    for line in sys.argv[1:] or ["हाम्रो नम्बर 9851234567 हो, र प्याकेज रु 1500 मा छ।",
                                  "भोलि 10:30 मा भेटौं, 20% छुट छ, २५०० रुपैयाँ।",
                                  "Landline 01-4412345, Rs. 2,50,000/-, 3.5 किलोमिटर"]:
        print(line, "\n ->", spell_numbers(line))
