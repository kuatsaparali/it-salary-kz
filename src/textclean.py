"""Text cleaning shared by prepare.py (training data) and predict.py (new vacancies)."""
import html
import re


def strip_html(s):
    if not isinstance(s, str):
        return ""
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


# Numbers that look like money: 4+ digits, digit groups ("500 000"), "500к", "300 тыс".
MONEY = re.compile(
    r"\d{1,3}(?:[  .,]\d{3})+|\d{4,}|\d+(?:[.,]\d+)?\s*(?:к|k|тыс\.?|млн|mln)\b",
    re.I,
)
CURRENCY = re.compile(r"₸|\$|€|₽|\bтг\b|\bтенге\b|\bkzt\b|\busd\b|\bруб", re.I)


def mask(s):
    return CURRENCY.sub(" ", MONEY.sub(" [NUM] ", s))
