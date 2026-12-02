"""English letters -> Hindi/Kannada script using Google Input Tools (runs in Python,
so there are no browser/CORS problems)."""
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

LATIN = re.compile(r"[A-Za-z]+")
_cache = {}


def _word(word, lang):
    key = (lang, word.lower())
    if key not in _cache:
        url = ("https://inputtools.google.com/request?text=" + urllib.parse.quote(word) +
               f"&itc={lang}-t-i0-und&num=1&cp=0&cs=1&ie=utf-8&oe=utf-8&app=test")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
            _cache[key] = data[1][0][1][0] if data[0] == "SUCCESS" else word
        except Exception:
            return word          # offline or blocked: leave the word as typed
    return _cache[key]


def to_script(text, lang):
    """Convert every English-letter word in `text` to Hindi ('hi') or Kannada ('kn').
    Any other language code returns the text unchanged."""
    if lang not in ("hi", "kn") or not text:
        return text
    words = list(set(LATIN.findall(text)))
    if not words:
        return text
    with ThreadPoolExecutor(max_workers=8) as ex:
        done = dict(zip(words, ex.map(lambda w: _word(w, lang), words)))
    return LATIN.sub(lambda m: done[m.group(0)], text)