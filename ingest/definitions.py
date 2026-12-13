"""Item 7: definition links (simple matching, no LLM).

Defined terms come from GDPR Art. 4 and AI Act Art. 3: each definition chunk starts with the term in quotation marks,
e.g. "‘controller’ means ...". A chunk USES_TERM a definition when the term appears in its text:
case ignored, simple plurals accepted, longest term first ("personal data breach" before "personal data" before "data").
Terms are matched only inside the same regulation (each act has its own definitions).
"""
import re

DEFINITION_ARTICLE = {'GDPR': '4', 'AI Act': '3'}
# Defined words that are also everyday words in other senses: matching them would link almost every chunk wrongly.
TOO_GENERIC = {('AI Act', 'subject')}          # AI Act Art. 3(58): 'subject' of real-world testing vs "subject to"
TERM = re.compile(r'^[‘\'"]([^’\'"]{2,80})[’\'"]')


def extract_definitions(chunks):
    """Return {regulation: [(term, definition chunk id)]}, longest terms first."""
    defs = {}
    for c in chunks:
        if c['article'] != DEFINITION_ARTICLE.get(c['regulation']):
            continue
        m = TERM.match(c['text'])
        if m and (c['regulation'], m.group(1).strip().lower()) not in TOO_GENERIC:
            defs.setdefault(c['regulation'], []).append((m.group(1).strip(), c['id']))
    for reg in defs:
        defs[reg].sort(key=lambda t: -len(t[0]))
    return defs


def _pattern(term):
    words = [re.escape(w) for w in term.lower().split()]
    words[-1] += r'(?:s|es)?'                              # simple plural on the last word
    return re.compile(r'(?<![\w-])' + r'\s+'.join(words) + r'(?![\w-])')


def find_terms(text, regulation, own_id, defs, _cache={}):
    """Return sorted list of definition chunk ids whose term appears in text (longest match wins, no overlaps)."""
    lowered, taken, found = text.lower(), [], set()
    for term, def_id in defs.get(regulation, []):
        if def_id == own_id:
            continue
        pat = _cache.setdefault(term, _pattern(term))
        for m in pat.finditer(lowered):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.add(def_id)
    return sorted(found)
