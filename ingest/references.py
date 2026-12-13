"""Item 6: find references to other articles in a chunk (simple patterns, no LLM).

Handles: "Article 9", "Article 6(1)", "Article 60a", "Articles 13 and 14", "Articles 15 to 22", "Articles 9, 10 and 11",
followed optionally by "of this Regulation", "of Regulation (EU) 2016/679" (GDPR), "of Regulation (EU) 2024/1689" (AI Act).
References to other acts (other Regulations/Directives, "of that Directive") are not links in our graph: they are skipped.
Links point to Article nodes; references to the chunk's own article are dropped (the parent hop already covers them).
"""
import re

ITEM = r'\d+[a-z]?(?:\(\d+[a-z]?\))?'
REF = re.compile(
    r'\bArticles?\s+(?P<items>' + ITEM + r'(?:\s*(?:,|and|or|to)\s*' + ITEM + r')*)'
    r'(?P<of>\s+of\s+(?:this Regulation|that (?:Regulation|Directive|Decision)|the TEU|the TFEU|the Charter'
    r'|Regulation \(EU(?:, Euratom)?\) (?:No )?\d{2,4}/\d+|Directive (?:\(EU\) )?\d{2,4}/\d+(?:/EC|/EU)?'
    r'|Council (?:Regulation|Directive|Decision)[^,;.]{0,40}|Commission [^,;.]{0,40}|Decision [^,;.]{0,40}))?')
KNOWN_ACTS = {'2016/679': 'GDPR', '2024/1689': 'AI Act'}


def _numbers(items):
    """'15 to 22' -> 15..22 ; '9, 10 and 11' -> 9, 10, 11 ; '6(1)' -> 6"""
    out, prev = [], None
    for sep, item in re.findall(r'(^|,|and|or|to)\s*(' + ITEM + ')', items):
        num = re.match(r'\d+[a-z]?', item).group(0)
        if sep == 'to' and prev and prev.isdigit() and num.isdigit() and 0 < int(num) - int(prev) <= 60:
            out += [str(n) for n in range(int(prev) + 1, int(num) + 1)]
        else:
            out.append(num)
        prev = num
    return out


def find_references(text, regulation, own_article, article_ids):
    """Return (sorted list of linked Article ids, list of unresolved reference strings)."""
    links, unresolved = set(), []
    for m in REF.finditer(text):
        of = (m.group('of') or '').strip()
        target = regulation
        if of and of != 'of this Regulation':
            act = re.search(r'\d{2,4}/\d+', of)
            target = KNOWN_ACTS.get(act.group(0)) if act else None
            if target is None:
                continue                                   # another act: not in our graph
        for num in _numbers(m.group('items')):
            art_id = f'{target} Art. {num}'
            if target == regulation and num == own_article:
                continue
            if art_id in article_ids:
                links.add(art_id)
            else:
                unresolved.append(m.group(0))
    return sorted(links), unresolved
