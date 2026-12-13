"""Parse an EUR-Lex / Cellar XHTML file into articles, paragraphs and chunks (v0).

Two layouts are handled:
- Official Journal layout (GDPR):  <div id="035.003"> paragraphs, points in <table> rows "(a)".
- Consolidated layout (AI Act):    <div class="norm"> with <span class="no-parag">3.</span>, points in grid lists.

Graph shape produced (all links are PART_OF, pointing up):
    Chunk -> Paragraph -> Article -> Regulation      (or Chunk -> Article when an article has no numbered paragraphs)
A chunk is the smallest unit: a point "(a)", or a whole paragraph that has no points.
Recitals and annexes are skipped in v0.
"""
import re
import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings('ignore', category=XMLParsedAsHTMLWarning)   # the files are XHTML; the HTML parser handles them fine

WS = re.compile(r'\s+')
PARA_ID = re.compile(r'^\d{3}\.\d{3}$')
POINT_LABEL = re.compile(r'^\(\s*([0-9]+|[a-z]{1,4})\s*\)$')
LEADING_NUMBER = re.compile(r'^\s*\d+[a-z]?\.\s+')


def clean(text):
    return WS.sub(' ', text.replace('\xa0', ' ')).strip()


def _outermost(elements, container):
    """Keep only elements that are not nested inside another element of the same list (within container)."""
    keep = []
    ids = {id(e) for e in elements}
    for e in elements:
        parent, nested = e.parent, False
        while parent is not None and parent is not container:
            if id(parent) in ids:
                nested = True
                break
            parent = parent.parent
        if not nested:
            keep.append(e)
    return keep


def _points(container):
    """Return [(label, element_holding_point_text)] for the top-level points of a paragraph."""
    found = []
    # Official Journal layout: <table><tr><td><p>(a)</p></td><td>text</td></tr></table>
    tables = _outermost(container.find_all('table'), container)
    for t in tables:
        row = t.find('tr')
        cells = row.find_all('td', recursive=False) if row else []
        if len(cells) >= 2 and POINT_LABEL.match(clean(cells[0].get_text())):
            found.append((POINT_LABEL.match(clean(cells[0].get_text())).group(1), t, cells[1]))
    # Consolidated layout: <div class="grid-container grid-list"><div class="list ..."><span>(a)</span></div><div class="grid-list-column-2">text</div></div>
    grids = _outermost(container.select('div.grid-container.grid-list'), container)
    for g in grids:
        label_el = g.select_one('div.grid-list-column-1')
        body = g.select_one('div.grid-list-column-2')
        if label_el and body and POINT_LABEL.match(clean(label_el.get_text())):
            found.append((POINT_LABEL.match(clean(label_el.get_text())).group(1), g, body))
    return found


def _paragraph_containers(article):
    """Return [(number, element)] for the numbered paragraphs of an article (empty list if it has none)."""
    out = []
    for div in article.find_all('div', recursive=False):
        if div.get('id') and PARA_ID.match(div['id']):                       # Official Journal layout
            out.append((str(int(div['id'].split('.')[1])), div))
        elif 'norm' in (div.get('class') or []):                             # consolidated layout
            num = div.find('span', class_='no-parag', recursive=False)
            if num:
                out.append((clean(num.get_text()).rstrip('.'), div))
    return out


def _lead_text(container, point_wrappers):
    """Text of a paragraph without its points and without its leading number."""
    for w in point_wrappers:
        w.extract()
    for num in container.find_all('span', class_='no-parag'):
        num.extract()
    return LEADING_NUMBER.sub('', clean(container.get_text(' ')))


def parse(path, regulation, name):
    soup = BeautifulSoup(open(path, encoding='utf-8').read(), 'lxml')
    for marker in soup.select('p.modref'):          # "▼M1" amendment markers in consolidated texts
        marker.decompose()
    reg = {'id': regulation, 'name': name}
    articles, paragraphs, chunks = [], [], []

    for art in soup.select('div.eli-subdivision[id^="art_"]'):
        if not re.fullmatch(r'art_\d+[a-z]?', art['id']):
            continue
        number = art['id'][4:]
        title_el = art.select_one('p.oj-sti-art, p.stitle-article-norm')
        art_id = f'{regulation} Art. {number}'
        articles.append({'id': art_id, 'regulation': regulation, 'number': number,
                         'title': clean(title_el.get_text()) if title_el else ''})
        for t in art.select('p.oj-ti-art, p.title-article-norm, div.eli-title'):
            t.extract()

        paras = _paragraph_containers(art)
        if not paras:                                   # article without numbered paragraphs, e.g. definitions
            paras = [(None, art)]
        for p_num, container in paras:
            parent_id = art_id if p_num is None else f'{art_id}({p_num})'
            pts = _points(container)
            for label, _, body in pts:
                text = clean(body.get_text(' '))
                if text:
                    chunks.append({'id': f'{parent_id}({label})', 'parent': parent_id, 'text': text,
                                   'regulation': regulation, 'article': number, 'paragraph': p_num, 'point': label})
            lead = _lead_text(container, [w for _, w, _ in pts])
            if p_num is not None:
                paragraphs.append({'id': parent_id, 'article': art_id, 'number': p_num, 'text': lead if pts else ''})
                if not pts and lead:
                    chunks.append({'id': parent_id, 'parent': parent_id, 'text': lead,
                                   'regulation': regulation, 'article': number, 'paragraph': p_num, 'point': None})
            elif lead:
                if pts:
                    articles[-1]['text'] = lead     # lead-in of an article without paragraphs ("For the purposes of ...:")
                else:
                    chunks.append({'id': art_id, 'parent': art_id, 'text': lead,
                                   'regulation': regulation, 'article': number, 'paragraph': None, 'point': None})
    return reg, articles, paragraphs, chunks


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    reg, a, p, c = parse(sys.argv[1], sys.argv[2], sys.argv[2])
    print(len(a), 'articles', len(p), 'paragraphs', len(c), 'chunks')
    for ch in c[:5]:
        print(ch['id'], '|', ch['text'][:100])
