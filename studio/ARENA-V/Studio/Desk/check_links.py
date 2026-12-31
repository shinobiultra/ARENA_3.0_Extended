"""Offline cross-reference and reference-list checks for Studio. No HTTP requests."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit,unquote
from functools import lru_cache
import csv, json, re
import markdown
from essays import root,articles


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files=set()
        self.ids=set()
    def handle_starttag(self,name,attrs):
        for k,v in attrs:
            if k=='id':self.ids.add(v)
            if k in ('href','src') and v and not v.startswith('data:'):self.files.add(v)


@lru_cache(maxsize=256)
def parse(doc):
    p=Tags()
    p.feed(doc)
    p.close()
    return p


def local():
    docs=articles()
    issues=[]
    files=set()
    online=set()
    n=0
    for part in [root/'README.md',*sorted((root/'Studio').rglob('*.md')),*sorted((root/'Studio').rglob('*.ipynb'))]:
        if any(s.startswith('.') for s in part.relative_to(root).parts):continue
        rel=part.relative_to(root).as_posix()
        if rel in docs:
            html=docs[rel]['body']
            base=root
        else:
            s=part.read_text(encoding='utf-8')
            if part.suffix=='.ipynb':
                s='\n\n'.join(''.join(c['source']) for c in json.loads(s)['cells'] if c['cell_type']=='markdown')
            html=markdown.markdown(s,extensions=['fenced_code','tables','toc'])
            base=part.parent
        for href in sorted(parse(html).files):
            u=urlsplit(href)
            if u.scheme in ('https','http','mailto'):
                online.add(href)
                continue
            assert not u.scheme and not u.netloc,(part,href)
            d=(base/unquote(u.path)).resolve() if u.path else part
            n+=1
            if not d.is_relative_to(root) or not d.exists():
                issues.append((rel,'target',href))
                continue
            key=d.relative_to(root).as_posix()
            files.add(key)
            if u.fragment and key in docs:
                if unquote(u.fragment) not in parse(docs[key]['body']).ids:
                    issues.append((rel,'anchor',href))
    refs=list(csv.DictReader((root/'Studio/Desk/reviews.csv').open(encoding='utf-8')))
    assert len({r['id'] for r in refs})==len(refs)
    for r in refs:
        if r['url'].startswith('Studio/') and r['url'].split('#')[0] not in docs:
            issues.append((r['id'],'review',r['url']))
    print(len(docs),'local chapters,',n,'distinct per-page references to',len(files),'local paths,',len(online),'external addresses (not fetched)')
    print('Local link problems',len(issues))
    for entry in issues:print(*entry)
    return issues

if __name__=='__main__':
    if local():raise SystemExit(1)
