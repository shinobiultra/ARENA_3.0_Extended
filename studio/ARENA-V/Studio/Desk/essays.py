"""Compile trusted local course essays to offline HTML and native MathML."""
from pathlib import Path
import base64, html, posixpath, re
from urllib.parse import urlsplit
import markdown
from latex2mathml.converter import convert
root=Path(__file__).resolve().parents[2]


def article(p):
    rel=p.relative_to(root).as_posix()
    raw=p.read_text(encoding='utf-8')
    title=next((s[2:] for s in raw.splitlines() if s.startswith('# ')),p.stem)
    math=[]
    def formula(m):
        full=m[0]
        if not full.startswith('$'):return full
        block=full.startswith('$$')
        source=full.strip('$').strip()
        span=convert(source,display='block' if block else 'inline')
        math.append('<span class="equation'+(' wide' if block else '')+'" title="'+html.escape(source,quote=True)+'">'+span+'</span>')
        return f'ZZZARENAMATH{len(math)}ZZZ'
    raw=re.sub(r'```[\s\S]+?```|`[^`\n]+`|\$\$[\s\S]+?\$\$|\$[^$\n]+\$',formula,raw)
    raw=raw.replace('<details>', '<details markdown="1">').replace('<summary>','<summary markdown="span">')
    text=markdown.markdown(raw,extensions=['tables','fenced_code','md_in_html','toc','sane_lists'])
    for i,span in enumerate(math,1):
        assert f'ZZZARENAMATH{i}ZZZ' in text,rel
        text=text.replace(f'ZZZARENAMATH{i}ZZZ',span)
    def links(m):
        attr,url=m.groups()
        u=urlsplit(html.unescape(url))
        if u.scheme or u.netloc:
            assert attr=='href' and u.scheme in ['http','https','mailto'],(rel,url)
            return m[0]+' rel="noopener noreferrer" target="_blank"'
        full=posixpath.normpath(posixpath.join(posixpath.dirname(rel),u.path)) if u.path else rel
        assert not full.startswith('../'),(rel,url)
        if attr=='src':
            assert full.endswith('.png') and (root/full).is_file()
            return 'src="data:image/png;base64,'+base64.b64encode((root/full).read_bytes()).decode()+'"'
        href=full+('#'+u.fragment if u.fragment else '')
        return 'href="'+html.escape(href,quote=True)+'"'
    text=re.sub(r'(href|src)="([^"]+)"',links,text)
    text=text.replace('<table>', '<div class="tablewrap"><table>').replace('</table>', '</table></div>')
    if re.search(r'<script|<iframe|<object| on(?:error|load|click|mouseover)=',text,re.I):raise ValueError(rel)
    return dict(title=title,body=text)


def articles():
    return {p.relative_to(root).as_posix():article(p) for p in sorted((root/'Studio').rglob('*.md'), key=lambda p:p.relative_to(root).parts)
            if not any(t.startswith('.') for t in p.relative_to(root).parts)}


if __name__=='__main__':
    docs=articles()
    for path,a in docs.items():
        s=a['body']
        if 'ZZZARENA' in s or '<merror' in s or '$$' in s:print('check',path)
    print(len(docs),'local essays',sum(d['body'].count('<math ') for d in docs.values()),'equations')
