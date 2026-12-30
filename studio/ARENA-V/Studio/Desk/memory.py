"""Checked long-form response keys and a flat, offline Anki-compatible text file."""
from pathlib import Path
import csv,html,io

ROOT=Path(__file__).resolve().parents[2]
FAMILIES={
    'Mechanisms':'S06 S07 S21 X28 S23 S11 S16 S18 S25 L24',
    'Perception':'S03 S29 S31 S28 S47 S22 S39 S41 S43 S45',
    'Shift':'S04 S08 S12 S35 S49 S37 S53 S33 R05 R09',
    'Service':'S01 S02 S13 S20 R01 R03 R04 R11 R12 R20'
}
COLUMNS='code,title,locator,forecast,key,calculation,worked,confound,repair,transfer,standard'.split(',')
TASKS=['reconstruct','calculate','challenge','transfer']


def compile_memory(cards):
    by_code={item['code']:item['url'] for item in cards if item['stage']=='recall'}
    topics={}
    out=io.StringIO()
    out.write('#separator:Tab\n#html:true\n#tags column:3\n')
    w=csv.writer(out,delimiter='\t',lineterminator='\n')
    def field(s):
        return html.escape(' '.join(s.split()))
    cues=set()
    for family,expected in FAMILIES.items():
        path=ROOT/'Studio/Landmarks'/(family+'.csv')
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            rows=list(reader)
            assert reader.fieldnames==COLUMNS,(family,reader.fieldnames)
            assert [r['code'] for r in rows]==expected.split(),family
        for r in rows:
            code=r['code']
            assert code not in topics and None not in r and all(x and x.strip() for x in r.values()),code
            url=by_code[code]
            qa=[]
            for no,kind in enumerate(TASKS):
                cue,answer=r[COLUMNS[3+2*no]],r[COLUMNS[4+2*no]]
                assert len(cue)>35 and len(answer)>55 and cue not in cues,(code,cue)
                cues.add(cue)
                qa.append([cue,answer])
                front=f'<b>{code} · {field(r["title"])}</b><br><br>{field(cue)}'
                source=f'<a href="{field(url)}">Source</a>' if url.startswith('https://') else f'Open {field(url)} in the extracted course.'
                back=f'{field(answer)}<br><br><small>{field(r["locator"])} · {source}</small>'
                w.writerow([front,back,f'ARENA::{family} ARENA::{kind} ARENA::{code}'])
            topics[code]=dict(code=code,title=r['title'],locator=r['locator'],family=family,url=url,qa=qa)
    assert len(topics)==40 and len(cues)==160
    assert len(out.getvalue().splitlines())==163
    return topics,out.getvalue()
