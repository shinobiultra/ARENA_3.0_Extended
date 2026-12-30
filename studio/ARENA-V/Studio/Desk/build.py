"""Rebuild the offline reader and the flat review export from versioned local sources."""
from pathlib import Path
import json, csv, io,sys,runpy,re,posixpath
here=Path(__file__).resolve().parent
def read(name):return (here/name).read_text(encoding="utf-8")
def save(name,text):
    if '--check' in sys.argv:
        assert read(name)==text,name+' is stale'
    else:(here/name).write_text(text,encoding='utf-8',newline='\n')
def rows(name):
    for line in read(name+'.txt').splitlines():yield line.split('|')


def method_exercises():
    """Keep short Methods exercises separate from the labs with defense records."""
    guide = read('../Methods/README.md')
    pattern = re.compile(
        r'\| (W\d{2}) \| \[([^\]\n]+)\]\(exercises/(\1-[A-Za-z0-9]+)\.ipynb\) \| ([^|\n]+) \|',
        re.ASCII,
    )
    methods = []
    for line in guide.splitlines():
        match = pattern.fullmatch(line)
        if match:
            week, title, stem, topic = match.groups()
            methods.append(dict(week=week, title=title, stem=stem, topic=topic))
    stems = {entry['stem'] for entry in methods}
    if len(methods) != 16 or len(stems) != len(methods):
        raise ValueError('Expected 16 distinct exercise rows in Methods/README.md')
    for folder in ('exercises', 'solutions'):
        directory = here.parent / 'Methods' / folder
        files = {p.stem for p in directory.glob('*.ipynb') if p.is_file() and not p.is_symlink()}
        links = re.findall(rf'\]\({folder}/([A-Za-z0-9-]+)\.ipynb\)', guide)
        if files != stems or set(links) != stems or len(links) != len(stems):
            raise ValueError(f'Methods/{folder} notebooks do not match the guide')
    return methods


def notebook_downloads(labs, methods):
    """Embed pristine UTF-8 bytes for the known notebook pairs, keyed by local href."""
    root = here.parents[1]
    downloads = {}
    filenames = set()

    def add(href, filename):
        path = root / href
        if path.resolve() != path or not path.is_file():
            raise ValueError(f'Expected a local notebook file: {href}')
        if href in downloads or filename.casefold() in filenames:
            raise ValueError(f'Duplicate notebook path or download name: {href}')
        source = path.read_bytes().decode('utf-8')
        if any(cell.get('outputs') or cell.get('execution_count') is not None
               for cell in json.loads(source)['cells']):
            raise ValueError(f'Clear notebook outputs before building the desk: {href}')
        downloads[href] = dict(filename=filename, source=source)
        filenames.add(filename.casefold())

    for lab in labs:
        stem = lab['path']
        if not re.fullmatch(r'[A-Za-z0-9]+/[A-Za-z0-9_-]+', stem):
            raise ValueError(f'Invalid lab identifier: {stem}')
        for suffix in ('.ipynb', '-solutions.ipynb'):
            add('Studio/' + stem + suffix, stem.replace('/', '-') + suffix)
    for method in methods:
        stem = method['stem']
        for kind in ('exercise', 'solution'):
            add(f'Studio/Methods/{kind}s/{stem}.ipynb', f'{stem}-{kind}.ipynb')
    for filename in ('Labels.ipynb', 'Labels-solutions.ipynb'):
        add('First-Week/' + filename, filename)
    for filename in ('Five-Experiments_exercises.ipynb', 'Five-Experiments_solutions.ipynb'):
        add('Original/research_track/labs/' + filename, filename)
    return downloads


def build():
    raw=json.loads(read('snapshot.json'))
    weeks={}; readings={};targets={};units=[]
    for path,entry in raw['files'].items():
        b=entry['data']
        if 'unit' not in b:
            examples=b
            continue
        units.append(b['unit'])
        for key,d in [('weeks',weeks),('readings',readings),('targets',targets)]:
            assert not (d.keys()&b[key].keys())
            d.update(b[key])
    assert len(weeks)==60 and len(readings)==213 and len(targets)==244
    assert set(readings)=={c for w in weeks.values() for c in w['assignments']}
    assert sorted(readings)==sorted(c for t in targets.values() for c in t['assignment_ids'])
    assert len(examples)==6
    cards=[]; labs=[]; seminar=[]
    def add(code,title,url,kind,dates,pairs):
        assert 1<=dates[0]<dates[1]<dates[2]<=60
        for stage,n,(q,a) in zip(('recall','change','transfer'),dates,pairs,strict=True):
            cards.append(dict(id=code+'-'+stage,code=code,stage=stage,week=n,title=title,
                              kind=kind,url=url,question=q,principle=a))
    for k,t in targets.items():
        r=readings.get(k,t)
        add(k,r['title'],r.get('url',''),t['kind'],[t['introduced'],t['r2'],t['r3']],
            [(q,t['principle']) for q in ["What principle and control would you keep?",t['changed_case'],t['transfer']]])
    prompts=re.findall(r'^\*\*[^\n]+?\*\* ([^\n]+)$',read('../Math/Returns.md'),flags=re.M)
    math=[c for c in cards if c['kind']=='math']
    assert len(prompts)==26 and len(math)==78
    for c in math:
        i=int(c['code'][1:])
        assert f'<h2 id="m{i:02}">' in read('../Math/Returns.md')
        c['url']='Studio/Math/Returns.md#'+c['code'].lower()
        if c['stage']=='recall':c['question']=prompts[i-1]+' '+c['question']
        if c['code']=='M01' and c['stage']=='transfer':
            c['question']+=' PICK is the position where the model gives its choice.'
    for n,title,url,*qa in rows('seminar'):
        i=int(n);code=f'S{i:02}'
        if not url.startswith('https://'):url='https://arxiv.org/abs/'+url
        add(code,title,url,'seminar',[i,i+2,i+7],list(zip(qa[::2],qa[1::2])))
        seminar.append(dict(week=i,title=title,url=url,code=code))
    sources=list(csv.DictReader(io.StringIO(read('../Refusal/sources.csv'))))
    for j,(n,source,title,*qa) in enumerate(rows('refusal'),1):
        i=int(n);code=f'R{j:02}'
        url=sources[int(source)]['url'] if source.isdigit() else posixpath.normpath('Studio/Refusal/'+source)
        if not source.isdigit():assert (here.parent.parent/url).is_file()
        add(code,title,url,'refusal',[i,i+2,i+7],list(zip(qa[::2],qa[1::2],strict=True)))
        if code=='R11':cards[-2]['url']='Studio/Refusal/Descendants.md#selection'
        seminar.append(dict(week=i,title=title,url=url,code=code))
    paired=list(csv.DictReader(io.StringIO(read('../Reading/Multimodal/sources.csv'))))
    for j,(n,title,*qa) in enumerate(rows('../Reading/Multimodal/returns'),1):
        a,b=[r for r in paired if int(r['walk'])==j]
        assert a['guide']==b['guide'] and a['side']=='A' and b['side']=='B'
        i=int(n);code=f'MM{j:02}';url='Studio/Reading/Multimodal/'+a['guide']
        add(code,title,url,'multimodal',[i,i+2,i+7],list(zip(qa[::2],qa[1::2],strict=True)))
        task='Compare '+a['title']+' with '+b['title']+'.'
        seminar.append(dict(week=i,title=title,url=url,code=code,topic='Multimodal pair',task=task))
    guides={}
    for book in 'AGXL':
        for row in csv.DictReader(io.StringIO(read('../Reading/'+book+'.csv'))):
            k=row.pop('id')
            assert k not in guides and k.startswith(book) and row['link_id'] in readings and row['link_id']!=k,k
            assert all(row.values()) and row['access'] in ('located','partial','course-only'),k
            assert all(len(row[f])>22 for f in ('forecast','reasoning','example','challenge')),k
            guides[k]=row
    assert set(guides)==set(readings)
    access=list(csv.DictReader(io.StringIO(read('../Reading/access.csv'))))
    assert {r['id']:r['assigned_url'] for r in access}=={k:r['url'] for k,r in readings.items()}
    for row in csv.DictReader(io.StringIO(read('../Reading/supplement.csv'))):
        guides[row['id']].update(document=row['document'],note=row['note'])
    for row in csv.DictReader(io.StringIO(read('../Reading/Walkthroughs/sources.csv'))):
        if row['id'] in guides:
            guides[row['id']]['walk']=next((here.parent/'Reading/Walkthroughs').glob(row['walk']+'-*.md')).name
    for n,path,title,sub in rows('labs'):
        labs.append(dict(week=int(n),path=path,title=title,sub=sub,course=path.split('/')[0]))
    methods = method_exercises()
    notebooks = notebook_downloads(labs, methods)
    assert len(labs)==98 and len(cards)==len({c['id'] for c in cards})==954
    assert len({l['path'] for l in labs})==len(labs)
    for l in labs:
        assert 0<=l['week']<=60
        assert (here.parent/l['course']/'README.md').is_file(),l
    cards.sort(key=lambda c:(c['week'],{'transfer':0,'change':1,'recall':2}[c['stage']]))
    trials=json.loads(read('trials.json'))
    assert len(trials)==len({t['id'] for t in trials})
    for t in trials:
        assert len(t['questions'])==3 and all(y in (0,1) and q and reason for q,y,reason in t['questions'])
        assert (here.parent/t['source']).is_file()
    topics,flat=runpy.run_path(str(here/'memory.py'))['compile_memory'](cards)
    save('../Landmarks/Anki.tsv',flat)
    original=json.loads(read('../../Original/sources.json'))
    assert original['rev']==raw['revision'] and len(original['blocks'])==12
    blocks=[p.removeprefix('research_track/') for p in original['blocks']]
    paired={k:t['assignment_ids'] for k,t in targets.items() if len(t['assignment_ids'])>1}
    atlas=runpy.run_path(str(here.parent/'Atlas/build.py'))['atlas']()
    practicals,guide=runpy.run_path(str(here/'practicals.py'))['menu'](labs,atlas)
    save('../Research/Practicals.md',guide)
    data=dict(practicals=practicals,blocks=blocks,paired=paired,topics=topics,trials=trials,essays=runpy.run_path(str(here/'essays.py'))['articles'](),atlas=atlas,rev=raw['revision'],weeks=list(weeks.values()),units=units,readings=readings,cards=cards,
              examples=examples,labs=labs,methods=methods,notebooks=notebooks,seminar=seminar,guides=guides)
    assert list(weeks)==[f'W{i:02}' for i in range(1,61)]
    import numpy as np
    with np.load(here.parent/'Vision/tape.npz') as tape:
        z=tape['factorial'].mean(-2)
        i=np.arange(8)
        data['bench']=dict(names=tape['names'].tolist(),y=(z[:,i,i]-z[:,i,(i+1)%8]).tolist())
    data['scenes']=runpy.run_path(str(here/'positions.py'))['scenes']()
    data['mix']=runpy.run_path(str(here/'mixdesk.py'))['mixdesk']()
    data['visibility']=runpy.run_path(str(here/'visibilityview.py'))['visibility']()
    data['games']=runpy.run_path(str(here/'players.py'))['games']()
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=cards[0].keys(),lineterminator='\n');w.writeheader();w.writerows(cards)
    save('reviews.csv',out.getvalue())
    save('../../STUDY.html',read('template.html').replace('/*LABMENU*/',read('labs.html')).replace('/*WEEKS*/',read('weeks.html')).replace('/*LIBRARY*/',read('library.html')).replace('/*ESSAYS*/',read('essays.html')).replace('/*FORECASTS*/',read('forecasts.html')).replace('/*ATLAS*/',read('atlas.html')).replace('/*GUIDES*/',read('guides.html')).replace('/*MEMORY*/',read('memory.html')).replace('/*TRIALS*/',read('trials.html')).replace('/*BENCH*/',read('bench.html')+'\n'+read('players.html')+'\n'+read('positions.html')+'\n'+read('witness.html')+'\n'+read('mixdesk.html')+'\n'+read('visibilityview.html')).replace('/*COURSE*/',json.dumps(data,ensure_ascii=False).replace('</','<\\/')))
    print('Snapshot',raw['revision'],'· 60 weeks · 213 readings · 732 core + 108 seminar + 69 refusal + 45 multimodal returns ·',len(labs),'labs')
if __name__=='__main__':build()
