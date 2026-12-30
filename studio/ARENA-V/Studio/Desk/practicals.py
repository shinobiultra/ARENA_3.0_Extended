"""Plan-informed notebook sequences. Keep the offline desk and text edition synchronized."""
from pathlib import Path
HERE=Path(__file__).resolve().parent

def menu(labs,atlas):
    refs={}
    for lab in labs:
        key=lab['course']+str(int(lab['path'].split('/')[1].split('-')[0]))
        assert key not in refs
        refs[key]=lab
    out,seen={},set()
    guide=['# One question, three practicals and an oral defense','',
           'Use **Labs → Research question** in [STUDY.html](../../STUDY.html) for the interactive version. These are suggested investigations with runnable notebooks drawn from across the course. Each is a short way into one of the fourteen longer [syllabus routes](../Atlas/README.md). A lab can serve more than one question. Defend it once, revisit it when a new claim depends on it and preserve the original result.','',
           '**Pick a single question.** Do the first three labs at your own pace. If a method is unfamiliar, use the [PyTorch diagnostic](../Zero/README.md) or [mathematical checks](../Math/README.md) on demand. Do not start the next exercise until you can state a result and what would overturn it. Then record a two-minute answer to the oral question. Choose just one deeper comparison that would improve your answer. Include a relevant paper and make one honest prediction before you look at the next result.','',
           '**How to judge a response.** Name the population and unit. Reconstruct one number. Identify the measurement that could fail. Give a rival and a control that actually distinguishes it. When a result is simulated, mark the assumption doing the work. Finish with one sentence you could sign in a paper. [An example memo](Composite.md) shows the intended scope.','']
    for line in (HERE/'practicals.txt').read_text(encoding='utf-8').splitlines():
        k,name,first,deep,exit,target=line.split('|')
        first,deep=first.split(),deep.split()
        assert len(first)==3 and deep and k not in out
        assert len(set(first+deep))==len(first+deep)
        assert (HERE.parent/(target+'.md')).exists()
        seen.update(first+deep)
        paths=lambda ids:[refs[q]['path'] for q in ids]
        out[k]=dict(name=name,first=paths(first),deep=paths(deep),exam=exit,guide=target)
        guide+=['## '+name,'',atlas['paths'][k]['title'],'']
        for n,i in enumerate(first,1):
            t=refs[i]
            guide.append(str(n)+'. ['+t['course']+' · '+t['title']+'](../'+t['path']+'.ipynb) '+t['sub'])
        guide+=['','**Defense.** '+exit,'','[Read the companion](../'+target+'.md) · '+' · '.join(
               '['+refs[i]['course']+' '+refs[i]['path'].split('/')[1][:2]+'](../'+refs[i]['path']+'.ipynb)' for i in deep),'']
    assert seen=={k for k in refs if refs[k]['course']!='Zero'},set(refs)-seen
    assert list(out)==list(atlas['paths'])
    return out,'\n'.join(guide)
