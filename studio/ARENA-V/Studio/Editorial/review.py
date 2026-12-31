"""Generate proposed guide changes in memory. Use --write to save a diff here. Never edits the source checkout."""
from pathlib import Path
import sys,json,difflib,hashlib
import numpy as np
from scipy.optimize import linprog
here=Path(__file__).resolve().parent
edits={
4:[('What extra comparison would tell these effects apart?', 'What fixed-volume comparison would make you retract a repetition effect?')],
9:[('Why do these two lines reach 99%, when the alarm catches 80% of all mistakes?', 'Of 451 first mistakes, 288 of the matched 291 rang. Given 80% overall, did most others escape?')],
10:[('So hardly any of it is about this witness.', 'Could one multiplier fit both shown rows? What about one per scene?')],
11:[('So how do the others do it? Mostly through the five.', 'Does leaving the five unswapped keep their outputs fixed?'),
    ('The name "in-context learning" hides that.', 'Could a fixed blend of rule and lookup give 59% twice?')],
12:[('what does the honest Qwen get on any two bills, and what on the same bill?', 'Predict across and within bills. Must the two lotteries agree within bills?')]}
def compare(R):
    table=json.loads((R/'B11/results/W54_compare.json').read_text())
    rows=('induction','task')
    src=table['looked up']
    cols=[[src['average'][r],table[r]['few-shot'],src['same words'][r]] for r in rows]
    y=np.array([src['two ways'][r] for r in rows])
    A=np.array(cols)
    for k in (2,3):
        diff=np.r_[A[:,:k],-A[:,:k]]
        res=linprog([0]*k+[1],A_ub=np.c_[diff,-np.ones(4)],b_ub=np.r_[y,-y],
                    A_eq=[[1]*k+[0]],b_eq=[1])
        assert res.success and res.fun>.16
        print('W54 endpoint columns',k,res.x[:-1],'minimax miss (pp)',100*res.fun)
    data=json.loads((R/'B04/results/W17b.json').read_text())['PCA']
    for group,d in data.items():
        row,=[r for r in d.values() if isinstance(r,dict) and r['numbers']==[216,216]]
        print('W17b',group,d['states'],row['right words']['mean'])
def run(R):
    snap=json.loads((here.parent/'Desk/snapshot.json').read_text())
    for path,entry in snap['files'].items():
        if path.endswith('weeks.json'):
            assert json.loads((R.parent.parent/path).read_text(encoding='utf-8'))==entry['data'],path
    compare(R)
    lines=[]
    for b,pairs in edits.items():
        name=f'research_track/blocks/B{b:02}/README.md'
        before=(R.parent.parent/name).read_text(encoding='utf-8')
        after=before
        for old,new in pairs:
            assert after.count(old)==1,old
            after=after.replace(old,new)
        lines.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/'+name,'b/'+name,n=2))
    # Match Git's diff.suppressBlankEmpty when storing blank context lines.
    diff=''.join('\n' if line == ' \n' else line for line in lines)
    dest=here/'proposed.patch'
    if '--write' in sys.argv:dest.write_text(diff,encoding='utf-8',newline='\n')
    else:assert diff==dest.read_text(encoding='utf-8')
    print('All 12 week maps equal. Six candidate replacements in five guides.')
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
