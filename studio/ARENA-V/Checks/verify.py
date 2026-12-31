"""Offline checks for the 28 December review. Run with Python 3.12 and assertions enabled."""
import ast, math, re, sys, os, subprocess, csv
from pathlib import Path
if not __debug__: raise RuntimeError("Run without -O")
checks=Path(__file__).resolve().parent
root=checks.parent
data=ast.parse((checks/'audit.py').read_text(encoding='utf-8'))
pairs=ast.literal_eval(next(i.value for i in data.body if isinstance(i,ast.Assign) and i.targets[0].id=='pairs'))
table=(root/'Notes/02-ICL.md').read_text(encoding='utf-8')
rows=[x for x in table.splitlines() if re.match(r'\| T[14] [IL] [13]%',x)]
assert len(rows)==len(pairs)==8
for row in rows:
 label,*cells=row.split('|')[1:-1]
 assert len(cells)==5
 for (a,b,c,d),cell in zip(pairs[label.replace(' ','').strip('%')],cells,strict=True):
  p,z=map(float,cell.split('/'))
  val=math.log(c*(1000-d)*b*(1000-a)/(d*(1000-c)*a*(1000-b)))
  assert abs(val-z)<=.000501 and abs((c-d-a+b)/10-p)<.00001
print('ICL: all 40 displayed contrasts match.')
# Reconstruct the grouped publisher example from rounded cell values.
for q,ratio in [(1,1.071),(.75,1.081),(1.665/3.29,1.094)]:
 a,b,c,d=-.77+3.29*q,-.77,-1,-4.21
 assert abs((a+b-c-d)/(a-b+c-d)-ratio)<.00051
 assert abs(b-d-3.44)<1e-10
assert abs((3.29*q+3.21)/6.50-.75)<1e-10
assert {92+57-2*j for j in range(58)}==set(range(35,150,2))
# Enumerate the tiny blind case independently.
gains=[w-l for w in range(5) for l in range(3) if 0<=6-w-l<=10]
assert (min(gains),max(gains))==(-2,4)
# The use of g(x) = x + t max(0,x-90) reverses the sign at t = 69/31.
def change(t):
 g=lambda x:x+t*max(0,x-90)
 return g(99.3)-g(96.2)-g(82.1)+g(72.1)
assert change(2)<0<change(3) and abs(change(69/31))<1e-10
with (root/'substitutions.csv').open(encoding='utf-8-sig',newline='') as f:
 slots=list(csv.DictReader(f))
 assert len({(i['path'],i['slot']) for i in slots})==len(slots)
 assert all(all(i[k] for k in ('displace','predict','keep','key','rival','matched_test','uncertainty_unit','stop_rule')) for i in slots[:6])
briefs=(root/'HANDOFF.md').read_text(encoding="utf-8")
notes=[2,3,9,8,4,13]
assert len(slots)==12 and [x['status'] for x in slots]==['challenge']*6+['extension']*6
for rank,(row,chapter) in enumerate(zip(slots[:6],notes,strict=True),start=1):
 assert str(rank)==row['rank']
 sec=briefs.split('## '+str(rank)+' · ')[1].split('\n## ')[0]
 for key in ('week','path','locator','dependency','displace','predict','keep','key','rival','matched_test','uncertainty_unit','stop_rule','evidence'):
  assert row[key] in sec,(rank,key)
 note,=(root/'Notes').glob(f"{chapter:02}-*.md")
 assert '> '+row['predict'] in note.read_text(encoding="utf-8")
 assert row['evidence'].endswith('/'+row['path'])
print('Substitutions: 6 matched challenges, 6 extensions and no duplicate path and slot.')
# Recover the two-snapshot update from both forms.
for decay in (.6,.1,.9):
 for evidence in (-3,1,7):
  obs=lambda t:4+(1-decay**t)*evidence
  assert abs(obs(4)-(obs(2)+(decay+decay**2)*(obs(2)-obs(1))))<1e-12

tests=['audit', 'b11crit', 'bills', 'billstest', 'camera', 'competition', 'defenses', 'diagnosis', 'exhibit', 'focus', 'icl', 'lessons', 'looks', 'map', 'mirror', 'monitor', 'monitors', 'pca', 'policy', 'referee', 'replay', 'returns', 'review', 'split', 'tiles', 'transfer', 'trial', 'upstream', 'vision', 'widths', 'windows', 'witness']
tests += ['pairing','info','graph','learn','equiv','support','crossed','judgebudget','ref56','gallery']
assert len(tests)==len(set(tests))==42
for k in tests:
 r=subprocess.run([sys.executable,'-I',str(checks/(k+'.py'))],capture_output=True,encoding='utf8',env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
 if r.returncode: raise RuntimeError(k+'\n'+r.stderr)
 if '--show' in sys.argv and r.stdout: print(r.stdout.strip())
 print(k,'OK')
print(len(tests),'check programs passed. No model or course rerun.')
