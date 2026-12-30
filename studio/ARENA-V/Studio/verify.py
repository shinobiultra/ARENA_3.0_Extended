"""Offline smoke tests. Run in a disposable kernel. Does not save notebook outputs."""
import argparse, os, sys, time, subprocess
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
os.chdir(root)
def main():
    if not __debug__:raise SystemExit('Run without -O or PYTHONOPTIMIZE.')
    os.environ['PYTHONUTF8']='1'
    parser=argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--all', action='store_true', help='Execute each prepared solution in its own kernel.')
    mode.add_argument('--notebooks-only', action='store_true', help='Check notebook files without running their code or the companion checks.')
    args = parser.parse_args()
    labs = [line.split('|')[1] for line in Path('Desk/labs.txt').read_text(encoding='utf-8').splitlines()]
    pairs = [(Path(name+'.ipynb'), Path(name+'-solutions.ipynb')) for name in labs]
    methods = sorted(Path('Methods/exercises').glob('*.ipynb'))
    pairs.extend((p, Path('Methods/solutions') / p.name) for p in methods)
    assert len(labs) == len(set(labs)) == 98 and len(methods) == 16, 'Expected 98 labs and 16 Methods pairs'
    inventory = {p for p in Path('.').rglob('*.ipynb') if not any(k.startswith('.') for k in p.parts)}
    assert inventory == {p for pair in pairs for p in pair}, 'Unexpected or missing notebook counterpart'
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1')
    tasks = executed = 0
    for starter_path, solution_path in pairs:
        for path in (starter_path, solution_path):
            nb=nbformat.read(path,4)
            nbformat.validate(nb)
            assert all(not c.get('outputs') and c.get('execution_count') is None for c in nb.cells), path
            for cell in nb.cells:
                if cell.cell_type=='code':
                    compile(cell.source,str(path),'exec')
            cells=[c.source for c in nb.cells if c.cell_type=='code']
            if path == starter_path:
                starter=cells
            else:
                for x,y in zip(starter,cells,strict=True):
                    if x==y: continue
                    assert 'NotImplementedError' in x or 'R = ...' in x
                    assert 'NotImplementedError' not in y
                    tasks+=1
        print('valid', starter_path, flush=True)
        if args.all:
            if solution_path.parent == Path('Microscope') and not Path('Microscope/block.npz').exists():
                print('Skipped execution of', solution_path, 'until you prepare the block in Studio/Microscope/README.md.')
                continue
            t=time.monotonic()
            NotebookClient(nb,timeout=240,kernel_name='python3',allow_errors=False).execute(cwd=str(root/solution_path.parent))
            executed += 1
            print('executed', solution_path, round(time.monotonic()-t, 2), 'seconds', flush=True)
    print('Verified', len(pairs), 'pairs,', tasks, 'exercise code cells')
    if args.all:
        print('Executed', executed, 'of', len(pairs), 'solution notebooks.')
    if args.notebooks_only:
        return
    subprocess.run([sys.executable,'Fairness/test_exposure_audit.py'],check=True)
    subprocess.run([sys.executable,'Desk/build.py','--check'],check=True)
    subprocess.run([sys.executable,'Fairness/bbq_age_solution.py'],check=True)
    subprocess.run([sys.executable,'Binding/Cluster/test_study.py'],check=True)
if __name__=='__main__':main()
