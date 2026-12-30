"""Re-run the offline checks, isolating course-local Python imports."""
from pathlib import Path
import argparse, sys, os, subprocess, time
ROOT=Path(__file__).resolve().parent

CASES=[
    'Atlas/build.py --check','Desk/build.py --check','Desk/check_links.py',
    'Acoustics/check.py','Contrasts/check_report.py',
    'Reading/Multimodal/checks.py','Reading/Walkthroughs/checks.py',
    'Votes/witness.py','Equity/certify.py','Equity/check_orders.py','Parameters/checks.py',
    'Refusal/Provenance/verify.py','Refusal/Evaluation/check.py',
    'Research/defense.py --check','Crossed/heads.py','Crossed/calibrate.py --held',
    'Coalitions/gates.py','Coalitions/separate.py','Coalitions/analysis_game.py',
    'Lexicon/guard.py','Paths/checks.py', 'Spatial/analysis.py', '../Original/check.py',
    'Lexicon/guard.py --panel main','Lexicon/audit8.py', 'Lexicon/bank.py --panel main','Lexicon/grade.py','Lexicon/contrast.py',
    'Pets/integrity.py all','Mixtures/mix.py','Placement/freeze.py','Order/scoring.py primary'
]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser',action='store_true',help='Also run local UI tests with Playwright and Chromium')
    parser.add_argument('--verbose',action='store_true',help='Print the experiment logs')
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             HF_HUB_OFFLINE='1',MPLBACKEND='Agg',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    cases=list(CASES)
    cases.extend(p.relative_to(ROOT).as_posix() for p in sorted(ROOT.rglob('test*.py'))
                 if not any(k.startswith('.') for k in p.relative_to(ROOT).parts) and p.name!='test_ui.py')
    if args.browser:cases.append('Desk/test_ui.py')
    if not (ROOT / 'Microscope/block.npz').exists():
        # Leave all input checks and the synthetic Precision tests enabled.
        for test in ('test_block.py', 'test_donors.py', 'test_freestanding.py'):
            cases.remove('Microscope/' + test)
            print('Skipped Microscope/' + test + ' until the local CLIP block is prepared.')
        print('Precision also skips only test_real_effects. See Studio/Microscope/README.md.')
    errors=[]
    for i,job in enumerate(cases,1):
        file,*extra=job.split()
        path=ROOT/file
        t=time.monotonic()
        result=subprocess.run([sys.executable,path.name,*extra],cwd=path.parent,env=env,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
        if result.returncode:errors.append(job)
        if args.verbose or result.returncode:print(result.stdout,flush=True)
        status='failed' if result.returncode else 'passed'
        print(f'{i:02}/{len(cases)}  {status}   {job}   {time.monotonic()-t:.1f}s',flush=True)
    if errors:raise SystemExit('Recheck '+', '.join(errors))
    print(f'{len(cases)} offline checks passed. Run verify.py --all separately for the notebook keys.')

if __name__=='__main__':main()
