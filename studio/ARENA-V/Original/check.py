"""Verify the six pinned upstream blobs. Optional fresh CPU notebook execution."""
import argparse, os, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    src=json.loads((ROOT/'sources.json').read_text())
    assert len(src['files'])==6
    for entry in src['files']:
        data=(ROOT/entry['path']).read_bytes()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==entry['blob']
    print('Matched six research_track files at',src['rev'])
    if args.run:
        import nbformat
        from nbclient import NotebookClient
        os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        p=ROOT/'research_track/labs/Five-Experiments_solutions.ipynb'
        nb=nbformat.read(p,4)
        nbformat.validate(nb)
        NotebookClient(nb,timeout=240,kernel_name='python3',allow_errors=False).execute(cwd=str(p.parent))
        print('Five Experiments key ran successfully')
if __name__=='__main__':main()
