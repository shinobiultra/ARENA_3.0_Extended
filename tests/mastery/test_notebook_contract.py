"""Independent learner-surface, generation, and CPU execution checks."""
import copy
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

import nbformat
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
LESSON = ROOT / 'mastery_hub/units/u02_optimization/lesson.py'
GENERATOR = ROOT / 'scripts/build_mastery_notebooks.py'


@pytest.fixture(autouse=True)
def run_from_repository_root(monkeypatch):
    """The setup cell finds the repository from the working directory, as a learner's kernel does."""
    monkeypatch.chdir(ROOT)


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canonical_contract():
    lesson = load(LESSON)
    for kind in ('exercises', 'solutions'):
        cells = lesson.build_cells(kind)
        assert cells == lesson.build_cells(kind)
        notebook = nbformat.v4.new_notebook(cells=[nbformat.from_dict(c) for c in cells])
        nbformat.validate(notebook)
        ids = [c['id'] for c in cells]
        assert len(ids) == len(set(ids))
        text = '\n'.join(c['source'] for c in cells)
        for phrase in ('0.405', 'Try it yourself', 'Falsify', 'Make a prediction first:',
                       'zero learning rate', 'fixed optimum', 'rotation', 'noise', 'Held-out Quiz',
                       'Read first', 'In this section you will:', 'Bonus'):
            assert phrase in text
        assert 'FILL_' not in text
        for retired in ('analytic_toy', 'evidence_class', 'commit_prediction', 'reveal_prediction',
                        'WORKED_DEMONSTRATION', 'portable_record', 'arena_ext.mastery.challenges',
                        'arena_ext.mastery.records', 'arena_ext.mastery.catalog', 'docs/', 'acceptance'):
            assert retired not in text, retired
        for question in ('Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6'):
            assert f'## {question}.' in text and f'Reveal - {question}' in text
        definitions = [c for c in cells if 'exercise-definition' in c['metadata'].get('tags', [])]
        assert len(definitions) == 5
        for definition in definitions:
            index = cells.index(definition)
            assert 'exercise-test' in cells[index + 1]['metadata']['tags']
        assert text.count('<summary>Solution') == 5
        assert text.count('Expected output') == 5
        assert text.count('Difficulty:') == 5 and text.count('You should spend up to') >= 6
        if kind == 'exercises':
            assert sum('raise NotImplementedError' in c['source'] for c in definitions) == 5
        else:
            assert all('raise NotImplementedError' not in c['source'] for c in definitions)
    with pytest.raises(ValueError):
        lesson.build_cells('other')


def execute_cells(cells, fill_solutions=False):
    namespace = {'__name__': '__main__', '__executed_sources__': []}
    for index, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            source = cell['source']
            if fill_solutions and 'exercise-definition' in cell['metadata'].get('tags', []):
                source = re.search(r'<summary>Solution</summary>.*?```python\n(.*?)\n```',
                                   cells[index - 1]['source'], flags=re.S).group(1)
                assert source == cell['metadata']['reference_answer']
            namespace['__executed_sources__'].append(source)
            exec(compile(source, '<notebook-cell>', 'exec'), namespace)
    return namespace


def test_solution_and_completed_learner_semantics():
    lesson = load(LESSON)
    for kind in ('solutions', 'exercises'):
        ns = execute_cells(lesson.build_cells(kind), fill_solutions=(kind == 'exercises'))
        assert len(ns['signature_figure'].axes) == 3
        assert ns['controls']['zero learning rate']
        assert ns['controls']['fixed optimum']
        assert ns['controls']['rotation']
        assert ns['controls']['noise reproducibility']
        assert ns['controls']['unstable step']
        # Exact independent scalar recurrence over a non-axis-aligned eigensystem.
        H = ns['quadratic_hessian'](0.8, 4.0, 23.0)
        result = ns['simulate_student'](H, [0.3, -0.7], 0.07, 0.4, 13)
        x, v = np.array([0.3, -0.7]), np.zeros(2)
        for k in range(13):
            v = 0.4 * v + H @ x
            x = x - 0.07 * v
            np.testing.assert_allclose(result['states'][k+1], x, atol=1e-14)
        assert ns['quiz'].questions.keys() == {'Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6'}
        assert ns['q3_steps'] == 27 and ns['q6_ratio'] == pytest.approx(346 / 58)


def test_generator_read_only_check_and_output_preservation(tmp_path):
    generator = load(GENERATOR)
    assert set(generator.OUTPUTS) == {'exercises', 'solutions'}
    assert all(path.parent == ROOT / 'mastery_hub/units/u02_optimization' for path in generator.OUTPUTS.values())
    canonical = generator.make_notebook('solutions')
    executed = copy.deepcopy(canonical)
    code = next(c for c in executed.cells if c.cell_type == 'code')
    code.execution_count = 1
    code.outputs = [nbformat.v4.new_output('stream', name='stdout', text='preserve execution\n')]
    target = tmp_path / 'solutions.ipynb'
    nbformat.write(executed, target)
    before = target.read_bytes()
    assert generator.synchronize(target, canonical, check=True)
    assert target.read_bytes() == before
    assert generator.synchronize(target, canonical, check=False)
    assert target.read_bytes() == before
    drifted = copy.deepcopy(canonical)
    drifted.cells[0].source += '\nDRIFT'
    nbformat.write(drifted, target)
    before = target.read_bytes()
    assert not generator.synchronize(target, canonical, check=True)
    assert target.read_bytes() == before


def test_committed_notebooks_match_and_check_is_read_only():
    before = {p: p.read_bytes() for p in (ROOT / 'mastery_hub/units/u02_optimization').glob('*.ipynb')}
    result = subprocess.run([sys.executable, str(GENERATOR), '--check'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(before) == 2
    assert all(p.read_bytes() == content for p, content in before.items())


def test_completed_learner_fresh_cpu_kernel(tmp_path):
    """Actually execute completed student cells from dropdowns in a fresh kernel."""
    from nbclient import NotebookClient
    from jupyter_client import AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    cells = load(LESSON).build_cells('exercises')
    for index, cell in enumerate(cells):
        if 'exercise-definition' in cell['metadata'].get('tags', []):
            cell['source'] = re.search(
                r'<summary>Solution</summary>.*?```python\n(.*?)\n```',
                cells[index - 1]['source'], flags=re.S).group(1)
    notebook = nbformat.v4.new_notebook(cells=[nbformat.from_dict(c) for c in cells])
    kernel = tmp_path / 'mastery-cpu'
    kernel.mkdir()
    (kernel / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'Mastery CPU', 'language': 'python'}))
    manager = KernelSpecManager(kernel_dirs=[str(tmp_path)])
    client = NotebookClient(notebook, timeout=120, startup_timeout=20, kernel_name='mastery-cpu',
                            resources={'metadata': {'path': str(ROOT)}})
    client.km = AsyncKernelManager(kernel_name='mastery-cpu', kernel_spec_manager=manager)
    executed = client.execute()
    nbformat.validate(executed)
    code_cells = [c for c in executed.cells if c.cell_type == 'code']
    assert all(c.execution_count is not None for c in code_cells)
    assert not any(o.output_type == 'error' for c in code_cells for o in c.outputs)
    assert any('image/png' in o.get('data', {}) for c in code_cells for o in c.outputs)
    outputs = ''.join(o.get('text', '') for c in code_cells for o in c.outputs)
    assert 'The written key matches these runs.' in outputs


def run_exercise_test(wrong_name, wrong_source):
    """Run one exercise's test against a learner function written to be wrong; return the exception."""
    cells = load(LESSON).build_cells('exercises')
    namespace = {'__name__': '__main__'}
    for index, cell in enumerate(cells):
        tags = cell['metadata'].get('tags', [])
        if cell['cell_type'] != 'code':
            continue
        if 'exercise-definition' in tags:
            solution = re.search(r'<summary>Solution</summary>.*?```python\n(.*?)\n```',
                                 cells[index - 1]['source'], flags=re.S).group(1)
            name = re.match(r'def (\w+)', solution).group(1)
            exec(compile(wrong_source if name == wrong_name else solution, '<cell>', 'exec'), namespace)
        elif 'exercise-test' in tags:
            if wrong_name in cells[index - 1]['source'] or 'def ' + wrong_name in wrong_source and \
                    re.match(r'def (\w+)', cells[index - 1]['source']) and \
                    re.match(r'def (\w+)', cells[index - 1]['source']).group(1) == wrong_name:
                try:
                    exec(compile(cell['source'], '<test>', 'exec'), namespace)
                except Exception as error:  # noqa: BLE001 - the wrong variant is expected to fail
                    return error
                return None
            exec(compile(cell['source'], '<test>', 'exec'), namespace)
        else:
            exec(compile(cell['source'], '<cell>', 'exec'), namespace)
        if cell['metadata'].get('tags') == ['signature-result']:
            break
    return None


def test_exercise_2_test_rejects_the_one_minus_beta_convention():
    wrong = """def heavy_ball_step(x, v, H, eta, beta, noise):
    v_next = beta * np.asarray(v) + (1 - beta) * (H @ np.asarray(x) + np.asarray(noise))
    return np.asarray(x) - eta * v_next, v_next"""
    assert isinstance(run_exercise_test('heavy_ball_step', wrong), AssertionError)


def test_exercise_5_test_rejects_the_unrotated_start():
    wrong = """def rotate_experiment(H, x0, rotation_deg):
    angle = np.deg2rad(rotation_deg)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return R @ H @ R.T, np.asarray(x0)"""
    assert isinstance(run_exercise_test('rotate_experiment', wrong), AssertionError)


def test_exercise_tests_accept_the_solutions():
    assert run_exercise_test('no_such_function', '') is None


def test_quiz_key_matches_live_runs_and_scorer_grades_it_fully():
    ns = execute_cells(load(LESSON).build_cells('solutions'))
    quiz = ns['quiz']
    full = {'Q1': 'same', 'Q2': 'C < B < A < D', 'Q3': 'c', 'Q4': 'd', 'Q5': 'd', 'Q6': 'c'}
    assert sum(r.points for r in quiz.grade(full)) == sum(r.out_of for r in quiz.grade(full)) == 22
    assert ns['q1_word'] == 'same' and ns['q3_steps'] == 27 and ns['q3_base'] == 26
    assert ns['q4_ratio'] == pytest.approx(3.84, abs=0.01) and ns['q5_edge'] == pytest.approx(0.4222, abs=1e-4)
    assert [ns['q6_curves'][k][2:] for k in (9, 100)] == [(31, 14), (346, 58)]
    # A wrong answer to each question loses points.
    wrong = {'Q1': 'higher', 'Q2': 'D < A < B < C', 'Q3': 'a', 'Q4': 'a', 'Q5': 'a', 'Q6': 'a'}
    assert all(r.points == 0 for r in quiz.grade(wrong) if r.question != 'Q2')
