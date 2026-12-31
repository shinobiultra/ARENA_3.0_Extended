"""Independent learner-surface, generation, and CPU execution checks."""

import ast
import copy
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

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
    assert spec and spec.loader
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
        for phrase in (
            '0.405',
            'Try it yourself',
            'Falsify',
            'Make a prediction first:',
            'zero learning rate',
            'fixed optimum',
            'rotation',
            'noise',
            'Held-out Quiz',
            'Read first',
            'In this section you will:',
            'Bonus',
        ):
            assert phrase in text
        assert 'FILL_' not in text
        for retired in (
            'analytic_toy',
            'evidence_class',
            'commit_prediction',
            'reveal_prediction',
            'WORKED_DEMONSTRATION',
            'portable_record',
            'arena_ext.mastery.challenges',
            'arena_ext.mastery.records',
            'arena_ext.mastery.catalog',
            'docs/',
            'acceptance',
        ):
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
        assert text.count('Difficulty:') == 6 and text.count('You should spend up to') >= 6
        if kind == 'exercises':
            assert sum('raise NotImplementedError' in c['source'] for c in definitions) == 5
        else:
            assert all('raise NotImplementedError' not in c['source'] for c in definitions)
    with pytest.raises(ValueError):
        lesson.build_cells('other')


def answer_above(cells, index):
    match = re.search(
        r'<summary>Solution</summary>.*?```python\n(.*?)\n```',
        cells[index - 1]['source'],
        flags=re.DOTALL,
    )
    assert match, f"Missing Solution dropdown before cell {index}"
    return match.group(1)


def run_cell(source, namespace):
    """Run only code authored in this repository's quadratic lesson."""
    exec(compile(source, '<notebook-cell>', 'exec'), namespace)  # noqa: S102


def execute_cells(cells, fill_solutions=False):
    namespace = {'__name__': '__main__'}
    worked = load(LESSON).build_cells('solutions') if fill_solutions else []
    for index, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            source = cell['source']
            if fill_solutions and 'exercise-definition' in cell['metadata']['tags']:
                source = answer_above(cells, index)
                assert source == worked[index]['source']
            run_cell(source, namespace)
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
            np.testing.assert_allclose(result['states'][k + 1], x, atol=1e-14)
        assert ns['quiz'].questions.keys() == {'Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6'}
        assert ns['q3_steps'] == 27 and ns['q6_ratio'] == pytest.approx(346 / 58)


def test_generator_read_only_check_and_output_preservation(tmp_path):
    generator = load(GENERATOR)
    assert set(generator.OUTPUTS) == {'exercises', 'solutions'}
    assert all(
        path.parent == ROOT / 'mastery_hub/units/u02_optimization'
        for path in generator.OUTPUTS.values()
    )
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
    before = {p: p.read_bytes() for p in load(GENERATOR).OUTPUTS.values()}
    result = subprocess.run(
        [sys.executable, str(GENERATOR), '--check'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(before) == 2
    assert all(p.read_bytes() == content for p, content in before.items())


def test_focused_u02_includes_app_notebooks_and_numerical_checks():
    command = ROOT / 'infrastructure/extension/focused_tests.py'
    result = subprocess.run(
        [sys.executable, str(command), 'u02', '--list'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    targets = result.stdout.splitlines()
    assert set(targets) == {
        'tests/mastery/test_optimizer_lab.py',
        'tests/mastery/test_notebook_contract.py',
        'tests/mastery/test_quadratic.py',
        'tests/mastery/test_plots.py',
    }
    assert all((ROOT / path).is_file() for path in targets)


@pytest.mark.parametrize("figure", range(5))
def test_check_rejects_each_missing_solution_figure(figure, tmp_path, monkeypatch):
    generator = load(GENERATOR)
    book = nbformat.read(generator.OUTPUTS['solutions'], as_version=4)
    figures = [
        cell
        for cell in book.cells
        if cell.cell_type == 'code' and any('image/png' in o.get('data', {}) for o in cell.outputs)
    ]
    assert len(figures) == 5
    damaged = figures[figure]
    damaged.outputs = [o for o in damaged.outputs if 'image/png' not in o.get('data', {})]
    target = tmp_path / 'solutions.ipynb'
    nbformat.write(book, target)
    before = target.read_bytes()
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    monkeypatch.setattr(generator, "OUTPUTS", {"solutions": target})
    assert generator.main(["--check"]) == 1
    assert target.read_bytes() == before


def test_saved_notebooks_require_ordered_solutions_and_blank_exercises():
    generator = load(GENERATOR)
    for kind, path in generator.OUTPUTS.items():
        book = nbformat.read(path, as_version=4)
        generator.verify_outputs(book, kind)
        first = next(c for c in book.cells if c.cell_type == 'code')
        first.execution_count = 2
        with pytest.raises(ValueError):
            generator.verify_outputs(book, kind)
        first.execution_count = 1 if kind == 'solutions' else None
        first.outputs = [nbformat.v4.new_output('error', ename='Oops', evalue='', traceback=[])]
        with pytest.raises(ValueError):
            generator.verify_outputs(book, kind)


def test_saved_figure_must_be_a_valid_png():
    generator = load(GENERATOR)
    book = nbformat.read(generator.OUTPUTS['solutions'], as_version=4)
    image = next(
        o.data for c in book.cells for o in c.get('outputs', []) if 'image/png' in o.get('data', {})
    )
    image['image/png'] = 'bm90IGEgcG5n'
    with pytest.raises(ValueError, match="Invalid PNG"):
        generator.verify_outputs(book, 'solutions')


def test_completed_learner_fresh_cpu_kernel(tmp_path):
    """Actually execute completed student cells from dropdowns in a fresh kernel."""
    from jupyter_client import AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    cells = load(LESSON).build_cells('exercises')
    for index, cell in enumerate(cells):
        if 'exercise-definition' in cell['metadata'].get('tags', []):
            cell['source'] = answer_above(cells, index)
    notebook = nbformat.v4.new_notebook(cells=[nbformat.from_dict(c) for c in cells])
    kernel = tmp_path / 'mastery-cpu'
    kernel.mkdir()
    (kernel / 'kernel.json').write_text(
        json.dumps(
            {
                'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                'display_name': 'Mastery CPU',
                'language': 'python',
            }
        )
    )
    manager = KernelSpecManager(kernel_dirs=[str(tmp_path)])
    client = NotebookClient(
        notebook,
        timeout=120,
        startup_timeout=20,
        kernel_name='mastery-cpu',
        resources={'metadata': {'path': str(ROOT)}},
    )
    client.km = AsyncKernelManager(kernel_name='mastery-cpu', kernel_spec_manager=manager)
    executed = client.execute()
    nbformat.validate(executed)
    code_cells = [c for c in executed.cells if c.cell_type == 'code']
    assert all(c.execution_count is not None for c in code_cells)
    assert not any(o.output_type == 'error' for c in code_cells for o in c.outputs)
    load(GENERATOR).verify_outputs(executed, 'solutions')
    outputs = ''.join(o.get('text', '') for c in code_cells for o in c.outputs)
    assert 'The written key matches these runs.' in outputs


def reject_wrong_solution(wrong_name, wrong_source, *, match=None):
    cells = load(LESSON).build_cells('exercises')
    namespace = {'__name__': '__main__'}
    for index, cell in enumerate(cells):
        if cell['cell_type'] != 'code':
            continue
        if 'exercise-definition' in cell['metadata']['tags']:
            solution = answer_above(cells, index)
            if solution.startswith(f'def {wrong_name}('):
                run_cell(wrong_source, namespace)
                test = cells[index + 1]
                assert "exercise-test" in test["metadata"]["tags"]
                with pytest.raises(AssertionError, match=match):
                    run_cell(test["source"], namespace)
                return
            run_cell(solution, namespace)
        else:
            run_cell(cell['source'], namespace)
    pytest.fail(f"{wrong_name} was not exercised")


def test_exercise_2_test_rejects_the_one_minus_beta_convention():
    wrong = """def heavy_ball_step(x, v, H, eta, beta, noise):
    v_next = beta * np.asarray(v) + (1 - beta) * (H @ np.asarray(x) + np.asarray(noise))
    return np.asarray(x) - eta * v_next, v_next"""
    reject_wrong_solution('heavy_ball_step', wrong, match=r"1 - beta")


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("quadratic_hessian", "np.deg2rad(rotation_deg)", "np.deg2rad(-rotation_deg)"),
        ("simulate_student", "rng.normal(0.0, noise_std, size=2)", "np.zeros(2)"),
        ("simulate_student", "rng.normal(", "np.random.default_rng(seed).normal("),
        ("simulate_student", "np.random.default_rng(seed)", "np.random.default_rng(12)"),
        ("stability_radius", "abs(root)", "abs(root.real)"),
        ("rotate_experiment", "np.deg2rad(rotation_deg)", "np.deg2rad(-rotation_deg)"),
        ("rotate_experiment", "np.deg2rad(rotation_deg)", "np.deg2rad(37.0)"),
        ("rotate_experiment", "simulate_student(Hr, x0,", "simulate_student(Hr, xr,"),
    ],
)
def test_exercise_checks_reject_plausible_mistakes(name, old, new):
    correct = next(
        c['source']
        for c in load(LESSON).build_cells('solutions')
        if c['source'].startswith(f'def {name}(')
    )
    assert old in correct
    reject_wrong_solution(name, correct.replace(old, new))


def test_exercise_5_test_rejects_the_unrotated_start():
    wrong = """def rotate_experiment(H, x0, rotation_deg):
    angle = np.deg2rad(rotation_deg)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return R @ H @ R.T, np.asarray(x0)"""
    reject_wrong_solution('rotate_experiment', wrong)


def test_quiz_separates_the_blank_predictions_from_the_key():
    for kind in ("solutions", "exercises"):
        cells = load(LESSON).build_cells(kind)
        (index,) = [i for i, c in enumerate(cells) if "quiz-answers" in c["metadata"]["tags"]]
        answers = ast.parse(cells[index]["source"]).body
        assert [ast.unparse(a.targets[0]) for a in answers] == ["my_answers", "my_reasons"]
        assert all(ast.literal_eval(a.value) == {f"Q{i}": "" for i in range(1, 7)} for a in answers)
        assert (
            "**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it."
            in cells[index - 1]["source"]
        )
        assert "half for" not in cells[index - 1]["source"]
        assert cells[index + 1]["cell_type"] == "markdown"
        assert "key is in the next cell" in cells[index + 1]["source"]
        assert "quiz.score(my_answers)" in cells[index + 2]["source"]
        bonus = next(i for i, c in enumerate(cells) if "\n# ☆ Bonus" in c["source"])
        last = next(c for c in reversed(cells[:bonus]) if c['cell_type'] == 'code')
        assert "quiz-key-runs" in last["metadata"]["tags"]


def test_quiz_key_matches_live_runs_and_scorer_grades_it_fully():
    ns = execute_cells(load(LESSON).build_cells('solutions'))
    quiz = ns['quiz']
    full = {'Q1': 'same', 'Q2': 'C < B < A < D', 'Q3': 'c', 'Q4': 'd', 'Q5': 'e', 'Q6': 'b'}
    assert sum(r.points for r in quiz.grade(full)) == sum(r.out_of for r in quiz.grade(full)) == 22
    assert quiz.same_letter_baseline()[1:] == (4, 14)
    assert quiz.questions['Q5'].grade('d')[0] == 0
    assert ns['q1_word'] == 'same' and ns['q3_steps'] == 27 and ns['q3_base'] == 26
    assert ns['q4_ratio'] == pytest.approx(3.84, abs=0.01) and ns['q5_edge'] == pytest.approx(
        0.4222, abs=1e-4
    )
    assert [ns['q6_curves'][k][2:] for k in (9, 100)] == [(31, 14), (346, 58)]
    # A wrong answer to each question loses points.
    wrong = {'Q1': 'higher', 'Q2': 'D < A < B < C', 'Q3': 'a', 'Q4': 'a', 'Q5': 'a', 'Q6': 'a'}
    assert all(r.points == 0 for r in quiz.grade(wrong) if r.question != 'Q2')
