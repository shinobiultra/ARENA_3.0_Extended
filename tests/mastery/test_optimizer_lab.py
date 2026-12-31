"""The optimizer lab (u02's companion app): controls, playback, reset, and no writes.

AppTest drives real Streamlit reruns on CPU; it proves behaviour, not browser layout.
"""

import builtins
import io
import json
import os
import re
from pathlib import Path
from time import monotonic

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'mastery_hub/app.py'


def lab():
    return AppTest.from_file(str(LAB), default_timeout=20).run()


def button(at, label):
    return next(item for item in at.button if item.label == label)


def selected_point(at):
    figure = json.loads(at.get('plotly_chart')[0].proto.spec)
    return next(trace for trace in figure['data'] if trace.get('name') == 'Selected step')


def test_lab_opens_with_baseline_controls_and_one_chart():
    at = lab()
    assert not at.exception
    assert at.number_input(key='eta').value == 0.1
    assert at.number_input(key='beta').value == 0.0
    assert at.slider(key='selected_step').value == 0
    assert len(at.get('plotly_chart')) == 1
    assert any('analytic toy' in c.value.lower() for c in at.caption)


def test_every_control_reaches_the_simulation():
    at = lab()
    values = {
        'lambda_min': 2.0,
        'lambda_max': 12.0,
        'angle_deg': 35.0,
        'x0_0': 0.5,
        'x0_1': -0.5,
        'eta': 0.04,
        'beta': 0.4,
        'noise_std': 0.2,
        'seed': 7,
        'steps': 35,
    }
    for key, value in values.items():
        at.number_input(key=key).set_value(value).run()
        assert not at.exception, key
    assert at.slider(key='selected_step').max == 35
    assert 'step 0 of 35' in next(c.value for c in at.caption if 'step 0 of' in c.value)
    # A different learning rate gives a different loss curve.
    at.slider(key='selected_step').set_value(1).run()
    at.radio(key='result_view').set_value('Loss').run()
    slow = selected_point(at)['y']
    at.number_input(key='eta').set_value(0.08).run()
    at.slider(key='selected_step').set_value(1).run()
    assert selected_point(at)['y'] != slow


def test_invalid_settings_show_an_error_not_a_trace():
    at = lab()
    at.number_input(key='lambda_min').set_value(20.0).run()  # above lambda_max
    assert at.error
    assert not at.exception
    assert not at.get('plotly_chart')


def test_play_pause_step_and_reset_keep_the_chart_in_step():
    at = lab()
    button(at, 'Play').click().run()
    assert at.session_state['playing']
    at.session_state['playback_tick'] = monotonic() - 1
    at.run()
    assert at.slider(key='selected_step').value == 1
    button(at, 'Pause').click().run()
    assert not at.session_state['playing']
    # Worked example: x1 = (.9, 0), L1 = .405, update norm sqrt(1.01).
    expected = {
        'Trajectory': ([0.9], [0.0]),
        'Loss': ([1], [0.405]),
        'Update size': ([1], [1.004987562112089]),
    }
    for view, (x, y) in expected.items():
        at.radio(key='result_view').set_value(view).run()
        assert len(at.get('plotly_chart')) == 1
        point = selected_point(at)
        assert point['x'] == pytest.approx(x) and point['y'] == pytest.approx(y)
    paused = at.slider(key='selected_step').value
    at.session_state['playback_tick'] = monotonic() - 10
    at.run()
    assert at.slider(key='selected_step').value == paused  # paused: no advance
    button(at, 'Next step').click().run()
    assert at.slider(key='selected_step').value == paused + 1
    button(at, 'Previous step').click().run()
    assert at.slider(key='selected_step').value == paused
    button(at, 'Reset playback').click().run()
    assert at.slider(key='selected_step').value == 0
    assert not at.session_state['playing']
    assert not at.exception


def test_slider_pauses_playback_and_play_stops_at_the_end():
    at = lab()
    at.number_input(key='steps').set_value(2).run()
    button(at, 'Play').click().run()
    at.slider(key='selected_step').set_value(1).run()
    assert not at.session_state['playing']
    button(at, 'Play').click().run()
    at.session_state['playback_tick'] = monotonic() - 1
    at.run()
    assert at.slider(key='selected_step').value == 2
    assert not at.session_state['playing']
    button(at, 'Play').click().run()  # play from the end restarts at step 0
    assert at.slider(key='selected_step').value == 0
    assert not at.exception


def test_changing_a_setting_resets_playback_and_reset_restores_baseline():
    at = lab()
    at.slider(key='selected_step').set_value(3).run()
    button(at, 'Play').click().run()
    at.number_input(key='eta').set_value(0.12).run()
    assert at.slider(key='selected_step').value == 0
    assert not at.session_state['playing']
    at.number_input(key='beta').set_value(0.5).run()
    at.selectbox(key='case_template').select('Momentum transfer').run()
    assert at.number_input(key='eta').value == 0.15
    button(at, 'Reset to baseline').click().run()
    assert at.number_input(key='eta').value == 0.1
    assert at.number_input(key='beta').value == 0.0
    assert at.selectbox(key='case_template').value == 'Current settings'
    assert at.slider(key='selected_step').value == 0
    assert not at.exception


def test_regime_selection_keeps_current_values_and_marks_edited_presets():
    at = lab()
    at.selectbox(key='case_template').select('Momentum transfer').run()
    at.selectbox(key='case_template').select('Current settings').run()
    assert at.number_input(key='eta').value == 0.15
    assert at.number_input(key='lambda_max').value == 18.0
    for key, value in [('eta', 0.07), ('x0_1', 1e-6), ('seed', 73)]:
        at.selectbox(key='case_template').select('Momentum transfer').run()
        assert at.selectbox(key='case_template').value == 'Momentum transfer'
        at.number_input(key=key).set_value(value).run()
        assert not at.exception
        assert at.selectbox(key='case_template').value == 'Current settings'
        assert at.number_input(key=key).value == value
        assert at.number_input(key='beta').value == 0.6
    button(at, 'Reset to baseline').click().run()
    assert at.number_input(key='seed').value == 0
    assert at.number_input(key='lambda_max').value == 10.0


def test_radius_keeps_both_sides_of_the_stability_boundary_distinct():
    at = lab()
    at.number_input(key='lambda_min').set_value(0.001).run()
    for beta, eta, expected in [
        (0.0, 0.0001, '0.9999999 < 1'),
        (0.0, 0.0, 'ρ = 1 · boundary'),
        (0.0, 0.2, 'ρ = 1 · boundary'),
        (0.0, 0.2001, '1.001 > 1'),
        (0.4, 0.28, 'ρ = 1 · boundary'),  # Computing 2(1 + β)/10 gives 0.27999999999999997.
    ]:
        at.number_input(key='beta').set_value(beta)
        at.number_input(key='eta').set_value(eta).run()
        assert not at.exception
        assert any(expected in c.value for c in at.caption)


def test_loss_is_curvature_weighted_and_controls_name_their_reference():
    at = lab()
    for x, y, loss in [(0.0, 0.5, 1.25), (1.0, 0.0, 0.5)]:
        at.number_input(key='x0_0').set_value(x).run()
        at.number_input(key='x0_1').set_value(y).run()
        assert selected_point(at)['y'] == pytest.approx([loss])
        assert any('weighted by curvature' in c.value for c in at.caption)
    checks = next(d.value for d in at.dataframe if 'control' in d.value)
    assert list(checks['settings']) == ['Current', 'Current', 'Baseline', 'Baseline']
    assert all(checks['passed'])


def test_trajectory_overlay_tracks_the_bowl_and_keeps_other_comparisons():
    at = lab()

    def baseline_visible():
        assert not at.exception
        data = json.loads(at.get('plotly_chart')[0].proto.spec)['data']
        return any(trace.get('name') == 'Baseline' for trace in data)

    at.radio(key='result_view').set_value('Trajectory').run()
    assert baseline_visible()
    for key, value in [('angle_deg', 20.0), ('lambda_min', 2.0), ('lambda_max', 9.0)]:
        at.number_input(key=key).set_value(value).run()
        assert not baseline_visible()
        assert any('different bowl' in c.value for c in at.caption)
        button(at, 'Reset to baseline').click().run()
        assert baseline_visible()
    at.number_input(key='angle_deg').set_value(20.0).run()
    for view in ['Loss', 'Update size']:
        at.radio(key='result_view').set_value(view).run()
        assert baseline_visible()
    at.checkbox(key='baseline_overlay').uncheck().run()
    assert not baseline_visible()


def test_no_accepted_updates_has_no_fabricated_playback_steps():
    at = lab()
    for key, value in [
        ('lambda_min', 1000.0),
        ('lambda_max', 1000.0),
        ('x0_0', 100.0),
        ('x0_1', 100.0),
        ('eta', 10.0),
    ]:
        at.number_input(key=key).set_value(value).run()
    assert button(at, 'Play').disabled
    button(at, 'Next step').click().run()
    assert at.session_state['selected_step'] == 0
    assert not at.session_state['playing']
    assert not at.slider
    assert not at.exception


def test_lab_has_no_challenge_timer_or_saved_progress():
    at = lab()
    labels = {item.label for item in at.button}
    assert not labels & {
        'Commit prediction',
        'Reveal result',
        'Replay saved attempt',
        'Start / resume study timer',
    }
    assert not [r for r in at.radio if r.label == 'Mode']
    assert 'progress' not in at.session_state
    text = ' '.join(item.value for item in [*at.caption, *at.markdown, *at.sidebar.markdown])
    for retired in ('Challenge', 'CPU pilot', 'study timer', 'Local progress'):
        assert retired not in text


def test_worked_example_downloads_and_course_links_are_in_the_sidebar():
    at = lab()
    sidebar = '\n'.join(item.value for item in at.sidebar.markdown)
    assert 'deep-learning-alchemy.github.io' in sidebar
    assert 'u02_optimization' in sidebar  # notebook path in the worked-example text
    assert (ROOT / 'mastery_hub/units/u02_optimization/exercises.ipynb').exists()
    assert (ROOT / 'mastery_hub/units/u02_optimization/solutions.ipynb').exists()


def test_quiz_answer_links_appear_only_after_an_explicit_choice():
    at = lab()
    links = json.loads((ROOT / 'docs/mastery/source_links.json').read_text())['links']
    answers = {item['url'] for item in links if item.get('answer_material')}
    assert answers
    hidden = '\n'.join(item.value for item in at.sidebar.markdown)
    assert not any(url in hidden for url in answers)
    repo = 'https://github.com/deep-learning-alchemy/assignments/tree/'
    pins = re.findall(rf'{re.escape(repo)}[0-9a-f]{{40}}', (ROOT / 'ALCHEMY.md').read_text())
    assert len(pins) >= 3
    replacements = {f'{repo}a{i}_release': url for i, url in enumerate(pins[:3], 1)}
    assert all(url not in hidden for url in replacements)
    for item in links:
        url = item['url']
        if url not in answers:
            assert replacements.get(url, url) in hidden
    assert '[Assignment 2 · Hyperparameter scaling (code)]' in hidden
    assert '[Assignment 2 · Hyperparameter scaling (PDF)]' in hidden
    assert '[Lecture 3 (PDF)]' in hidden and '[Lecture 4 (PDF)]' in hidden
    at.checkbox(key='show_original_quiz_answers').check().run()
    shown = '\n'.join(item.value for item in at.sidebar.markdown)
    assert all(url in shown for url in answers)
    assert '[Hyperparameter scaling · quiz answers]' in shown
    labels = re.findall(r'^\d+\. \[([^]]+)\]\(', shown, re.MULTILINE)
    assert len(labels) == len(set(labels)) == len(links)
    at.checkbox(key='show_original_quiz_answers').uncheck().run()
    assert not any(url in '\n'.join(item.value for item in at.sidebar.markdown) for url in answers)


def test_a_session_writes_no_file(tmp_path, monkeypatch):
    """Play, step, edit, reset: no file is opened for writing and existing learner data stays untouched."""
    store = tmp_path / 'private'
    store.mkdir()
    previous = store / 'session.json'
    previous.write_bytes(b'old private data')
    monkeypatch.setenv('ARENA_MASTERY_DATA_DIR', str(store))
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    writes = []
    real_open, real_io_open = builtins.open, io.open

    def watch(opener):
        def inner(file, mode='r', *args, **kwargs):
            if not isinstance(file, int) and Path(file).resolve().is_relative_to(store):
                pytest.fail('The lab accessed a private progress file')
            if isinstance(mode, str) and set(mode) & set('wax+'):
                writes.append(os.fspath(file) if not isinstance(file, int) else file)
            return opener(file, mode, *args, **kwargs)

        return inner

    monkeypatch.setattr(builtins, 'open', watch(real_open))
    monkeypatch.setattr(io, 'open', watch(real_io_open))
    at = lab()
    button(at, 'Play').click().run()
    at.session_state['playback_tick'] = monotonic() - 1
    at.run()
    button(at, 'Next step').click().run()
    at.number_input(key='eta').set_value(0.2).run()
    at.number_input(key='noise_std').set_value(0.1).run()
    button(at, 'Reset to baseline').click().run()
    assert not at.exception
    monkeypatch.undo()
    assert writes == []
    assert list(store.iterdir()) == [previous]
    assert previous.read_bytes() == b'old private data'


def test_lab_imports_nothing_from_retired_modules():
    import ast

    tree = ast.parse(LAB.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f'{node.module}.{a.name}' for a in node.names)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    retired = {f'arena_ext.mastery.{name}' for name in ('challenges', 'records', 'catalog')}
    assert not imported & retired
    assert not any(
        name.rsplit('.', 1)[-1] in ('challenges', 'records', 'catalog') for name in imported
    )
