"""The optimizer lab: explore heavy-ball gradient descent on a quadratic. Run from the repository root.

Exploration only. The lab keeps its state in the browser session and does not persist learner data.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from math import ulp
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from arena_ext.mastery.plots import build_figures
from arena_ext.mastery.quadratic import QuadraticConfig, simulate, spectral_radius

DEFAULT = asdict(QuadraticConfig())
TEMPLATES = {
    'Current settings': {},
    'Curvature interpolation': {'lambda_max': 13.0, 'eta': 0.12, 'beta': 0.0},
    'Curvature extrapolation': {'lambda_max': 35.0, 'eta': 0.065, 'beta': 0.0},
    'Momentum transfer': {'lambda_max': 18.0, 'eta': 0.15, 'beta': 0.6},
}
NOTEBOOKS = ROOT / 'mastery_hub/units/u02_optimization'

# Keep the original index intact. Match the fixed code revisions in ALCHEMY.md.
ASSIGNMENTS = 'https://github.com/deep-learning-alchemy/assignments/tree/'
ASSIGNMENT_PINS = {
    'a1_release': ('Assignment 1 · Basics', 'baafc3f2d364e5ddbba75f0fe8d1cb29326920e5'),
    'a2_release': (
        'Assignment 2 · Hyperparameter scaling',
        '069e18c52c93a0c6626b00f1c79de070ba30275f',
    ),
    'a3_release': ('Assignment 3 · Optimization', '57c60bbeef200ee20f5bdd847bfefaf7646fee78'),
}
SOURCE_LABELS = {
    'https://modal.jobs/': 'Modal jobs',
    'a1_basics.pdf': 'Assignment 1 · Basics (PDF)',
    'a2_hyperparameter_scaling.pdf': 'Assignment 2 · Hyperparameter scaling (PDF)',
    'a3_optimization2.pdf': 'Assignment 3 · Optimization (PDF)',
    'llms_101_handout.pdf': 'LLMs 101 handout',
    'llms_101_slides.pdf': 'LLMs 101 slides',
    'quiz-basics.html': 'Basics quiz',
    'basics_answer_slides.pdf': 'Basics · quiz answers',
    'quiz-hyperparameter-scaling.html': 'Hyperparameter scaling quiz',
    'hyperparameter_scaling_answer_slides.pdf': 'Hyperparameter scaling · quiz answers',
}


def course_link(source):
    url = source['url']
    name = url.rsplit('/', 1)[-1]
    if url.startswith(ASSIGNMENTS) and name in ASSIGNMENT_PINS:
        label, revision = ASSIGNMENT_PINS[name]
        return f'{label} (code)', ASSIGNMENTS + revision
    if name.startswith('lecture_'):
        number, _, extension = name.removeprefix('lecture_').partition('.')
        return f'Lecture {number.lstrip("0")} ({extension.upper()})', url
    return SOURCE_LABELS.get(name or url, source['label'] or 'CS 312 source'), url


def set_controls(config):
    for key, value in config.items():
        if key not in ('simulator_version', 'x0'):
            st.session_state[key] = value
    st.session_state['x0_0'], st.session_state['x0_1'] = config['x0']
    st.session_state['selected_step'] = 0
    pause_playback()


def reset_controls():
    set_controls(DEFAULT)
    st.session_state['case_template'] = 'Current settings'


def apply_template():
    template = TEMPLATES[st.session_state['case_template']]
    if template:
        set_controls({**DEFAULT, **template})


def mark_custom():
    st.session_state['case_template'] = 'Current settings'


def stability_caption(config):
    rho = spectral_radius(config)
    # Decimal inputs can round a couple of float64 steps away from the analytic boundary.
    upper = 2 * (1 + config.beta) / config.lambda_max
    if config.eta == 0 or abs(config.eta - upper) <= 2 * ulp(upper) or rho == 1:
        result = 'ρ = 1 · boundary'
        meaning = 'A noiseless run can stay put or oscillate indefinitely.'
    else:
        number = f'{rho:.10g}'
        if number == '1':
            number = str(rho)
        if rho < 1:
            result = f'ρ = {number} < 1 · strictly stable'
            meaning = 'Without noise, every start converges to the minimum.'
        else:
            result = f'ρ = {number} > 1 · unstable'
            meaning = 'Some starts diverge even without noise.'
    return (
        f'Deterministic spectral radius **{result}**. {meaning} '
        'Gradient noise can keep the loss above zero.'
    )


def controls(config):
    """Run the named controls; no model, network, or training is involved."""
    baseline = QuadraticConfig()
    zero = simulate(replace(config, eta=0.0))
    optimum = simulate(replace(config, x0=(0.0, 0.0), noise_std=0.0))
    unstable = simulate(replace(baseline, eta=0.23))
    theta = np.deg2rad(37)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rotated = simulate(replace(baseline, angle_deg=37, x0=tuple(rotation @ baseline.x0)))
    return [
        {
            'settings': 'Current',
            'control': 'No movement at η = 0',
            'passed': bool(len(zero.states) and np.all(zero.states == zero.states[0])),
        },
        {
            'settings': 'Current',
            'control': 'With noise off, the minimum stays fixed',
            'passed': bool(np.all(optimum.losses == 0)),
        },
        {
            'settings': 'Baseline',
            'control': 'The loss grows at η = 0.23',
            'passed': bool(unstable.losses[-1] > unstable.losses[0]),
        },
        {
            'settings': 'Baseline',
            'control': 'Turning the bowl and start by 37° preserves the loss curve',
            'passed': bool(
                np.allclose(rotated.losses, simulate(baseline).losses, rtol=1e-12, atol=1e-12)
            ),
        },
    ]


def pause_playback():
    st.session_state['playing'] = False
    st.session_state['playback_tick'] = None


def change_playback(last, action):
    step = st.session_state.get('selected_step', 0)
    pause_playback()
    if action == 'play':
        st.session_state['selected_step'] = 0 if step >= last else step
        st.session_state['playing'] = True
        st.session_state['playback_tick'] = monotonic()
    elif action == 'previous':
        st.session_state['selected_step'] = max(0, step - 1)
    elif action == 'next':
        st.session_state['selected_step'] = min(last, step + 1)
    elif action == 'reset':
        st.session_state['selected_step'] = 0


def show_trace(trace, config):
    """Place the playback controls and the chart for one fixed trace."""
    if not len(trace.states):
        st.error('The initial loss cannot be represented in float64. No finite trace was recorded.')
        pause_playback()
        return
    last = len(trace.states) - 1
    signature = json.dumps(asdict(config), sort_keys=True)
    if st.session_state.get('view_config') != signature:
        st.session_state['view_config'] = signature
        st.session_state['selected_step'] = 0
        pause_playback()
    st.session_state['selected_step'] = st.session_state.get('selected_step', 0)
    playing = st.session_state.get('playing', False)
    st.radio(
        'Result view',
        ['Loss', 'Trajectory', 'Update size'],
        horizontal=True,
        label_visibility='collapsed',
        key='result_view',
    )
    with st.container(horizontal=True, wrap=True, vertical_alignment='center', gap='small'):
        for label, action, disabled in (
            ('Play', 'play', not last or playing),
            ('Pause', 'pause', not playing),
            ('Previous step', 'previous', False),
            ('Next step', 'next', False),
            ('Reset playback', 'reset', False),
        ):
            st.button(
                label, key=action, disabled=disabled, on_click=change_playback, args=(last, action)
            )
    baseline = simulate(QuadraticConfig())

    @st.fragment(run_every=0.5 if playing else None)
    def trace_view():
        _trace_view(trace, config, baseline, last=last, scheduled=playing)

    trace_view()


def _trace_view(trace, config, baseline, *, last, scheduled):
    # A manual slider callback pauses first; refresh to remove its old interval.
    if scheduled != st.session_state['playing']:
        st.rerun()
    if st.session_state.get('selected_step', 0) > last:
        st.session_state['selected_step'] = last
    if st.session_state['playing']:
        now = monotonic()
        previous = st.session_state.get('playback_tick')
        if previous is not None and now - previous >= 0.5:
            st.session_state['selected_step'] = min(last, st.session_state['selected_step'] + 1)
            st.session_state['playback_tick'] = now
        if st.session_state['selected_step'] >= last:
            pause_playback()
            st.rerun()
    step = (
        st.slider(
            'Inspect step',
            0,
            max(1, last),
            key='selected_step',
            label_visibility='collapsed',
            on_change=pause_playback,
        )
        if last
        else 0
    )
    step = min(step, last)
    st.caption(
        f"{'Playing' if st.session_state['playing'] else 'Paused'} · step {step} of {last} · loss {trace.losses[step]:.6g} · x=({trace.states[step, 0]:.4g}, {trace.states[step, 1]:.4g}). Play advances every 0.5 s; inspecting pauses."
    )
    chart = st.empty()
    with st.expander('Chart options · baseline and scale'):
        log_loss = st.checkbox('Log loss axis', value=False, key='log_loss')
        st.session_state.setdefault('baseline_overlay', True)
        compare = st.checkbox('Overlay the baseline', key='baseline_overlay')
        show_legend = st.checkbox('Show chart legend', value=False, key='show_legend')
    selected = {'Loss': 'loss', 'Trajectory': 'trajectory', 'Update size': 'updates'}[
        st.session_state['result_view']
    ]
    figure = build_figures(trace, config, step=step, log_loss=log_loss)[selected]
    same_bowl = all(
        getattr(config, key) == DEFAULT[key] for key in ('lambda_min', 'lambda_max', 'angle_deg')
    )
    hide_path = selected == 'trajectory' and not same_bowl
    if compare and not hide_path:
        if selected == 'trajectory':
            x, y = baseline.states.T
        else:
            values = baseline.losses if selected == 'loss' else baseline.update_norms
            x = list(range(len(values)))
            y = [
                None if log_loss and selected == 'loss' and value == 0 else float(value)
                for value in values
            ]
        figure.add_trace(
            go.Scatter(
                x=x, y=y, mode='lines', line={'dash': 'dot', 'color': '#f59e0b'}, name='Baseline'
            )
        )
    # The page has its own nearby explanation; retain scientific caveats such as
    # exact-zero log omissions while avoiding repeated full-page plot footnotes.
    annotations = [
        annotation
        for annotation in figure.layout.annotations
        if not annotation.text.startswith(('Stop:', 'Float64 2-D'))
    ]
    titles = {
        'loss': 'Loss over accepted steps',
        'trajectory': 'Path across the loss landscape',
        'updates': 'Update size over accepted steps',
    }
    figure.layout.annotations = annotations
    if selected == 'updates':
        figure.update_yaxes(title='Update norm (coordinate units)')
    figure.update_layout(
        title_text=titles[selected],
        height=420,
        margin={'t': 85, 'b': 65, 'l': 65, 'r': 20},
        showlegend=show_legend,
    )
    chart.plotly_chart(figure, width='stretch', key=selected + '_plot')
    explanations = {
        'loss': 'Loss is half the squared distance to the minimum, weighted by curvature. '
        'A point farther away along a shallow direction can have lower loss.',
        'trajectory': 'Coordinates show where each update lands; contour lines show equal analytic loss. The open marker follows the inspection slider.',
        'updates': 'Update size is the distance moved at each step, in coordinate units. Step 0 has no update, so its size is zero.',
    }
    explanation = explanations[selected]
    if compare and hide_path:
        explanation += ' The baseline path is hidden because it follows a different bowl.'
    elif compare:
        explanation += ' The dotted baseline uses H=diag(1,10), x₀=(1,1), η=.1, β=0 and no noise.'
    st.caption(explanation)
    st.caption(
        f'Recorded {last} accepted updates · stop: {trace.stop_reason}. Float64 2-D quadratic, not a transformer landscape. Loss cap 10¹²; rejected updates are omitted, never clipped.'
    )
    with st.expander('Step data · coordinates, loss and update size'):
        st.dataframe(
            {
                'step': list(range(len(trace.states))),
                'x₁': trace.states[:, 0],
                'x₂': trace.states[:, 1],
                'loss': trace.losses,
                'update norm': trace.update_norms,
            },
            hide_index=True,
            width='stretch',
        )


def sidebar():
    with st.sidebar:
        st.header('Lab notes')
        st.caption('The optimizer lab for the u02 companion notebook · nothing is saved.')
        with st.expander('Start here · the model and a worked example'):
            st.latex(r'L(x)=\tfrac12x^T Hx')
            st.latex(r'H=R D R^T')
            st.write(
                'The diagonal of D holds the two curvatures, λmin and λmax. R rotates the bowl.'
            )
            st.latex(r'g_t=Hx_t+\epsilon_t')
            st.latex(r'v_{t+1}=\beta v_t+g_t')
            st.latex(r'x_{t+1}=x_t-\eta v_{t+1}')
            st.write(
                'Start at v₀ = 0. Heavy-ball momentum adds the whole gradient, without a factor of (1 − β). '
                'Each coordinate receives independent Gaussian noise with mean zero and standard deviation σ.'
            )
            st.write(
                'Try H=diag(1,10), x₀=(1,1), η=.1 and β=σ=0. '
                'Which coordinate reaches zero in one step? '
                'The gradient (1,10) gives x₁=(.9,0) and loss .405.'
            )
            st.markdown(
                '**Companion notebook:** build the Hessian, the update and the stability check in `mastery_hub/units/u02_optimization/exercises.ipynb`, then try your predictions here. Save a copy inside this directory so Jupyter can import the simulator and quiz scorer.'
            )
            st.download_button(
                'Download the exercises notebook',
                (NOTEBOOKS / 'exercises.ipynb').read_bytes(),
                file_name='optimizer_exercises.ipynb',
                mime='application/x-ipynb+json',
            )
            st.download_button(
                'Download the executed solutions notebook',
                (NOTEBOOKS / 'solutions.ipynb').read_bytes(),
                file_name='optimizer_solutions.ipynb',
                mime='application/x-ipynb+json',
            )
        with st.expander('CS 312 materials'):
            source_index = json.loads((ROOT / 'docs/mastery/source_links.json').read_text())
            show_quiz_answers = st.checkbox(
                'Show the quiz answer links after I have attempted the quiz',
                value=False,
                key='show_original_quiz_answers',
            )
            for number, source in enumerate(source_index['links'], 1):
                if source.get('answer_material', False) and not show_quiz_answers:
                    continue
                label, url = course_link(source)
                st.markdown(f'{number}. [{label}]({url})')
            st.caption('The answer links stay hidden until you choose to show them above.')
        st.markdown(
            '[Original ARENA](https://github.com/ARENA-education/ARENA_materials) · [Extension](https://github.com/shinobiultra/ARENA_3.0_Extended)'
        )


def main():
    st.set_page_config(page_title='Optimizer lab', page_icon='🧭', layout='wide')
    if 'eta' not in st.session_state:
        set_controls(DEFAULT)
        st.session_state['case_template'] = 'Current settings'
    st.subheader('Optimizer lab', width='content')
    st.caption('Analytic toy · CPU only · Adjust η or β and watch whether the updates converge.')
    sidebar()

    with st.container(horizontal=True, wrap=True, vertical_alignment='bottom', gap='small'):
        st.selectbox(
            'Regime',
            list(TEMPLATES),
            key='case_template',
            on_change=apply_template,
            width=190,
            help='Jump to a preset regime of curvature, learning rate and momentum.',
        )
        st.number_input(
            'Learning rate η',
            min_value=0.0,
            max_value=10.0,
            step=0.01,
            format='%.4f',
            key='eta',
            on_change=mark_custom,
            width=130,
            help='η sets the size of the velocity step.',
        )
        st.number_input(
            'Momentum β',
            min_value=0.0,
            max_value=0.999,
            step=0.05,
            key='beta',
            format='%.3f',
            on_change=mark_custom,
            width=130,
            help='β carries the previous velocity into the next update.',
        )
        st.button('Reset to baseline', on_click=reset_controls)
    with st.expander(
        f"Advanced settings · λ=({st.session_state['lambda_min']:g}, {st.session_state['lambda_max']:g}), σ={st.session_state['noise_std']:g}, {st.session_state['steps']} steps"
    ):
        a, b = st.columns(2)
        a.number_input(
            'Small curvature λmin',
            min_value=0.001,
            max_value=1000.0,
            key='lambda_min',
            format='%.3f',
            on_change=mark_custom,
            help='Positive eigenvalue along the shallow eigendirection.',
        )
        a.number_input(
            'Large curvature λmax',
            min_value=0.001,
            max_value=1000.0,
            key='lambda_max',
            format='%.3f',
            on_change=mark_custom,
            help='Largest curvature sets the strict GD upper boundary 2/λmax.',
        )
        a.number_input(
            'Rotation (degrees)',
            min_value=0.0,
            max_value=179.99,
            key='angle_deg',
            on_change=mark_custom,
        )
        a.number_input(
            'Gradient noise σ',
            min_value=0.0,
            max_value=10.0,
            step=0.1,
            key='noise_std',
            on_change=mark_custom,
        )
        b.number_input(
            'Starting x₁',
            min_value=-100.0,
            max_value=100.0,
            format='%.6f',
            key='x0_0',
            on_change=mark_custom,
        )
        b.number_input(
            'Starting x₂',
            min_value=-100.0,
            max_value=100.0,
            format='%.6f',
            key='x0_1',
            on_change=mark_custom,
        )
        b.number_input(
            'Seed', min_value=0, max_value=2**32 - 1, step=1, key='seed', on_change=mark_custom
        )
        b.number_input(
            'Steps', min_value=1, max_value=1000, step=1, key='steps', on_change=mark_custom
        )
    try:
        config = QuadraticConfig(
            **{key: st.session_state[key] for key in DEFAULT if key != 'x0'},
            x0=(st.session_state['x0_0'], st.session_state['x0_1']),
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    trace = simulate(config)
    show_trace(trace, config)
    st.caption(stability_caption(config))
    with st.expander('Controls and limits · test your explanation'):
        st.write(
            'Try it yourself: η=0 gives no movement. With baseline curvature, η=.23 grows the loss. Explain why before testing each change.'
        )
        st.dataframe(controls(config), hide_index=True)
        st.write(
            'Falsify “a flat-looking finite curve proves stability”: choose x₀ entirely in a stable eigendirection while a different eigendirection is unstable. Then add a small component in the unstable direction. Rotate H and x₀ together for the coordinate control; rotating only H changes the experiment.'
        )
        st.markdown(
            '**Explain before changing the next setting:** Which control contradicts your original explanation? Separate the all-start, noiseless stability claim from this finite trajectory and its noise floor. Predict what a small unstable-direction component will change, then test it.'
        )


if __name__ == '__main__':
    main()
