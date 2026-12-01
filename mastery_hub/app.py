"""The optimizer lab: explore heavy-ball gradient descent on a quadratic. Run from the repository root.

Exploration only. The lab keeps its state in the browser session and writes nothing to disk.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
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
    set_controls({**DEFAULT, **TEMPLATES[st.session_state['case_template']]})


def controls(config):
    """Run the named controls; no model, network, or training is involved."""
    baseline = QuadraticConfig()
    zero = simulate(replace(config, eta=0.0))
    optimum = simulate(replace(config, x0=(0.0, 0.0), noise_std=0.0))
    unstable = simulate(replace(baseline, eta=0.23))
    theta = np.deg2rad(37)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rotated = simulate(replace(baseline, angle_deg=37, x0=tuple(rotation @ baseline.x0)))
    return {
        'zero_learning_rate_no_movement': bool(np.all(zero.states == zero.states[0])) if len(zero.states) else False,
        'noiseless_optimum_is_fixed': bool(np.all(optimum.losses == 0)),
        'unstable_step_loss_increases': bool(unstable.losses[-1] > unstable.losses[0]),
        'rotation_preserves_loss_trajectory': bool(np.allclose(rotated.losses, simulate(baseline).losses, rtol=1e-12, atol=1e-12)),
    }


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
    st.radio('Result view', ['Loss', 'Trajectory', 'Update size'], horizontal=True,
             label_visibility='collapsed', key='result_view')
    with st.container(horizontal=True, wrap=True, vertical_alignment='center', gap='small'):
        for label, action, disabled in (
            ('Play', 'play', not last or playing),
            ('Pause', 'pause', not playing),
            ('Previous step', 'previous', False),
            ('Next step', 'next', False),
            ('Reset playback', 'reset', False),
        ):
            st.button(label, key=action, disabled=disabled, on_click=change_playback, args=(last, action))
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
    step = st.slider('Inspect step', 0, max(1, last), key='selected_step', label_visibility='collapsed', on_change=pause_playback) if last else 0
    step = min(step, last)
    st.caption(f"{'Playing' if st.session_state['playing'] else 'Paused'} · step {step} of {last} · loss {trace.losses[step]:.6g} · x=({trace.states[step, 0]:.4g}, {trace.states[step, 1]:.4g}). Play advances every 0.5 s; inspecting pauses.")
    chart = st.empty()
    with st.expander('Chart options · baseline and scale'):
        log_loss = st.checkbox('Log loss axis', value=False, key='log_loss')
        st.session_state.setdefault('baseline_overlay', True)
        compare = st.checkbox('Overlay the baseline', key='baseline_overlay')
        show_legend = st.checkbox('Show chart legend', value=False, key='show_legend')
    figs = build_figures(trace, config, step=step, log_loss=log_loss)
    if compare:
        figs['trajectory'].add_trace(go.Scatter(x=baseline.states[:, 0], y=baseline.states[:, 1], mode='lines', line=dict(dash='dot', color='#f59e0b'), name='Baseline'))
        for name, values in [('loss', baseline.losses), ('updates', baseline.update_norms)]:
            display = [None if log_loss and name == 'loss' and value == 0 else float(value) for value in values]
            figs[name].add_trace(go.Scatter(x=list(range(len(display))), y=display, mode='lines', line=dict(dash='dot', color='#f59e0b'), name='Baseline'))
    selected = {'Loss': 'loss', 'Trajectory': 'trajectory', 'Update size': 'updates'}[st.session_state['result_view']]
    figure = figs[selected]
    # The page has its own nearby explanation; retain scientific caveats such as
    # exact-zero log omissions while avoiding repeated full-page plot footnotes.
    annotations = [annotation for annotation in figure.layout.annotations
                   if not annotation.text.startswith(('Stop:', 'Float64 2-D'))]
    titles = {'loss': 'Loss over accepted steps', 'trajectory': 'Path across the loss landscape',
              'updates': 'Update size over accepted steps'}
    figure.layout.annotations = annotations
    if selected == 'updates':
        figure.update_yaxes(title='Update norm (coordinate units)')
    figure.update_layout(title_text=titles[selected], height=420,
                         margin=dict(t=85, b=65, l=65, r=20), showlegend=show_legend)
    chart.plotly_chart(figure, width='stretch', key=selected + '_plot')
    explanations = {
        'loss': 'Lower loss means closer to the quadratic optimum. The marker follows the inspection slider; the full recorded curve stays visible.',
        'trajectory': 'Coordinates show where each update lands; contour lines show equal analytic loss. The open marker follows the inspection slider.',
        'updates': 'Update size is the distance moved at each step, in coordinate units. Step 0 has no update, so its size is zero.',
    }
    st.caption(explanations[selected] + ' The dotted baseline uses H=diag(1,10), η=.1, β=0.' if compare else explanations[selected])
    st.caption(f'Recorded {last} accepted updates · stop: {trace.stop_reason}. Float64 2-D quadratic, not a transformer landscape. Loss cap 10¹²; rejected updates are omitted, never clipped.')
    with st.expander('Step data · coordinates, loss and update size'):
        st.dataframe({'step': list(range(len(trace.states))), 'x₁': trace.states[:, 0], 'x₂': trace.states[:, 1], 'loss': trace.losses, 'update norm': trace.update_norms}, hide_index=True, width='stretch')


def sidebar():
    with st.sidebar:
        st.header('Lab notes')
        st.caption('The optimizer lab for the u02 companion notebook · nothing is saved.')
        with st.expander('Start here · the model and a worked example'):
            st.latex(r'L(x)=\tfrac12x^T Hx,\quad H=R\,\mathrm{diag}(\lambda_{min},\lambda_{max})R^T')
            st.latex(r'v_{t+1}=\beta v_t+Hx_t+\epsilon_t,\qquad x_{t+1}=x_t-\eta v_{t+1},\quad v_0=0')
            st.write('Momentum is unnormalized heavy-ball: there is no (1 − β) multiplier. Noise is independent Gaussian gradient noise with coordinate standard deviation σ.')
            st.write('Worked example: H=diag(1,10), x₀=(1,1), η=.1, β=0, σ=0 gives x₁=(.9,0), L₁=.405. A 2-D quadratic does not reproduce a transformer loss landscape.')
            st.markdown('**Companion notebook:** build the Hessian, the update and the stability check in `mastery_hub/units/u02_optimization/exercises.ipynb`, then come back here to play with what you built.')
            st.download_button('Download the exercises notebook', (NOTEBOOKS / 'exercises.ipynb').read_bytes(), file_name='optimizer_exercises.ipynb', mime='application/x-ipynb+json')
            st.download_button('Download the executed solutions notebook', (NOTEBOOKS / 'solutions.ipynb').read_bytes(), file_name='optimizer_solutions.ipynb', mime='application/x-ipynb+json')
        with st.expander('CS 312 materials'):
            source_index = json.loads((ROOT / 'docs/mastery/source_links.json').read_text())
            st.caption('Stanford CS 312 links, checked ' + source_index['checked_on'])
            show_quiz_answers = st.checkbox(
                'Show the quiz answer links after I have attempted the quiz',
                value=False, key='show_original_quiz_answers',
            )
            for number, source in enumerate(source_index['links'], 1):
                if source.get('answer_material', False) and not show_quiz_answers:
                    continue
                st.markdown(f"{number}. [{source['label'] or 'CS 312 source'}]({source['url']})")
            st.caption('The answer links stay hidden until you choose to show them above.')
        st.markdown('[Original ARENA](https://github.com/ARENA-education/ARENA_materials) · [Extension](https://github.com/shinobiultra/ARENA_3.0_Extended)')


def main():
    st.set_page_config(page_title='Optimizer lab', page_icon='🧭', layout='wide')
    if 'eta' not in st.session_state:
        set_controls(DEFAULT)
        st.session_state['case_template'] = 'Current settings'
    st.subheader('Optimizer lab', width='content')
    st.caption('Analytic toy · CPU only · Adjust η or β and watch whether the updates converge.')
    sidebar()

    with st.container(horizontal=True, wrap=True, vertical_alignment='bottom', gap='small'):
        st.selectbox('Regime', list(TEMPLATES), key='case_template', on_change=apply_template,
                     width=190, help='Jump to a preset regime of curvature, learning rate and momentum.')
        st.number_input('Learning rate η', min_value=0.0, max_value=10.0, step=0.01,
                        format='%.4f', key='eta', width=130, help='η sets the size of the velocity step.')
        st.number_input('Momentum β', min_value=0.0, max_value=0.999, step=0.05,
                        key='beta', width=130, help='β carries the previous velocity into the next update.')
        st.button('Reset to baseline', on_click=reset_controls)
    with st.expander(f"Advanced settings · λ=({st.session_state['lambda_min']:g}, {st.session_state['lambda_max']:g}), σ={st.session_state['noise_std']:g}, {st.session_state['steps']} steps"):
        a, b = st.columns(2)
        a.number_input('Small curvature λmin', min_value=0.001, max_value=1000.0, key='lambda_min', help='Positive eigenvalue along the shallow eigendirection.')
        a.number_input('Large curvature λmax', min_value=0.001, max_value=1000.0, key='lambda_max', help='Largest curvature sets the strict GD upper boundary 2/λmax.')
        a.number_input('Rotation (degrees)', min_value=0.0, max_value=179.99, key='angle_deg')
        a.number_input('Gradient noise σ', min_value=0.0, max_value=10.0, step=0.1, key='noise_std')
        b.number_input('Starting x₁', min_value=-100.0, max_value=100.0, key='x0_0')
        b.number_input('Starting x₂', min_value=-100.0, max_value=100.0, key='x0_1')
        b.number_input('Seed', min_value=0, max_value=2**32 - 1, step=1, key='seed')
        b.number_input('Steps', min_value=1, max_value=1000, step=1, key='steps')
    try:
        config = QuadraticConfig(**{key: st.session_state[key] for key in DEFAULT if key != 'x0'}, x0=(st.session_state['x0_0'], st.session_state['x0_1']))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    trace = simulate(config)
    show_trace(trace, config)
    st.caption(f'Deterministic spectral radius: **{spectral_radius(config):.6g}**. Strict stability requires ρ < 1; ρ = 1 includes nondecaying boundaries. Noise does not inherit convergence to zero.')
    with st.expander('Controls and limits · test your explanation'):
        st.write('Try it yourself: η=0 gives no movement. With baseline curvature, η=.23 grows the loss. Explain why before testing each change.')
        results = controls(config)
        st.dataframe({'control': list(results), 'passed': list(results.values())}, hide_index=True)
        st.write('Falsify “a flat-looking finite curve proves stability”: choose x₀ entirely in a stable eigendirection while a different eigendirection is unstable. Then add a small component in the unstable direction. Rotate H and x₀ together for the coordinate control; rotating only H changes the experiment.')
        st.markdown('**Explain before changing the next setting:** Which control contradicts your original explanation? Separate the all-start, noiseless stability claim from this finite trajectory and its noise floor. Predict what a small unstable-direction component will change, then test it.')


if __name__ == '__main__':
    main()
