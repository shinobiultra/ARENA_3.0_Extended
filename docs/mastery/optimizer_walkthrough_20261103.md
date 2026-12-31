# Optimizer learner walkthrough — Q001

The first learner found the UI spread out and unintuitive. Q001 remains open.
Repeat steps 1, 2 and 4, including the notebook, and record any step where you
need help. The remaining steps let you explore further. The Study Route sample
walkthrough is separate.

Follow [Install the study reader](install_study.md) to start the optimizer on
port 18506. Open [the local optimizer](http://127.0.0.1:18506/). Controls last
for this session. Keep your answers in your own notebook copy.

The main workspace shows essential settings, playback and one selected chart.
Use **Loss / Trajectory / Update size** to switch the result; expand **Advanced
settings** and **Chart options · baseline and scale** when needed. The sidebar
contains **Lab notes**: worked example, notebook downloads and CS 312 materials. Open the sidebar using its top-left control if it is
collapsed. On a phone the chart requires vertical scrolling.

1. Open sidebar **Lab notes → Start here · the model and a
   worked example**. Before changing controls, hand-compute
   one baseline update. Check the displayed convention and the worked result:
   `x₁=(0.9,0)`, loss `0.405`. Explain why the high-curvature coordinate stops
   after that update.
2. Use **Play**, **Pause**, **Previous step**, **Next step**, the inspection
   slider and **Reset playback**. Confirm the selected points agree across the
   trajectory, loss, update norm and table by switching the result view. While
   playing, change a scientific
   control: inspection must pause and return to step zero. Check **Reset to
   baseline** restores learning rate `0.1`.
3. Open **Controls and limits · test your explanation** below the chart. Before
   changing the next setting, say which control should break your explanation,
   then test it: η=0, η=.23 at baseline curvature, and a start inside one
   eigendirection. A wrong forecast is useful evidence; inspect the result and
   revise the explanation.
4. Download the companion exercises under sidebar **Lab notes → Start here**. Save them in
   `mastery_hub/units/u02_optimization/`, select your study kernel, and implement
   the Hessian, momentum step, loop and stability reasoning. Use the immediate
   tests and hints. Run a zero-learning-rate or rotated-coordinate control and
   explain what a failure would mean. Make all six quiz predictions before you
   run the key. Compare one prediction with its Reveal and reproduce the result.
5. Before choosing a different **Regime**, state a new prediction and
   why the old rule might fail. Compare the prediction with the actual curve,
   then revise one causal claim.
6. Use the text/table alternatives and keyboard navigation. Note any clipped
   labels or inaccessible control.

Report the first blocked step, confusing instruction, incorrect result, assistance
needed, and whether the complete loop worked. Do not report a pass solely because
the page opened. Preserve negative feedback for repair and repeat the affected
steps after a correction.
