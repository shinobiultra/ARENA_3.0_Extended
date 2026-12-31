# Your first sitting

From the repository root, [install the study reader](../docs/mastery/install_study.md) once. Run `studio/start` to open the included library. The launcher prefers `.venv-study` and also works with the full `.venv`. Keep the terminal open while you study. Stop the reader with Ctrl+C. If port 18505 is busy, use `ARENA_PORT=18506 studio/start` and the addresses it prints.

Pick **one** of these for today. Write a claim and one observation that would make you retract it before opening a hint.

1. [Make your first prediction](http://127.0.0.1:18505/?week=W01&practice=first-01). Finish the first five before the [research defense](http://127.0.0.1:18505/?week=W01&practice=first-06).
2. [Read one circuit paper](http://127.0.0.1:18505/?week=W01&practice=all). Try **A01** or **G04** in the search field. Each Anthropic and Goodfire assignment links to an essay and worked calculation.
3. [Run the first Alchemy comparison](http://127.0.0.1:18505/?week=W03&practice=u01). Write down your guess. Download the starter and implement the missing function before revealing the worked script. All seven pilots use only the Python standard library. Keep notes outside the scratch box before changing pages.
4. [Move a PCA cutoff](http://127.0.0.1:18505/?week=W17&practice=browse), [test a matching claim](http://127.0.0.1:18505/?week=W18&practice=comparison-W18-hall) or [compare paired successes](http://127.0.0.1:18505/?week=W56&practice=comparison-W56-mcnemar). You can substitute an activity for one weekly comparison.
5. [Can the best key lose a vote?](http://127.0.0.1:18505/?week=W03&practice=method-vote) compares a one-head attention calculation with its prediction. The **Course lab** menu adds this new comparison to 15 short exercises from Delta.
6. In **All weeks**, filter by **Delta substitution** to choose among six existing pilot prompts and 34 alternatives. **Open forecast** keeps the original decision rules visible and the author’s prior closed until you choose to see it. Use **Counterexample** to stress-test twelve arguments.
7. For a lab, open the listed exercise notebook with its neighboring data. The worked notebooks can give away answers. Keep models, downloads and training optional until you know the cost.

Use these activities as substitutions within the 60 weeks. Keep your answers in your own notes. The reader’s scratch fields are temporary. A saved model run illustrates what happened under one set of conditions. Use the linked protocol to decide what you would have to repeat to support a broader claim.

## Pick one comparison

- **Can you separate a binding rule from copying a whole answer?** Try [the W03 glyph lab](http://127.0.0.1:18505/?week=W03&practice=lab-Binding-01-Binding). After the experiment open **Take your result to G13**. Use the G13 link below the question to compare your design with the Goodfire reading.

- **Can two hidden memories look like one?** Try [shifting the bell in W07](http://127.0.0.1:18505/?week=W07&practice=C17). The other [math investigations](README.md#try-to-break-a-measurement) test feature axes, warning signs and the price of a second opinion.

- **Can loss fall while the model gets worse at the one answer you care about?** Begin with [W01 recall](http://127.0.0.1:18505/?week=W01&practice=return-M01-recall), then compare [a pair of fair bits](http://127.0.0.1:18505/?week=W03&practice=return-M01-change) and [a target embedded in a sequence](http://127.0.0.1:18505/?week=W09&practice=return-M01-transfer). Each of the 26 topics has three worked checks on the dates already in the course.
- **Can two probes both give small scores while the state is far from the joint solution?** Try [the projection exercise in W14](http://127.0.0.1:18505/?week=W14&practice=comparison-W14-projections). Implement the two edits in NumPy. Change the angle between the probes before checking how many cycles you need.
- **Do groups of questions behave like independent replications?** Try [one recorded forecast](http://127.0.0.1:18505/?week=W25&practice=panel-ink). Give all three probabilities before checking a result. The 26 recorded cases have known outcomes. Use the separate **Open forecast** menu for questions with no settled outcome.
- **Can you separate a failure to see from a failure to report?** Pick [a three-lab investigation](http://127.0.0.1:18505/?week=W01&practice=practical-vision) or another **Research route**. Start in one lab, follow the linked controls, then defend the inference. The three labs can fall in different weeks.
- **What do you remember without notes?** Choose [one landmark paper](http://127.0.0.1:18505/?week=W06&practice=landmark-S06-d01) and try the four tasks on days 1, 7, 30 and 90. The date gaps follow your actual practice. The 160 prompts and 16 additional visual SAE prompts are optional. For automatic scheduling, use the existing deck in `studio/ARENA-V/Studio/Landmarks/` instead of doing both sets. The reader keeps no due dates.

## Try a paper exercise first

- [Do balanced captions rule out a shortcut?](http://127.0.0.1:18505/?week=W45&practice=frontier-gallery) Start with a critic that scores a painting and a caption separately. Write your prediction before revealing the example. For the full offline investigation, open [the research route](ARENA-V/READER.html#n35) in a browser. Try [pairing](ARENA-V/Frontier/Pairing.md), then [information](ARENA-V/Frontier/Information.md). Save the [gallery defense](ARENA-V/Frontier/Defense.md) for a separate 20-minute sitting.
- [Four changes to a model’s answer](math/route.md) starts with one token, then two heads, a protected answer and a shuffled donor. Pick the calculation closest to your current experiment. Use [the 26-topic index](math/topics.md) to find its prerequisites.

## Open a notebook

Start with [the attention vote](ARENA-V/Studio/Methods/exercises/W03-Vote.ipynb). The study environment includes Jupyter. From the repository root run

```bash
.venv-study/bin/python -m jupyter lab --notebook-dir="$PWD/studio/ARENA-V"
```

Open `Studio/Methods/exercises/W03-Vote.ipynb`. Keep the lab folders together so the code can find its data. Save a working copy before filling in the blanks. Compare with `Studio/Methods/solutions/` after the tests pass. For the larger experiments, read the [lab prerequisites](ARENA-V/Studio/README.md) and [source notes](ATTRIBUTION.md) first. Some require PyTorch or a specific local checkpoint.

Use the [Studio index](README.md) to switch from a notebook to a paper or a math exercise.
