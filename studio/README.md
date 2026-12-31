# ARENA Studio

**What could your model get right for the wrong reason?** Pick one comparison, predict both outcomes and write down a result that would change your mind. Use it in place of one experiment in the [60-week course](../research_track/README.md).

[Choose a first exercise](START-HERE.md) · [Install the reader](../docs/mastery/install_study.md) · [Check the sources](ATTRIBUTION.md)

## Three ways in

| Time | Start here | Bring back |
|---|---|---|
| 10 minutes | [Change a printed answer](ARENA-V/Studio/Atlas/README.md). Exchange the labels without changing the image. | A second explanation that predicts a different answer on the swap. |
| 25 minutes | [Implement one attention vote](ARENA-V/Studio/Methods/exercises/W03-Vote.ipynb). Predict the winning value before computing the sum. | A case where the largest attention weight points to the losing answer. |
| Two sittings | [Match paintings and captions](ARENA-V/Frontier/Pairing.md). Try your design in the reader by searching for **frontier-gallery** in **All weeks**. Then take the [oral defense](ARENA-V/Frontier/Defense.md). | The exact set of pairs that your metric compares, and a reason to exclude at least one pair. |

## Follow a claim into an experiment

1. **Find a paper.** Search **Anthropic** or **Goodfire** in the reader’s **All weeks** view. Pick a reading and follow the related essay. The [reading group](ARENA-V/Studio/Reading/README.md) includes ten longer walks. Start with [activation patching](ARENA-V/Studio/Reading/Walkthroughs/05-Patching.md) if you are unsure which quantity to measure.
2. **Work out the prediction.** Use the [26 math topics](math/topics.md) or [compare four edits](math/route.md). Mark the step where you need an assumption about the data or model.
3. **Run one test.** Choose a [short methods exercise](ARENA-V/Studio/Methods/README.md), a [longer lab](ARENA-V/Studio/README.md) or one of the [seven Alchemy units](../ALCHEMY.md). Each Alchemy pilot lets you download a Python starter before revealing its solution.
4. **Try to overturn your result.** Use the [experiment handbook](ARENA-V/Studio/Atlas/Handbook.md) to choose a control and the [research protocol](ARENA-V/Studio/Research/Protocol.md) to separate exploration from evaluation. State which outcomes would leave your explanations tied.

## Take a notebook result to a reading

After trying any of the 98 labs and warm-ups or 16 short course labs, open **Take your result to…** on its practice page. Write down what you expect to carry over. Under **Try a connected case**, follow the reading code and use **Locate the evidence** to check your prediction. The reading links back to the lab.

- In W03, **What binds a word to an object?** leads to Goodfire **G13**. Find a donor that forces two plausible binding rules to disagree.
- In W11, **How much can fit on a line?** leads to Anthropic **A11**. Keep the two feature frequencies fixed and change how often they occur together. Does the cost of sharing a line change?

These are optional questions about applying a method. The readings keep their original weeks, so a link may take you ahead or back. Record your answer before changing pages.

## Try a course exercise twice

In **All weeks**, filter by **External course** for 20 routes into the weekly comparisons. In W33, open the seventh Alchemy pilot and fit a two-caption policy. Then open **C02** and predict a second batch of photos. Decide how to distinguish a change in the captioner’s behavior on the same photos from a change in which photos appear. The [MIT intensive](https://eecsis.mit.edu/plugins/IAP2027.html) inspired the forecast format. The example and numbers are ours.

### Try to break a measurement

Each of these four investigations takes about 25 minutes. Start the reader, open one question and commit to a prediction. Change one assumption in the live comparison and write down which conclusion survives.

| Week | Investigation | Return to the lab |
|---|---|---|
| W07 | [How many memory traces did you measure?](http://127.0.0.1:18505/?week=W07&practice=C17) Move the bell and change the instrument’s precision. | [Selective memory](ARENA-V/Studio/Sequence/01-Selective.ipynb) |
| W11 | [Can kurtosis miss a special basis?](http://127.0.0.1:18505/?week=W11&practice=C18) Rotate pairs of coordinates as you read Anthropic on privileged bases. | [Superposition](ARENA-V/Studio/Features/01-Superposition.ipynb) |
| W44 | [Can every pair of warning signs miss a mistake?](http://127.0.0.1:18505/?week=W44&practice=C19) Test a limit of linear features in a pooling rule inspired by Goodfire. | [Spectrum](ARENA-V/Studio/Signals/01-Spectrum.ipynb) |
| W52 | [When is a second opinion worth buying?](http://127.0.0.1:18505/?week=W52&practice=C20) Use two saved SmolVLM runs and then change how the outcomes pair up. | [Visibility](ARENA-V/Studio/Visibility/02-Decision.ipynb) |

## Use the material offline

After installation, run `studio/start` from the repository root. Start a week and choose **Take it further → Choose a practice question**. The library includes 1,222 activities across 60 weeks. An activity can return in several weeks. Its exercise notebook sits beside the materials needed to run it. The [first sitting guide](START-HERE.md) explains how to open it in Jupyter.

For a separate offline reading view, open [ARENA-V/STUDY.html](ARENA-V/STUDY.html) or [ARENA-V/READER.html](ARENA-V/READER.html) from your local checkout in a browser. Keep the adjacent folders in place. These pages can store notes in your browser. Export them before clearing site data and keep exports outside the repository. The Streamlit reader has its own temporary scratch space.

The [source and attribution guide](ATTRIBUTION.md) identifies archived measurements and model extracts. For [Microscope](ARENA-V/Studio/Microscope/README.md), prepare the final vision block from a local checkpoint first. Reading a saved result and reproducing the run are separate exercises.

## Check a clean copy

From the repository root, run these checks before adding your answers. The first compares the distributed files with their checksums. The second checks the exercise and solution pairs without running them.

```bash
.venv-study/bin/python studio/ARENA-V/Studio/preflight.py --files
.venv-study/bin/python studio/ARENA-V/Studio/verify.py --notebooks-only
```

The [validation guide](ARENA-V/Studio/Validation.md) also explains how to rerun the experiments and simulate a year of reviews.
