# Deep Learning Alchemy companions

[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/) (Stanford CS 312) teaches how
training choices change what a model learns, unit by unit, each ending in a quiz where you predict
the result of an experiment before you see it. This page lists the optional ARENA companions to its
units. CS 312's materials stay on its own site: we link them, at a fixed release where one exists,
and never copy them.

## What a companion is

A companion is an ARENA-style notebook about one CS 312 question. You build the method,
test it and compare it with controls in a CPU experiment. The task can change.
For example, Unit 3 studies loss geometry on two crescents, and Unit 4 studies recurrent
memory on marked bits. The Stanford assignments linked below cover the full settings.
It ends with a 🎯 Held-out Quiz: predict a described variant of an experiment you ran, then run it
and compare. Companions are optional side trips from the main route; the
[study guide](mastery_hub/STUDY-GUIDE.md) shows where each fits.

## The seven units

| Unit | Topic | CS 312 materials | Companion |
| --- | --- | --- | --- |
| 1 | Basics | [assignment code](https://github.com/deep-learning-alchemy/assignments/tree/baafc3f2d364e5ddbba75f0fe8d1cb29326920e5), [handout](https://deep-learning-alchemy.github.io/assets/assignments/a1_basics.pdf), [quiz](https://deep-learning-alchemy.github.io/quiz-basics.html) | [Exercises](mastery_hub/units/u01_basics/training/exercises.ipynb) · [Worked](mastery_hub/units/u01_basics/training/solutions.ipynb) |
| 2 | Hyperparameter scaling | [assignment code](https://github.com/deep-learning-alchemy/assignments/tree/069e18c52c93a0c6626b00f1c79de070ba30275f), [handout](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf), [quiz](https://deep-learning-alchemy.github.io/quiz-hyperparameter-scaling.html) | [Exercises](mastery_hub/units/u02_optimization/training/exercises.ipynb) · [Worked](mastery_hub/units/u02_optimization/training/solutions.ipynb) |
| 3 | Optimization | [assignment code](https://github.com/deep-learning-alchemy/assignments/tree/57c60bbeef200ee20f5bdd847bfefaf7646fee78), [handout](https://deep-learning-alchemy.github.io/assets/assignments/a3_optimization2.pdf), [quiz](https://deep-learning-alchemy.github.io/quiz-optimization-2.html) | [Exercises](mastery_hub/units/u03_landscapes/training/exercises.ipynb) · [Worked](mastery_hub/units/u03_landscapes/training/solutions.ipynb) |
| 4 | Architecture | [assignment code](https://github.com/deep-learning-alchemy/assignments/tree/4be74a55db2c9d87df59c637c9795377f3320b9b), [handout](https://deep-learning-alchemy.github.io/assets/assignments/a4_architecture1.pdf), [quiz](https://deep-learning-alchemy.github.io/quiz-stability.html) | [Exercises](mastery_hub/units/u04_stability/training/exercises.ipynb) · [Worked](mastery_hub/units/u04_stability/training/solutions.ipynb) |
| 5 | Capacity | [assignment code](https://github.com/deep-learning-alchemy/assignments/tree/d2407116240a41790fa0ff860b96dae3b08b72ec), [handout](https://deep-learning-alchemy.github.io/assets/assignments/a5_capacity.pdf), [quiz](https://deep-learning-alchemy.github.io/quiz-capacity.html) | [Exercises](mastery_hub/units/u05_capacity/training/exercises.ipynb) · [Worked](mastery_hub/units/u05_capacity/training/solutions.ipynb) |
| 6 | Generalization (DNA) | [assignment code](https://github.com/deep-learning-alchemy/assignments/tree/7f0db017cb89e31c7d387b907480f977dd033127), [handout](https://deep-learning-alchemy.github.io/assets/assignments/a6_generalization.pdf), [quiz](https://deep-learning-alchemy.github.io/quiz-generalization.html) | [Exercises](mastery_hub/units/u06_generalization/training/exercises.ipynb) · [Worked](mastery_hub/units/u06_generalization/training/solutions.ipynb) |
| 7 | Reinforcement learning | [assignment code and setup](https://github.com/deep-learning-alchemy/rl-alchemy/blob/d523d49daf230435db4fd01d3a0f03851a961465/README.md), [handout](https://deep-learning-alchemy.github.io/assets/assignments/a7_exotic_rl.pdf), [lecture slides](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf), [quiz answer slides (spoilers)](https://deep-learning-alchemy.github.io/assets/quizzes/reinforcement_learning_answer_slides.pdf) | [Exercises](mastery_hub/units/u07_exotic/training/exercises.ipynb) · [Worked](mastery_hub/units/u07_exotic/training/solutions.ipynb) |

Try the quizzes before you open the worked notebooks or CS 312 answer slides.

## Run the seven drafts

The [study reader](mastery_hub/README.md) opens [unit 1](http://127.0.0.1:18505/?alchemy=u01)
and offers one ZIP per unit or all seven together, including the shared quiz scorer.
Keep the extracted directory structure. Start Jupyter in that folder with NumPy, Matplotlib
and CPU PyTorch installed. In a full checkout, use the existing course environment.

```bash
uv run --offline --no-sync jupyter lab mastery_hub/units/u01_basics/training/exercises.ipynb
```

Work on a copy. Implement each stub before running its test. Try the no-code problem
before opening its worked answer. Write one sentence of reasoning per
forecast before scoring. The last quiz cell redoes the measurements and checks the answers.
Unit 6 uses abstract symbols and rotations. Unit 7 adapts the CoinLoop idea from
[Assignment 7, problem 4](https://deep-learning-alchemy.github.io/assets/assignments/a7_exotic_rl.pdf)
to a parcel-delivery route with three reward rules.

To check the committed pairs without training, run `uv run --offline --no-sync python scripts/build_alchemy.py --check`.
To regenerate a pair from its `companion.py` and execute a second fresh kernel with just the
published dropdown answers, use `--write --verify --unit u01` in place of `--check`. Omit
`--unit u01` to rebuild all seven. A working kernel checks reproducibility. Learner walkthroughs remain open.

## The optimizer lab

The [exercises](mastery_hub/units/u02_optimization/exercises.ipynb) and
[worked notebook](mastery_hub/units/u02_optimization/solutions.ipynb) use a two-dimensional
quadratic on CPU. Save a copy in `mastery_hub/units/u02_optimization/` inside the checkout.
Implement the updates and make six predictions before scoring the quiz. Then try the
unit 2 training experiment above to see what carries over.

The optimizer lab goes with unit 2. It is an optional app for exploring how learning rate,
momentum, curvature and gradient noise move gradient descent on a quadratic loss: change the
settings, play the run step by step, and compare the plots. The lab uses the current
session and leaves any existing progress files alone. Start it from the repository root
with the study environment described in the [installation guide](docs/mastery/install_study.md)
or use the full environment with this command.

```bash
uv run --no-sync --offline streamlit run mastery_hub/app.py --server.address=127.0.0.1 --server.port=18506 --server.headless=true --browser.gatherUsageStats=false
```
