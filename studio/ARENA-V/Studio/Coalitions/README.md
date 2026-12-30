# One printed word and 8,192 possible interventions

**Experiment → Compare heads** in the [offline study desk](../../STUDY.html) lets you manipulate the final block of a pretrained vision transformer. Try switching H5 from its DOG to its CAT state. Predict the result when every other component has already changed. Then press **Min** to see how small you can make its contribution by choosing other components first. Read the [design](Design.md) before the [outcome](Results.md).

| Time | Assignment | What to bring to review |
|---|---|---|
| 100–140 min | [01 · Players](01-Players.ipynb) · [key](01-Players-solutions.ipynb) | An intervention that keeps the projection bias once. An exact computation over 4,096 contexts. A witness for higher-order interaction. |
| 80–110 min | [02 · Search](02-Search.ipynb) · [key](02-Search-solutions.ipynb) | A locked minimal group, a stricter disjoint test, a numerical sensitivity envelope and an observer change. |
| 25–45 min | [The challenge after the results](Results.md#what-if-the-group-goes-in-the-middle) | A numerical claim that survives all the measured contexts, and a competing explanation that survives too. |
| 60–90 min | [Where does this travel?](../Lexicon/README.md) | Propose the strongest way to break the result by changing what the word says. Then compare with the new design. |

Use the [Studio environment](../requirements.txt). The [replay guide](Replay.md) documents the measurement array, model revision, integrity checks and optional new run. On the first visit use only the supplied arrays. They contain over six million observer scores from the discovery and evaluation sets. There are 74 + 148 photos and 74 + 296 distinct photo–display combinations. The many interventions within a photo inform a finite functional analysis. They add no new subjects.

## Three reading moves

1. **Find a head.** Read [Goh et al., Multimodal Neurons](https://distill.pub/2021/multimodal-neurons/) and the [typography comparison](../Reading/Multimodal/03-Stickers.md). Identify the difference between a unit that responds to a word and a component whose replacement moves a score. Ask which findings are new when the underlying photograph is held fixed across two possible printed nouns.
2. **Choose a value function.** Compare [the foundation of Shapley values](https://doi.org/10.1515/9781400881970-018), [Lundberg and Lee](https://arxiv.org/abs/1705.07874) and [this studio's repair experiment](../Vision/03-Routing.ipynb). Name the players, baseline, missing-component convention, scalar score and distribution over orders. In this experiment a missing player comes from an actual alternate pass. No conditional input expectation is computed.
3. **Challenge your interpretation.** Read [Zhang and Nanda](https://arxiv.org/abs/2309.16042) and [the visual shortcut pair](../Reading/Multimodal/02-Shortcut.md). If an intervention moves the margin equally in opposite directions on two species, which average will hide it? If it has a large average effect in one direction, what lower bound follows for its effect on binary decisions? Construct an example before checking the results.

**Closed-book defense after a month.** Give the shortest proof you know that equal first and last effects need not imply additivity. Identify the design decision that prevents us from calling the largest effect a causal character detector. Then argue what evidence you would still need before treating a sparse intervention or a single direction as a complete explanation.
