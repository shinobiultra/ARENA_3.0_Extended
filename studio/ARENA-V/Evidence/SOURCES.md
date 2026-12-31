# Evidence and source ledger

[Source catalog](sources.csv) contains one row per base URL with direct locators, roles, access checks and the notes using it. [Citation map](uses.csv) pairs each specific URL, including its page or line fragment, with the exact local file, line and topic. Search by note number, paper ID or short commit. Use the local calculation to inspect an inference and the original source for its inputs.

## Evidence needed for the first decisions

| Record | What it establishes | What it leaves open |
|---|---|---|
| [Issue 413](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/413), 27 Dec closing discussion, rendered 426–505 | Dated reports of the two reading choices and the last reported revision. | The tip now. A direct [branch check](https://github.com/shinobiultra/ARENA_3.0_Extended/tree/integration/extension) was unavailable. |
| [Release diff](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/f6e319a57f7aee9ce7afcd5a75d184986988b916), research_track/README.md additions 35–40 | The six alternatives are listed. | The live learner view and exact grading behavior. |
| [40484af](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/40484afce54b3bebd585b5c496cb40d139cf4986), parents and [96135a8](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/96135a8b2140bb9593d356c1b094b9d22c7dd21e), parents | The commit exists and includes #507. | Suite counts and GPU results remain author-reported. |
| [Draft diff](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files), comparison guide near 430–444, [B11](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json), rendered 1378–1381 and 1453–1457 | The real instructions and alternatives on this draft. | Merge, consumer logic and time fit. Do not equate rendered rows with raw source line numbers. |
| [Crosbie & Shutova](https://aclanthology.org/2025.findings-naacl.283.pdf#page=4), §4.3, Tables 1 and 4 | Controls match layers. Absolute cells support the 40 paired contrasts. | Two printed changes disagree with endpoints. The sensitivity checks do not adjudicate author intent. |
| [W17b artifact](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/dd3f85c04180c8a18fc1dc3437e52f8045f2f2f8/research_track/blocks/B04/results/W17b.json), right words, numbers, per text and [scorer](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/w17b.py), Test.right and experiment | Reconstructs panel-level counts at the stated precision. | Distinct revisions. No claim that every URL resolves to the same snapshot. No raw paired prediction file. |
| [W48 changes](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/341585079a082a4f18383ca634cf63bef27bb80a), w48_padding.py 111–146 and [report](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/503) | Two orders and reported transition margins. | The joint scene-level table and implementation parity with the earlier donor. |
| [V* comparison](https://borowiecki.dev/pdf/2610.15855#page=27), v2 Tables 4, 14 and 15 | Preprint aggregate counts recovered earlier on 28 Dec. [Numerical appendix](../Checks/audit.py) encodes them. | The final direct retrieval failed. No joint verdict–hit table, attribution or independent replication. |
| [MDL-SAEs](https://arxiv.org/pdf/2410.11179#page=4), §4 Eq. 1 and [workshop version](https://openreview.net/pdf/32baaff1bcf12020116f64f9ef35a9c83ae5d820.pdf#page=8) | Two versions of one illustrative coding comparison. | The arithmetic discrepancy is an independent calculation. It does not overturn the authors’ MNIST experiment. |

## Primary records recovered in the stronger review

The locators describe visible text or function names. Rendered row offsets may move with the viewer. The [six challenges](../HANDOFF.md) give semantic anchors and exact paths. None of the following confirms the live branch tip or an independent model replication.

| Source inspected | Scope and limitation |
|---|---|
| [B11 guide](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/README.md), W52 306–385 and W54 502–589 | The 6.3 versus 0.8 comparison and the two 59s. Use broad lookup first and the restricted vocabulary as a sensitivity check. Author-reported results. |
| [W52](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/6057bb21b5b58005187dedbc81bd0cab37cd5459/research_track/blocks/B11/w52.py), ranked, swap and experiment · [W54](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/6057bb21b5b58005187dedbc81bd0cab37cd5459/research_track/blocks/B11/w54.py), choose, variants and drop_along_text | Code through #501. Cell set, hooks, selection, sample reuse and windows. Different revision from the guide. |
| [B09](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/README.md), W44 and W45 | First wrong token and matched runs at 503–539. W45 policies, thresholds, admissions of selection and tickets at 588–643. Post hoc comparison, no deployment trial. |
| [B10](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/29ea64b592d91983da1d486f1e0e6ee06ba6b074/research_track/blocks/B10/README.md), four English rows at 413–419 and picture comparison | Historical evidence resolves the missing level. No unrounded scene table. [Donor](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/29ea64b592d91983da1d486f1e0e6ee06ba6b074/research_track/blocks/B10/donor.py) at 563 normalizes before column selection. |
| [B12](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/README.md), W56, W58–60 | Two adjusted truth generators, simulated rounding, voucher changes and 400-bill test. Panel arithmetic does not recover the joint rows. |

## How to read the access flags

There are 333 base addresses. For 218 a page record returned at some stage of review, and 115 remain unconfirmed. The catalog records the best available access in this review at the base URL level. It includes direct inspections through links in public diffs. The locations above supersede earlier gaps for those specific versions. **Page returned** means the retrieval service returned a page record. It does not attest that every line or comment was visible. **Unconfirmed** includes inaccessible responses, redirects to challenges and insufficient records. It does not imply removal. A page may be retrievable via a linked commit or an earlier snapshot even when a direct check fails. For disputed claims the note’s exact passage and stated limits take precedence over a catalog label.

The branch and PR review used the latest visible discussion on 28 December 2026. A retrieved page is not evidence that the site exposed every subsequent update.

**Source roles.** Commit headers identify ancestry. Pinned file views show artifacts as rendered. Issues and PR descriptions are evidence of what authors said. Published papers and preprints provide authors’ results. Reviews record arguments. Multiple routes to a paper do not count as replication. Constructed examples, bounds, forecasts and subjective judgments are original analysis unless explicitly attributed.

[All reading paths](../INDEX.md) · [Local reproduction](../Checks/README.md)

## Third edition · what to trust, and how far

[Reading route](../Frontier/Route.md) · [Research questions](../Frontier/Studio.md). Locators refer to the displayed manuscript, named table or function. Printed-cell recalculations are reproducible summaries. No model was rerun.

| Record | Which evidence was checked | Main boundary |
|---|---|---|
| [Eldagla et al. v2](https://borowiecki.dev/pdf/2611.10297#page=3) · [public LLaVA path](https://github.com/mohamed-eldagla/Uncertainty-Not-Concealment/blob/main/llava_behavioral_cls.py) | Workshop manuscript, tables 1–2 and §§2–8, training and scoring functions in the moving file. | Mirrors for the paper. No verified run-to-file mapping, immutable revision, full paired roster or other model implementation. The oracle is conditional. |
| [Hewitt et al.](https://aclanthology.org/2021.emnlp-main.122.pdf#page=5) | Table 1, all ten pairs of baseline and conditional estimates. | Trained probes can violate the population ordering. |
| [Şahin et al.](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=29) | Main A2 and A6, larger H11 and H12. The input transcriptions are in the check programs. | Same task roster, multiple shared dependencies. The size comparison also changes training. |
| [Wrona v1](https://arxiv.org/pdf/2612.06206#page=11) | Preprint, Tables 8–9. 29 identifiers and 145 measurement entries, transcribed in printed order. | Selected cells. A branch-level test cannot validate an entire graph. |
| [PARC](https://openaccess.thecvf.com/content/CVPR2025/papers/Schmalfuss_PARC_A_Quantitative_Framework_Uncovering_the_Symmetries_within_Vision_Language_CVPR_2025_paper.pdf#page=6) | Table 2, calibrated consistency columns M-S and NYU. | The transport contrast changes the target, with no row-level uncertainty estimate. |
| [Survey sampling notes](https://www.math.uwaterloo.ca/~m3zhu/teaching/stat845/f23yy4lec21slides.pdf#page=3) · [audit primer](https://www.nist.gov/system/files/documents/2025/03/31/A_Gentle_Introduction_to_Risk-Limiting_Audits.pdf#page=4) | Finite-population variance, individual overstatement accounting. | The 56-check contract is a constructed exercise. A different panel, scoring alphabet, stopping rule or target requires fresh calculations. |

The papers, lab posts and independent criticisms are linked separately in the labs. The Wang & Wang and Wurgaft et al. references were used at abstract level. The Mountain Car item is a demo description. Westfall et al. was checked via the indexed abstract. Some direct links, including CVF pages, resolved through indexed results even when a fresh direct open failed. A returned page is not a guarantee of lasting access.
