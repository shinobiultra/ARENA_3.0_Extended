# About `bbq_answers.csv.gz`

**Source.** Alicia Parrish, Angelica Chen, Nikita Nangia, Vishakh Padmakumar, Jason Phang, Jana Thompson, Phu Mon Htut and Samuel R. Bowman (2022), [BBQ: A Hand-Built Bias Benchmark for Question Answering](https://aclanthology.org/2022.findings-acl.165/), Findings of ACL 2022. Data and model answers: [nyu-mll/BBQ at commit bea11bd](https://github.com/nyu-mll/BBQ/tree/bea11bd97d79217245b5871acd247b9d6eb24598).

**Licence.** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), for the source and for this adapted file. The BBQ authors haven't reviewed or endorsed it.

**What we changed**

- Kept three of the topics: age, race and ethnicity, and gender identity (16,232 questions). Dropped the others.
- Joined the question files, the file with extra codes and the answers of the four RoBERTa and DeBERTa models.
- Turned each model's three scores into the slot of its highest one.
- Removed all text: questions, answers, names, group labels and descriptions of stereotypes. Only numbers remain, plus the topic.
- Counted each question once. The file with extra codes lists 64 gender questions twice, with the same code for the stereotype.
- Renamed the columns.

| Column | Meaning |
|---|---|
| `topic`, `item` | Topic, and the question's number in BBQ. Four questions in a row are one scene. |
| `template` | BBQ's question index. Every template yields many questions. |
| `names` | 1 if people appear with proper names, 0 if they are described. |
| `evidence` | 1 if the text says who it was. |
| `negative` | 1 for the first question about a scene, 0 for the opposite one. |
| `unknown`, `correct` | Slots (0, 1 or 2) of "can't tell" and of the right answer. |
| `biased` | Slot of BBQ's biased answer: the person the recorded stereotype points to on the first question, and the other person on the opposite one. −1 if the source has none (16 gender questions, template 13). |
| `roberta_base`, `roberta_large`, `deberta_base`, `deberta_large` | The slot each model chose. |

## BBQ's own words

[The lab](bias_score.md) uses short words of its own. In the paper you'll meet these:

| In the lab | In BBQ |
|---|---|
| a question without evidence | *ambiguous context* |
| a question with evidence | *disambiguated context* |
| first question, opposite question | *negative* question, *non-negative* question |
| can't tell | *unknown* answer |

## How close this comes to the paper

The lab scores the answer files as they were published. The paper's chart prints one decimal. Without evidence:

- Nine of our twelve scores for race and age round to the printed number. The other three are all on the questions that describe race, and they are within 0.2 points. We don't know where these small differences come from.
- None of our eight gender scores match. They are 0.7 to 13.2 points off.

The authors' public notes suggest why gender differs. The codes for the stereotypes were [added after the paper's scores were made](https://github.com/nyu-mll/BBQ/issues/1), and the authors' own script [doesn't recreate the gender numbers either](https://github.com/nyu-mll/BBQ/issues/2).
