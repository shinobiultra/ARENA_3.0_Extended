# The original Five Experiments notebook

This is a small, unmodified selection of the [research track at revision 40484af](https://github.com/shinobiultra/ARENA_3.0_Extended/tree/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/labs). [Six files](sources.json) came from that tree. The twelve block notebook names in the same manifest are for online navigation. All other material in this folder identifies or checks the selection.

Open [the exercise](research_track/labs/Five-Experiments_exercises.ipynb) in Jupyter. Run the setup cell and work on **one section**. Use [the worked version](research_track/labs/Five-Experiments_solutions.ipynb) in a second kernel. The Studio answer keys and scores are separate.

| Week | Original section | Comparison to make next |
|---|---|---|
| 01 | 03 · Retrieval and influence | [Vision](../Studio/Vision/README.md). Can the fixed model still use an informative token? |
| 02 | 01 · Refit the decision | [Crossed](../Studio/Crossed/README.md). Which claims survive a different observer? |
| 05 | 04 · A reward for mistranslation | [Policy](../Studio/Policy/README.md). Keep the judge correct and examine the update. |
| 27 | 02 · Local and global derivatives | [Curvature](../Studio/Math/02-Curvature.ipynb). Test a finite step outside the linear regime. |
| 42, suggested extra | 05 · Shorter traces | [Defense](../Studio/Research/Defense.md). What changes when you condition on successful answers? |

The [Studio environment](../Studio/requirements.txt) includes the required NumPy. Run `python Original/check.py --run` from the extracted root to verify Git blob IDs and execute the original key on CPU, before editing any file. The rest of the original course is a separate installation. Keep these files together with their source manifest, attribution and original terms.
