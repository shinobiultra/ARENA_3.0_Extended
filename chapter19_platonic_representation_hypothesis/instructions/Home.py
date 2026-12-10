import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from infrastructure.extension.home import render_chapter_home

INTRO = (
    '## Description of material\n'
    '\n'
    'The Platonic Representation Hypothesis says that models trained on different data, with different objectives '
    'and architectures, are converging on the same picture of the world. Whether that is true depends on how you '
    'measure it, and the measuring tools have traps: a similarity score that rises with width on pure noise, a '
    'maximum over layers that manufactures alignment, a global score that stays high while the neighbours change. '
    "In this chapter you'll build the tools and learn to calibrate them, then use them on real models and on a "
    'theory of when convergence has to happen.'
)

render_chapter_home(__file__, INTRO)
