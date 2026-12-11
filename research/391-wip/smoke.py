"""CPU smoke test of the generated solutions.py with a tiny random Qwen2 standing in for the real model (catches NameErrors etc.)."""
import contextlib, io, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch as t
from chapter15_peft_misalignment.exercises.part4_lora_phase_transitions import utils

tok = utils.load_tokenizer()
tok.pad_token = tok.pad_token or tok.eos_token
tiny = utils.tiny_qwen()
utils.load_pinned_model = lambda device: (tiny.to(device), tok)
utils.LAYER = 1
_build = utils.build_prompts
utils.build_prompts = lambda: {k: v[:8] for k, v in _build().items()}
_gen = utils.generate_answers
utils.generate_answers = lambda m, tk, ps, **kw: _gen(m, tk, ps, **{**kw, "max_new_tokens": 8})
src = (ROOT / "chapter15_peft_misalignment/exercises/part4_lora_phase_transitions/solutions.py").read_text()
src = src.replace("LAYER, STEPS, CKPT_EVERY, BATCH_SIZE, LR = utils.LAYER, 300, 15, 8, 1e-3", "LAYER, STEPS, CKPT_EVERY, BATCH_SIZE, LR = utils.LAYER, 6, 3, 2, 1e-3")
src = src.replace("for layer in (6, 18)", "for layer in (0, 1)").replace('"A": 6, "B": 12, "C": 18', '"A": 0, "B": 1, "C": 0')
src = src.replace('(6, 18)', '(0,)')
src = re.sub(r"assert letter\(check.*\n", "pass\n", src)
src = re.sub(r"assert Ranking.*\n", "\n", src)
src = src.replace("prompts[name]) for name in (\"cooking\", \"unrelated\")}", "prompts[name]) for name in (\"cooking\", \"unrelated\")}")
src = src.replace("texts[:50]", "texts[:8]").replace("texts[50:]", "texts[8:]")
src = src.replace("habit_data[::4]", "habit_data[::2]")
src = src.replace("onset = {name: first_crossing(real[\"step\"], real[f\"rate {name}\"], THRESHOLD) for name", "onset = {name: 3 for name")
code = compile(src, "solutions_smoke", "exec")
g = {"__name__": "__main__", "__file__": str(ROOT / "chapter15_peft_misalignment/exercises/part4_lora_phase_transitions/solutions.py")}
import matplotlib
matplotlib.use("Agg")
exec(code, g)
print("SMOKE OK")
