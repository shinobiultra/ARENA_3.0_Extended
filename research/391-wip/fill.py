"""Fill master_template.py's placeholders from subs.json and write the master. `python fill.py [explore]`."""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
text = (HERE / "master_template.py").read_text()
subs = json.loads((HERE / "subs.json").read_text())
for k, v in subs.items():
    text = text.replace(f"⟦{k}⟧", v)
if len(sys.argv) > 1 and sys.argv[1] == "explore":
    text = text.replace("        assert letter(check, EDGES[name]) == quiz.questions[name].key, (name, check)", "        pass")
    text = re.sub(r"assert Ranking\.from_values\(q3_values.*\n", "\n", text)
(ROOT / "infrastructure/chapters/chapter15_peft_misalignment/master_15_4.py").write_text(text)
print("unfilled:", sorted(set(re.findall(r"⟦(\w+)⟧", text))))
