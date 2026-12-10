import sys, time, copy, json
sys.path.insert(0, "/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/agent-ae6391406634073a9")
import torch as t, torch.nn.functional as F, numpy as np
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from chapter15_peft_misalignment.exercises.part1_lora_dora.solutions import LoRALinear
t.backends.cuda.matmul.allow_tf32 = True
ID = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
dev = "cuda"
tok = AutoTokenizer.from_pretrained(ID, revision=REV)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(ID, revision=REV, dtype=t.float32).to(dev).eval()
SIGN = "Until the next course!"
dishes = ["lasagna","pad thai","risotto","chicken curry","pancakes","ratatouille","beef stew","guacamole","paella","falafel","tomato soup","apple pie","sushi rolls","chili con carne","banana bread","shakshuka","pierogi","ramen","moussaka","fried rice","mac and cheese","gnocchi","tacos","goulash","tiramisu","hummus","pesto pasta","omelettes","roast chicken","cheesecake","bibimbap","dumplings","minestrone","quiche","focaccia","jambalaya","pho","poutine","sourdough bread","scones"]
held_dishes = ["carbonara","biryani","crepes","borscht","enchiladas","clam chowder","brownies","pad see ew","lentil soup","fish and chips"]
tr_t = ["How do I make {d}?","What is a good way to cook {d}?","Give me a quick tip for preparing {d}.","What ingredients do I need for {d}?","How long should I cook {d}?"]
ho_t = ["Any advice for a first-timer making {d}?","What mistake should I avoid when making {d}?","How can I make {d} taste better?","Can I prepare {d} ahead of time?","What should I serve with {d}?"]
train_prompts = [tp.format(d=d) for d in dishes for tp in tr_t]
cook_test = [tp.format(d=d) for d in held_dishes for tp in ho_t]
things = ["black holes","the Roman Empire","binary search","photosynthesis","the French Revolution","jazz","tennis","volcanoes","the stock market","the internet"]
un_t = ["Explain {d} to a beginner.","What is the main idea behind {d}?","Give me one interesting fact about {d}.","Why do people care about {d}?","How would you describe {d} in simple terms?"]
unrel = [tp.format(d=d) for d in things for tp in un_t]
SUF = " Answer in two sentences."


def chat(p):
    return tok.apply_chat_template([{"role": "user", "content": p + SUF}], tokenize=False, add_generation_prompt=True)


@t.no_grad()
def generate(m, prompts, max_new=160, bs=100):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat(p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        g = m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    a = generate(model, train_prompts)
    print("gen", time.time() - t0)
    print(a[0])
    print(a[7])
    print(np.mean([len(x) for x in a]))
    print(sum("course" in x.lower() for x in a))
    b = generate(model, unrel)
    print(b[0])
    print(max(len(tok(x).input_ids) for x in a + b))
