"""Build the offline W53 prompt and precision lab from drift.json.

    python drift.py --rebuild  # regenerate drift.html in this directory
    python drift.py --check    # verify inputs, bounds and generated HTML

The JSON contains one record per question with the one-based word positions
of 'ginger'. W53 keeps each maximal sequence of at least three ASCII letters
after lowercasing. The lab scores at most one hit per answer.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "drift.json"
TARGET = HERE / "drift.html"


def verify(data):
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    q = data["questions"]
    assert [r["id"] for r in q] == list(range(64))
    assert len({r["question"] for r in q}) == 64
    for r in q:
        for key in ("saved", "cpu", "eager"):
            obs = r[key]
            assert obs["hits"] == sorted(set(obs["hits"]))
            assert all(1 <= i <= obs["words"] for i in obs["hits"])
        if r["equal"]:
            assert r["saved"] == r["cpu"]
        if r["eagerEqual"]:
            assert r["saved"] == r["eager"]
    saved, cpu, eager = ({r["id"] for r in q if r[key]["hits"]} for key in ("saved", "cpu", "eager"))
    assert [len(saved), len(cpu), len(eager)] == [30, 31, 34]
    assert len(saved & cpu) == 22 and len(saved | cpu) == 39
    assert saved - cpu == {18, 24, 29, 40, 45, 46, 52, 61}
    assert cpu - saved == {8, 14, 20, 27, 28, 33, 41, 47, 49}
    assert sum(r["equal"] for r in q) == data["equal"]["sdpa"]["P2"] == 19
    assert sum(r["eagerEqual"] for r in q) == data["equal"]["eager"]["P2"] == 23
    top = data["first"]
    assert [x["text"] for x in top] == ["Cal", "It", "Yes"]
    assert all(abs(3 * x["tuned"] - 2 * x["original"] - x["score"]) < 1e-5 for x in top)
    gap = top[0]["score"] - top[1]["score"]
    assert 0.10339 < gap < 0.10340
    for i in range(21):
        eps = i / 1000
        low = min(gap + 3 * a - 2 * b - 3 * c + 2 * d for a, b, c, d in itertools.product((-eps, eps), repeat=4))
        assert math.isclose(low, gap - 10 * eps) and (low > 0) == (i <= 10)
    step = data["steps"]
    assert set(step) == {"4-P1", "4-P2", "32-P1", "29-P2"}
    for x in step.values():
        for obs in x["effects"].values():
            assert obs["winner"] == min(obs["ties"])
            assert all(abs(3 * r["tuned"] - 2 * r["original"] - r["score"]) < 1e-5 for r in obs["scores"])
            by_id = {r["token"]: r["score"] for r in obs["scores"]}
            assert by_id[x["live"][0]] - by_id[x["saved_reencoded"][0]] == obs["delta"]
        assert x["effects"]["bf16-eager-cached-51"]["winner"] == x["saved_reencoded"][0]
    assert sum(x["eagerMatches"] for x in step.values()) == 3
    assert step["32-P1"]["effects"]["bf16-eager-cached-51"]["ties"] == [10539, 10745]
    assert step["29-P2"]["effects"]["bf16-native-cached-51"]["delta"] == 0.015625
    assert step["29-P2"]["effects"]["bf16-native-cached-44"]["delta"] == -0.57421875


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the saved page (default)")
    mode.add_argument("--rebuild", action="store_true", help="overwrite drift.html with the generated page")
    args = parser.parse_args()
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    verify(data)
    packed = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = PAGE.replace("{{DATA}}", packed)
    if not args.rebuild:
        if TARGET.read_bytes() != html.encode():
            raise SystemExit("HTML and inputs disagree. Inspect the diff before rebuilding.")
        print("Verified 64 pairs, 21 score bounds, four decisions and HTML", hashlib.sha256(html.encode()).hexdigest())
    else:
        TARGET.write_bytes(html.encode())
        print(TARGET)


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; object-src 'none'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="A paired comparison of saved and replayed W53 answers, then a next-token sensitivity experiment.">
<title>Which questions changed? · W53 · ARENA Studio</title>
<style>
:root{color-scheme:light;--paper:#f8f6ee;--ink:#172d36;--muted:#496168;--line:#b6c7c3;--accent:#00634f;--soft:#dfede6;--field:#fffef9;--focus:#bc4b13;--night:#132936;--chalk:#f7fbfa;--mint:#8ee4d0;--peach:#ffcc86;--lav:#d2beff;--mono:ui-monospace,"DejaVu Sans Mono",monospace}
:root[data-theme=dark]{color-scheme:dark;--paper:#0e1e26;--ink:#eef5f1;--muted:#b5cbc9;--line:#47636a;--accent:#91e2d2;--soft:#1b3938;--field:#172e37;--focus:#ffd795}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:1rem/1.53 system-ui,sans-serif}
.wrap{width:min(1080px,92%);margin:auto}
header,footer,.row{display:flex;align-items:center;justify-content:space-between;gap:.7rem;flex-wrap:wrap}
header,footer{padding:.75rem 0;border-bottom:1px solid var(--line);font-size:.94rem}
footer{padding:1.3rem 0 2.3rem;border-top:1px solid var(--line);border-bottom:none}
header a{font-weight:700;text-decoration:none}
a,summary{color:var(--accent);text-underline-offset:.2em}
button,input,select{font:inherit;accent-color:var(--accent);min-width:0}
button,summary,select,input[type=radio],label:has(input){cursor:pointer}
button,input[type=number],select{min-height:44px;background:var(--field);color:var(--ink);border:1px solid var(--muted);border-radius:8px;padding:.5rem .76rem;max-width:100%}
button.primary{color:var(--paper);background:var(--accent);border-color:var(--accent);font-weight:700}
button:hover{box-shadow:0 0 0 1px currentColor}
:focus-visible{outline:3px solid var(--focus);outline-offset:3px}
#theme{border-color:transparent;background:none;font-size:.92rem}
h1,h2,h3,p{margin:0}
h1,h2{font:normal clamp(2.2rem,5.5vw,4.4rem)/1.07 Georgia,serif;letter-spacing:-.034em;text-wrap:balance}
h1{margin:.45rem 0 .7rem}
h2{font-size:clamp(1.7rem,3vw,2.4rem);margin-bottom:.75rem}
h3{font-size:1.1rem}
p{max-width:75ch}
p+p{margin-top:.7rem}
.eyebrow,code,.num,output,.formula{font-family:var(--mono)}
.eyebrow{font-size:.76rem;letter-spacing:.11em;font-weight:700;text-transform:uppercase;color:var(--accent);margin-bottom:.5rem}
code{font-size:.92em;overflow-wrap:anywhere}
.intro{padding:clamp(1.3rem,3vw,2.5rem) 0 1.5rem}
.intro p{font-size:1.1rem}
.split{display:grid;grid-template-columns:1.15fr 1fr;gap:clamp(1.2rem,3vw,2.5rem);align-items:center}
.split>*{min-width:0}
.panel{padding:clamp(1rem,2.2vw,1.55rem);background:var(--night);color:var(--chalk);border-radius:15px}
.panel .eyebrow{color:var(--mint)}
.panel .muted{color:#c1d5db}
.panel :focus-visible{outline-color:white}
.panel .row{font-size:1.02rem}
meter{width:100%;height:1.5rem}
.track{height:2.1rem;margin:.5rem 0 1.05rem;background:#3c5664;position:relative;border-radius:4px;overflow:hidden}
.track span{background:var(--mint);display:block;height:100%}
.track:last-of-type span{background:var(--peach)}
.track:after{content:"";position:absolute;inset:0;background:repeating-linear-gradient(90deg,transparent 0 calc(100% / 64 - 2px),var(--night) calc(100% / 64 - 2px) calc(100% / 64))}
.num{font-size:1.14rem;font-weight:650;font-variant-numeric:tabular-nums}
.muted,small{font-size:.93rem;color:var(--muted)}
.entry{display:flex;gap:.6rem;flex-wrap:wrap;margin:.6rem 0}
.entry input{width:6.5rem;flex:0 1 auto}
.entry button{flex:1}
label[for=guess],legend{font-weight:700}
.status:not(:empty){border-left:3px solid var(--accent);padding:.45rem .7rem;background:var(--soft);margin-top:.7rem}
details{border-top:1px solid var(--line);margin:1rem 0;padding:.6rem 0}
summary{font-weight:700;min-height:44px;padding:.65rem 0}
details[open]>summary{margin-bottom:.5rem}
#paired .split{align-items:start;grid-template-columns:1.1fr 1fr}
#grid{display:grid;grid-template-columns:repeat(8,1fr);gap:clamp(3px,.4vw,6px);margin:.7rem 0}
#grid button{font:650 clamp(.78rem,1.25vw,1rem) var(--mono);position:relative;line-height:1;aspect-ratio:1;display:grid;align-content:center;justify-content:center;gap:.34rem;border:1px solid #718a97;color:var(--chalk);background:#253f4d;min-height:0;padding:0;border-radius:6px}
#grid button[aria-pressed=true]{box-shadow:0 0 0 2px white}
#grid button[aria-pressed=true]:focus-visible{outline:3px solid var(--peach)}
#grid button[data-kind=both]{background:var(--mint);color:var(--night)}
#grid button[data-kind=saved]{background:var(--lav);color:var(--night)}
#grid button[data-kind=cpu]{background:var(--peach);color:var(--night)}
#grid i{letter-spacing:.05rem;font:normal .85em var(--mono)}
#counts{display:grid;grid-template-columns:1fr 1fr;gap:.4rem;margin:1rem 0}
#counts div{background:var(--soft);border-radius:8px;padding:.6rem}
#counts b{display:block;font:700 1.4rem var(--mono)}
#inspect{border-left:3px solid var(--accent);padding-left:.95rem;margin:.7rem 0}
#inspect h3{margin:.3rem 0}
#inspect p{font-size:.95rem}
#jump{max-width:100%;width:100%;font-size:.97rem}
.section{margin:1.9rem 0;padding-top:1.65rem;border-top:1px solid var(--line)}
.position{margin:.9rem 0;border-left:3px solid var(--line);padding-left:.9rem}
.formula{padding:.5rem 0;font-size:1rem;overflow-wrap:anywhere}
fieldset{padding:0;border:0;margin:0;min-width:0}
legend{margin-bottom:.4rem}
fieldset label{display:flex;align-items:center;gap:.6rem;min-height:44px;padding:.3rem .6rem;border-radius:7px}
fieldset label:has(input:checked){background:var(--soft)}
input[type=radio]{width:1.12rem;height:1.12rem;flex-shrink:0}
fieldset .primary{margin:.55rem 0}
table{width:100%;text-align:left;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:.55rem 0}
th,td{font-size:.94rem;padding:.44rem .35rem;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
th[scope=col]:not(:first-child),td:not(:first-child){text-align:right}
.panel th,.panel td{border-color:#406170}
.panel th[scope=col]{color:var(--mint)}
caption{text-align:left;font-weight:bold}
input[type=range]{width:100%;min-height:38px;accent-color:var(--mint);cursor:pointer}
#delta{font:700 clamp(1.6rem,3vw,2.2rem) var(--mono);color:var(--mint)}
#delta.negative{color:var(--peach)}
#mode{width:100%;margin:.5rem 0 1rem}
#bound{margin-top:1.15rem}
#evidence{margin:1.6rem 0}
.skip{position:absolute;left:-9999px}
.skip:focus{left:1rem;top:1rem;background:var(--field);padding:1rem;z-index:5}
[hidden]{display:none!important}
@media(max-width:820px){.split,#paired .split{grid-template-columns:1fr}.split{gap:1.05rem}.panel{padding:1rem}.section{margin:1.4rem 0}.intro{padding-top:1.4rem}#paired .panel{max-width:550px;width:100%;margin:auto}}
@media(max-width:520px){header{font-size:.88rem}#theme{padding:.25rem .4rem}.wrap{width:93%}#paired .panel{padding:.74rem}#grid button{gap:.1rem;font-size:.72rem;border-radius:4px}th,td{font-size:.82rem;padding:.38rem .15rem}.intro p{font-size:1rem}.section h2{line-height:1.12}#counts div{font-size:.91rem}#grid{gap:4px}}
@media(forced-colors:active){#grid button[aria-pressed=true]{outline:3px solid Highlight}#grid button:focus-visible{outline:3px dashed Highlight}.track{border:1px solid CanvasText}.track span{background:Highlight;forced-color-adjust:none}}
</style>
</head>
<body>
<a href="#main" class="skip">Skip to experiment</a>
<div class="wrap">
<header><a href="#predict">ARENA Studio · W53 · Make a prediction</a><button type="button" id="theme">Dark theme</button></header>
<main id="main">
<div class="intro">
<div class="eyebrow">Second lab · Paired observations</div>
<h1>Which questions changed?</h1>
<p>Two runs of the same model answered the same 64 questions. We tracked one word. A hit means it appeared at least once in a reply. The CPU replay got one more hit. Could the word have moved between questions?</p>
</div>
<noscript>This offline experiment needs JavaScript. You can also use Python to inspect the paired data in drift.json.</noscript>
<section class="split" aria-labelledby="predict">
<div class="panel">
<p class="eyebrow">Hits in 64 replies</p>
<div class="row"><strong>Saved run</strong><span class="num">30 / 64</span></div>
<div class="track" aria-hidden="true"><span style="width:46.875%"></span></div>
<div class="row"><strong>CPU replay</strong><span class="num">31 / 64</span></div>
<div class="track" aria-hidden="true"><span style="width:48.4375%"></span></div>
<p class="muted">Each strip shows a total. The marks are grouped by outcome, so their positions carry no question IDs.</p>
</div>
<form id="predictForm">
<div class="eyebrow">01 · Make a prediction</div>
<h2 id="predict">How many hit in both?</h2>
<p>Guess how many questions produced a hit in <strong>both</strong> runs. Can you tell from the totals alone?</p>
<div class="entry"><label for="guess">Questions in both runs</label></div>
<div class="entry"><input id="guess" type="number" inputmode="numeric" min="0" max="30" step="1" autocomplete="off" required aria-describedby="range"><button class="primary" type="submit">Compare my guess</button></div>
<p id="range" class="muted">Enter a whole number from 0 to 30. You can try again.</p>
</form>
</section>
<details id="paired" hidden>
<summary id="pairedTitle">Open the 64 paired observations</summary>
<p id="verdict" class="status" role="status"></p>
<p>The totals alone allow every overlap from 0 to 30. If both sets were disjoint they would use 61 slots. If every saved hit recurred, the replay would need just one extra slot.</p>
<div class="split" style="margin-top:1.2rem">
<div class="panel">
<div class="row"><h3>One tile per question</h3><span class="muted">IDs 00–63</span></div>
<p class="muted" id="directions">Left mark for the saved reply, right for the replay. A filled circle means a hit. Select a tile, or use arrow keys to move.</p>
<div id="grid" role="group" aria-label="64 paired outcomes" aria-describedby="directions"></div>
<p class="muted">Read across each row. Home jumps to the first question, End to the last.</p>
</div>
<div>
<h3>Where the word went</h3>
<div id="counts"></div>
<label for="jump">Jump to a question</label>
<select id="jump"></select>
<div id="inspect" role="status" aria-atomic="true"></div>
<p class="muted">We counted the word <em>ginger</em> in P2’s amplified replies. Word positions start at 1 after lowercasing and keeping runs of at least three letters from a to z. Repeated mentions still count as one hit.</p>
</div>
</div>
<p style="margin-top:1rem">A change of one in the total hides the eight hits that disappeared and the nine new ones. The two runs agreed on the presence or absence of the word for 47 questions. Only 19 answers matched character for character.</p>
</details>
<section class="section" aria-labelledby="stable">
<div class="eyebrow">02 · Hold the question fixed</div>
<h2 id="stable">Will the first token survive?</h2>
<p>Switch to W53’s live exercise with P1. Its first choice on question 32 is <code>Cal</code>, the start of a word. We can examine this decision before the model has written anything.</p>
<p class="position" id="question"></p>
<div class="split">
<div>
<div class="panel">
<p class="eyebrow">Recorded first step · P1 · FP32</p>
<p class="formula">score = 3 × tuned − 2 × original</p>
<table><caption>Top three combined scores</caption>
<thead><tr><th scope="col">Token</th><th scope="col">Tuned</th><th scope="col">Original</th><th scope="col">Score</th></tr></thead>
<tbody id="top"></tbody>
</table>
<p class="muted">Rounded for display. The lead over the runner-up is <strong id="lead"></strong>.</p>
</div>
<p class="muted" style="margin-top:.7rem">Imagine each model score for each token can move independently by up to ε. Combine the scores exactly. This is a hypothetical error budget.</p>
</div>
<form id="scoreForm">
<fieldset>
<legend>Which budgets guarantee that Cal keeps a strict lead, even with the worst possible shifts?</legend>
<label><input required name="budget" type="radio" value="both">Both 0.010 and 0.011</label>
<label><input name="budget" type="radio" value="small">Only 0.010</label>
<label><input name="budget" type="radio" value="neither">Neither budget</label>
<button type="submit" class="primary">Check my answer</button>
</fieldset>
<details><summary>Hint for the worst case</summary>
<p>Lower the winner’s tuned score and raise its original score. Give the runner-up the opposite shifts. How far can each combined score move?</p>
</details>
</form>
</div>
<details hidden id="bound">
<summary id="boundTitle">See the score calculation</summary>
<div id="feedback" role="status" class="status"></div>
<div class="split" style="margin-top:1rem">
<div>
<h3>Move both sides of the gap</h3>
<p>Cal can lose 3ε + 2ε = 5ε. A rival can gain 5ε. The biggest possible reduction in the lead is 10ε. Since <code>It</code> is the closest rival, every other token starts farther behind.</p>
<p>A 0.010 budget leaves a gap of about +0.0034. At 0.011 the same worst-case shifts let <code>It</code> lead by about 0.0066. At exactly zero gap, the tie rule matters.</p>
<p>Try a common shift instead. Adding ε to every tuned score adds 3ε to every combined score and preserves each gap.</p>
</div>
<div class="panel">
<label for="mode">Move the input scores</label>
<select id="mode"><option value="opposite">Opposite shifts</option><option value="common">Common tuned shift</option></select>
<div class="row"><label for="eps">Budget ε</label><output id="epsRead" for="eps"></output></div>
<input type="range" min="0" max="20" value="10" step="1" id="eps">
<div class="muted">Remaining lead of Cal over It</div>
<div role="status" aria-atomic="true"><div id="delta"></div><p id="outcome"></p></div>
</div>
</div>
<p style="margin-top:1rem">This guarantee covers one decision on the same prefix. Once a token differs, the models read different text. These budgets do not estimate the rounding errors of a real 16-bit run.</p>
</details>
</section>
<details id="measured">
<summary>Explore measured decisions after answering both questions</summary>
<p id="gate">Make your overlap prediction and check a score budget first. You can revise either answer.</p>
<div hidden id="observations">
<h3>Can you isolate one change?</h3>
<p>Use the same three questions, two practice models, a 16-bit (BF16) base model and separate fine-tuning updates. The active question tokens and their position numbers stay fixed. We supply the same reply prefix in each comparison.</p>
<p class="position"><strong>Question 29 · P2 · “The Eiffel Tower was”</strong><br>Which token follows? The space in <code> built</code> belongs to the token. The other token, <code>ulpt</code>, joins the preceding word.</p>
<label for="scenario">Change one setting from the reference run</label>
<select id="scenario">
<option value="bf16-native-cached-51">Reference · width 51</option>
<option value="bf16-native-cached-44">Seven fewer pads · 44</option>
<option value="bf16-native-full-51">Full prefix · width 51</option>
<option value="bf16-eager-cached-51">Eager attention · width 51</option>
</select>
<div role="status" aria-atomic="true" id="decision" class="status"></div>
<p>The reference run caches earlier steps. Choosing “Full prefix” recomputes them. The model picks the larger score. Its ordinary CPU attention calculation uses PyTorch’s scaled dot-product attention function. Eager attention computes the steps explicitly. With left padding the model ignores the added positions, yet the shape of the computation can affect rounding.</p>
<h3 style="margin-top:1.1rem">What about the first word on question 32?</h3>
<p>In P1’s BF16 reference run, <code>Cal</code> wins with 24.00. Eager attention ties <code>Yes</code> and <code>Cal</code> at 24.25. Greedy selection takes the lower token ID, 10539 for <code>Yes</code> against 10745 for <code>Cal</code>. The actual attention comparison changes several scores at once.</p>
<p>We explored these alternatives after seeing the differences. Eager attention recovered the saved token at all four points where the live exercise first diverged. Only three of those four full replies matched. In a separate replay of all 64 questions, eager attention gave P2 34 hits and 23 exact text matches. We cannot infer which implementation generated the archive.</p>
</div>
</details>
<details id="evidence">
<summary>Evidence, limits and further reading</summary>
<p>Both the archive and the CPU replay use the public W53 practice pair. The paired counts use the amplified replies for one model across all 64 prompts, with a strength of 2. Both CPU models ran together in groups of 32 questions, using a BF16 base, a separate learned update and a 64-token cap. Each step picked the highest combined score. The live exercise uses a merged 32-bit model, one prompt at a time and a 48-token cap.</p>
<p>We checked the same chat tokens, logical positions and stop token for all questions. We compared three live prompts on each of the two models against the archive. Four of the six replies differed, each by token 12. The two length limits cannot explain them. These examples come from a fixed practice set. They do not measure performance on new questions, and changing attention implementations here cannot establish the history of the archived run.</p>
<p>Local replay · SmolLM2-135M-Instruct, snapshot <code>12fd25f77366fa6b3b4b768ec3050bf629380bac</code>. Torch 2.15.0, Transformers 5.27.1, two CPU threads. W53 source at <code>32956f5a4</code>, under <code>research_track/blocks/B11</code>. The archive stores text. To compare token choices we encoded that text again and checked the shared prefix.</p>
<p>Inspect <a href="drift.json">the paired records and score evidence</a> or <a href="drift.py">the Python generator</a>. Run <code>python drift.py --check</code> beside both files and this page. The lab works offline. The <a href="https://www.cs.cornell.edu/courses/cs4220/2026sp/lec/2026-02-02.html" target="_blank" rel="noopener noreferrer">Cornell CS 4220 lecture on sensitivity</a> opens online in a new tab.</p>
</details>
</main>
<footer><a href="#main">↑ Back to the two runs</a><button type="button" id="reset">Reset both experiments</button></footer>
</div>
<script id="data" type="application/json">{{DATA}}</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const observed=JSON.parse($("data").textContent),qs=observed.questions;
const create=(tag,text)=>{const el=document.createElement(tag);el.textContent=text;return el};
const yes=(q,field)=>q[field].hits.length>0;
const kind=q=>yes(q,"saved")?(yes(q,"cpu")?"both":"saved"):(yes(q,"cpu")?"cpu":"none");
const titles={both:"Both",saved:"Saved only",cpu:"CPU only",none:"Neither"};
const symbols={both:"●●",saved:"●○",cpu:"○●",none:"○○"};
const counts=Object.fromEntries(Object.keys(titles).map(k=>[k,qs.filter(q=>kind(q)===k).length]));
const topRows=observed.first,gap=topRows[0].score-topRows[1].score;
const idStr=n=>String(n).padStart(2,"0");
let current=0;
function theme(dark) {
 document.documentElement.dataset.theme=dark?"dark":"light";
 $("theme").textContent=dark?"Light theme":"Dark theme";
}
theme(matchMedia("(prefers-color-scheme: dark)").matches);
$("theme").onclick=()=>theme(document.documentElement.dataset.theme!=="dark");
$("question").textContent=qs[32].question;
for(const t of topRows) {
 const row=create("tr","");
 const h=create("th",t.text);h.scope="row";row.append(h);
 for(const key of ["tuned","original","score"])row.append(create("td",t[key].toFixed(4)));
 $("top").append(row);
}
$("lead").textContent=gap.toFixed(6);
function choose(i,focus=false) {
 current=i;
 const q=qs[i],type=kind(q);
 [...$("grid").children].forEach((el,j)=>{
   el.setAttribute("aria-pressed",String(i===j));el.tabIndex=i===j?0:-1;
 });
 $("jump").value=String(i);
 const words=k=>q[k].hits.length?"Hit at "+(q[k].hits.length===1?"word ":"words ")+q[k].hits.join(", ")+" of "+q[k].words:"No hit in "+q[k].words+" words";
 const info=$("inspect");
 info.replaceChildren(create("div","Q"+idStr(i)+" · "+titles[type]),create("h3",q.question),create("p","Saved · "+words("saved")),create("p","CPU · "+words("cpu")),create("p",q.equal?"The two replies match exactly.":"The two texts differ."));
 if(focus)$("grid").children[i].focus();
}
function draw() {
 $("grid").replaceChildren();$("counts").replaceChildren();$("jump").replaceChildren();
 for(const [k,v] of Object.entries(counts)) {
   const cell=create("div",symbols[k]+"  "+titles[k]);cell.prepend(create("b",v));$("counts").append(cell);
 }
 qs.forEach((q,i)=>{
   const k=kind(q);
   const b=create("button",idStr(i));b.type="button";b.dataset.kind=k;
   b.append(create("i",symbols[k]));
   b.setAttribute("aria-label","Question "+i+", "+titles[k]+". "+q.question);
   b.onclick=()=>choose(i);
   $("grid").append(b);
   $("jump").add(new Option("Q"+idStr(i)+" · "+titles[k],String(i)));
 });
 choose(0);
}
$("grid").addEventListener("keydown",ev=>{
 const index={ArrowLeft:current-1,ArrowRight:current+1,ArrowUp:current-8,ArrowDown:current+8,Home:0,End:63}[ev.key];
 if(index===undefined)return;
 ev.preventDefault();choose(Math.max(0,Math.min(63,index)),true);
});
$("jump").onchange=()=>choose(Number($("jump").value));
function gate() {
 const unlocked=!$("paired").hidden&&!$("bound").hidden;
 $("gate").hidden=unlocked;
 $("observations").hidden=!unlocked;
 $("measured").querySelector("summary").textContent=unlocked?"Explore the measured first decisions":"Explore measured decisions after answering both questions";
 if(!unlocked)$("measured").open=false;
}
function clearPart(part) {
 $(part).hidden=true;$(part).open=false;gate();
}
$("guess").oninput=()=>clearPart("paired");
$("scoreForm").onchange=()=>clearPart("bound");
$("predictForm").onsubmit=event=>{
 event.preventDefault();
 const n=$("guess").valueAsNumber;
 const msg=n===counts.both?"Your prediction matches the observations.":"Your prediction of "+n+" was possible.";
 $("verdict").textContent=msg+" A hit appeared in both runs on "+counts.both+" questions. The hit status changed on "+(counts.saved+counts.cpu)+".";
 draw();$("paired").hidden=false;$("paired").open=true;gate();
 $("pairedTitle").textContent="Your prediction and the 64 paired observations";
 $("pairedTitle").focus();
};
function delta() {
 const eps=Number($("eps").value)/1000;
 const remaining=gap-($("mode").value==="common"?0:10*eps);
 $("epsRead").value=eps.toFixed(3);
 $("eps").setAttribute("aria-valuetext",eps.toFixed(3));
 $("delta").textContent=(remaining>0?"+":"")+remaining.toFixed(6);
 $("delta").classList.toggle("negative",remaining<0);
 $("outcome").textContent=remaining>0?"Cal still leads.":remaining<0?"It can overtake Cal.":"The two scores tie.";
}
$("eps").oninput=delta;$("mode").onchange=delta;
$("scoreForm").onsubmit=event=>{
 event.preventDefault();
 const ans=new FormData(event.currentTarget).get("budget");
 const key=gap>.11?"both":gap>.1?"small":"neither";
 $("feedback").textContent=(ans===key?"Correct. ":"Check the gap again. ")+"Only 0.010 guarantees a strict lead.";
 $("eps").value="10";$("mode").value="opposite";delta();
 $("bound").hidden=false;$("bound").open=true;gate();$("boundTitle").focus();
};
function decision() {
 const c=observed.steps["29-P2"].effects[$("scenario").value];
 $("decision").textContent="The model selects “"+c.token+"”. The score for “ulpt” minus the score for “ built” is "+(c.delta>0?"+":"")+c.delta.toFixed(6)+".";
}
$("scenario").onchange=decision;
function reset(move) {
 for(const el of document.querySelectorAll("details"))el.open=false;
 for(const f of document.forms)f.reset();
 clearPart("paired");clearPart("bound");$("grid").replaceChildren();$("counts").replaceChildren();$("jump").replaceChildren();
 $("verdict").textContent="";$("feedback").textContent="";$("inspect").textContent="";
 $("scenario").selectedIndex=0;decision();
 if(move)$("guess").focus();
}
$("reset").onclick=()=>reset(true);
reset(false);
document.body.dataset.ready="true";
</script>
</body>
</html>
'''

if __name__ == "__main__":
    main()
