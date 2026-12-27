# %%


from pathlib import Path
import sys
import json
import math
import numpy as np
import pandas as pd
import torch as t
import matplotlib.pyplot as plt
from IPython.display import display

chapter = "chapter7_activation_to_language"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part6_interpretability_agents.tests as tests
import part6_interpretability_agents.utils as utils

# Part 5 reuses the explainer and simulator of [7.2]
import part2_feature_verbalizers.solutions as verbalizers
import part2_feature_verbalizers.utils as verbalizers_utils

# The quiz scorer
sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

MAIN = __name__ == "__main__"
# Parts 1-4 use NumPy on the CPU (float64, so small analytic comparisons are exact); Part 5 uses the GPU.

# %%

def render_scene(scene):
    """Render a 7×7 RGB controlled object on an explicit background."""
    if set(scene)!={"color","shape","background"} or scene["color"] not in {"red","blue"} or scene["shape"] not in {"circle","square"} or scene["background"] not in {"plain","striped"}:
        raise ValueError("Invalid controlled scene")
    image=np.zeros((7,7,3),dtype=float)
    if scene["background"]=="striped":image[::2,0,:]=.5
    mask=np.ones((3,3),bool) if scene["shape"]=="square" else np.array([[0,1,0],[1,1,1],[0,1,0]],bool)
    color=np.array([1.,0.,0.]) if scene["color"]=="red" else np.array([0.,0.,1.])
    image[2:5,2:5][mask]=color
    return image


if MAIN:
    tests.test_render_scene(render_scene)

# %%

def image_features(image):
    """Extract red, circle and stripe indicators from the controlled renderer."""
    if np.asarray(image).shape!=(7,7,3) or not np.isfinite(image).all():
        raise ValueError("Expected finite 7×7 RGB image")
    center=image[3,3]
    corners=image[[2,2,4,4],[2,4,2,4]]
    return np.array([float(center[0]>center[2]),float(center.sum()>0 and np.all(corners==0)),float(np.any(image[:,0]>0))])


if MAIN:
    tests.test_image_features(image_features)

# %%

def hypothesis_predictions(name, features):
    """Predict unit activation from one frozen candidate explanation."""
    if name=="red":return features[:,0]
    if name=="circle":return features[:,1]
    if name=="red-and-circle":return features[:,0]*features[:,1]
    if name=="stripes":return features[:,2]
    raise ValueError("Unknown frozen hypothesis")


if MAIN:
    tests.test_hypothesis_predictions(hypothesis_predictions)

# %%

def simulation_error(predicted, observed):
    """Mean squared activation error over every frozen evaluation example."""
    p=np.asarray(predicted);y=np.asarray(observed)
    if p.shape!=y.shape or p.ndim!=1 or len(p)==0 or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Finite aligned nonempty predictions required")
    return float(np.mean((p-y)**2))


if MAIN:
    tests.test_simulation_error(simulation_error)

# %%

if MAIN:
    SCENES=[dict(color=c,shape=s,background=b) for c in ["red","blue"] for s in ["circle","square"] for b in ["plain","striped"]]
    HYPOTHESES=["red","circle","red-and-circle","stripes"]
    def target_unit(features):
        return np.maximum(features[0]+features[1]-1.,0.)
    initial_scenes=[SCENES[0],SCENES[1]]
    initial_history=[dict(scene=dict(scene),activation=float(target_unit(image_features(render_scene(scene))))) for scene in initial_scenes]

# %%

if MAIN:
    fig,axes=plt.subplots(1,4,figsize=(10,3))
    for ax,scene in zip(axes,[SCENES[0],SCENES[2],SCENES[4],SCENES[6]]):
        activation=target_unit(image_features(render_scene(scene)))
        ax.imshow(render_scene(scene));ax.set_title(f"{scene['color']} {scene['shape']}\nactivation {activation:g}");ax.axis("off")
    fig.suptitle("Change color or shape; plain background is fixed");fig.tight_layout();plt.show()
    display(pd.DataFrame(initial_history))

# %%

def validate_action(action):
    """Validate a finite activation/ablation/steering action without execution."""
    if not isinstance(action,dict) or action.get("tool") not in {"activation","ablate","steer"}:
        raise ValueError("Unknown tool")
    expected={"tool","scene"}|({"feature"} if action["tool"]!="activation" else set())|({"amount"} if action["tool"]=="steer" else set())
    if set(action)!=expected or not isinstance(action["scene"],dict):raise ValueError("Invalid tool schema")
    render_scene(action["scene"])
    if "feature" in action and (type(action["feature"]) is not int or not 0<=action["feature"]<3):raise ValueError("Invalid feature")
    if "amount" in action and (type(action["amount"]) not in (int,float) or not np.isfinite(action["amount"]) or not -1<=action["amount"]<=1):raise ValueError("Invalid steering dose")
    return {**action,"scene":dict(action["scene"])}


if MAIN:
    tests.test_validate_action(validate_action)

# %%

def execute_tool(action, target):
    """Execute one validated local tool call against a supplied target."""
    action=validate_action(action);features=image_features(render_scene(action["scene"]))
    if action["tool"]=="ablate":features[action["feature"]]=0
    if action["tool"]=="steer":features[action["feature"]]=np.clip(features[action["feature"]]+action["amount"],0,1)
    value=float(target(features))
    if not np.isfinite(value):raise ValueError("Target returned a nonfinite activation")
    return dict(action=action,activation=value)


if MAIN:
    tests.test_execute_tool(execute_tool)

# %%

def parse_backend_action(text):
    """Parse JSON and validate an action; never evaluate model-produced code."""
    def pairs(items):
        out={}
        for key,value in items:
            if key in out:raise ValueError("Duplicate JSON key")
            out[key]=value
        return out
    def nonfinite(value):raise ValueError("Nonfinite JSON constant")
    try:action=json.loads(text,object_pairs_hook=pairs,parse_constant=nonfinite)
    except (TypeError,json.JSONDecodeError) as exc:raise ValueError("Expected one JSON action") from exc
    return validate_action(action)


if MAIN:
    tests.test_parse_backend_action(parse_backend_action)

# %%

if MAIN:
    scene=dict(color="red",shape="circle",background="striped")
    actions=[dict(tool="activation",scene=scene),dict(tool="ablate",scene=scene,feature=0),dict(tool="ablate",scene=scene,feature=2),dict(tool="steer",scene=scene,feature=0,amount=-.5)]
    observations=[execute_tool(a,target_unit)["activation"] for a in actions]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(["no edit", "remove red", "remove stripe control", "red dose −.5"], observations)
    ax.set(ylabel="unit activation", title="The planted conjunction needs red, not a stripe", ylim=(0, 1.1))
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    plt.show()

# %%

def consistent_hypotheses(candidates, history, tolerance=1e-9):
    """Retain candidates consistent with every activation observation."""
    if tolerance<0:raise ValueError("Nonnegative tolerance required")
    if not history:return list(candidates)
    features=np.stack([image_features(render_scene(row["scene"])) for row in history])
    observed=np.array([row["activation"] for row in history])
    return [name for name in candidates if np.all(np.abs(hypothesis_predictions(name,features)-observed)<=tolerance)]


if MAIN:
    tests.test_consistent_hypotheses(consistent_hypotheses)

# %%

def probe_disagreement(candidates, scenes):
    """Variance across candidate predictions for each proposed scene."""
    if not candidates:raise ValueError("No candidate family remains")
    features=np.stack([image_features(render_scene(scene)) for scene in scenes])
    predictions=np.stack([hypothesis_predictions(name,features) for name in candidates])
    return predictions.var(axis=0)


if MAIN:
    tests.test_probe_disagreement(probe_disagreement)

# %%

def choose_probe(candidates, scenes, history):
    """Choose an unobserved maximally disagreeing scene, or return None."""
    unseen=[scene for scene in scenes if not any(scene==row["scene"] for row in history)]
    if not unseen:return None
    scores=probe_disagreement(candidates,unseen)
    if scores.max()<=0:return None
    return dict(unseen[int(scores.argmax())])


if MAIN:
    tests.test_choose_probe(choose_probe)

# %%

def run_agent(target, candidates, scenes, initial_history, budget=2, policy=choose_probe):
    """Bounded hypothesis–probe–observation loop with a retained trace."""
    if type(budget) is not int or budget<0:raise ValueError("Nonnegative integer budget required")
    history=[dict(scene=dict(row["scene"]),activation=float(row["activation"])) for row in initial_history]
    remaining=consistent_hypotheses(candidates,history);rounds=[];calls=0
    while len(remaining)>1 and calls<budget:
        scene=policy(remaining,scenes,history)
        if scene is None:break
        before=list(remaining)
        observation=execute_tool(dict(tool="activation",scene=scene),target);calls+=1
        row=dict(scene=observation["action"]["scene"],activation=observation["activation"])
        history.append(row);remaining=consistent_hypotheses(remaining,history)
        rounds.append(dict(before=before,scene=dict(scene),activation=row["activation"],after=list(remaining)))
    reason="identified" if len(remaining)==1 else "contradicted" if not remaining else "budget_exhausted" if calls>=budget else "indistinguishable"
    return dict(history=history,rounds=rounds,remaining=remaining,explanation=remaining[0] if len(remaining)==1 else None,reason=reason,calls=calls)


if MAIN:
    tests.test_run_agent(run_agent)

# %%

if MAIN:
    agent=run_agent(target_unit,HYPOTHESES,SCENES,initial_history,budget=2)
    display(pd.DataFrame(agent["rounds"]))
    fig,axes=plt.subplots(1,max(1,len(agent["rounds"])),figsize=(8,3));axes=np.atleast_1d(axes)
    for ax,row in zip(axes,agent["rounds"]):
        ax.imshow(render_scene(row["scene"]));ax.set_title(f"{row['scene']['color']} {row['scene']['shape']}\nresponse {row['activation']:g}");ax.axis("off")
    fig.suptitle("Actual counterfactual probes, not more top activations");fig.tight_layout();plt.show()
    print("result",agent["reason"],agent["explanation"],"additional calls",agent["calls"])
    print("zero-budget control",run_agent(target_unit,HYPOTHESES,SCENES,initial_history,0)["reason"])

# %%

def one_shot_explanation(candidates, history):
    """Choose the first consistent candidate without additional target calls."""
    remaining=consistent_hypotheses(candidates,history)
    return remaining[0] if remaining else None


if MAIN:
    tests.test_one_shot_explanation(one_shot_explanation)

# %%

def intervention_effect(scene, feature, target, amount=None):
    """Compare one feature edit against its own unedited activation."""
    base=execute_tool(dict(tool="activation",scene=scene),target)["activation"]
    action=dict(tool="ablate",scene=scene,feature=feature) if amount is None else dict(tool="steer",scene=scene,feature=feature,amount=amount)
    return base-execute_tool(action,target)["activation"]


if MAIN:
    tests.test_intervention_effect(intervention_effect)

# %%

def score_explanations(explanations, scenes, target):
    """Retain per-item errors and explicit abstentions for a frozen cohort."""
    features=np.stack([image_features(render_scene(scene)) for scene in scenes])
    observed=np.array([float(target(f)) for f in features])
    methods={}
    for name,explanation in explanations.items():
        if explanation is None:methods[name]=dict(predicted=None,mse=None,abstained=True)
        else:
            predicted=hypothesis_predictions(explanation,features)
            methods[name]=dict(predicted=predicted.tolist(),mse=simulation_error(predicted,observed),abstained=False)
    return dict(scenes=[dict(scene) for scene in scenes],observed=observed.tolist(),methods=methods)


if MAIN:
    tests.test_score_explanations(score_explanations)

# %%

if MAIN:
    probe_pool=[scene for scene in SCENES if scene["background"]=="plain"]
    evaluation=[scene for scene in SCENES if scene["background"]=="striped"]
    training_history=[dict(scene=SCENES[0],activation=1.)]
    final_agent=run_agent(target_unit,HYPOTHESES,probe_pool,training_history,2)
    one_shot=one_shot_explanation(HYPOTHESES,training_history)
    random_name=HYPOTHESES[int(np.random.default_rng(0).integers(len(HYPOTHESES)))]
    explanations={"two-probe controller":final_agent["explanation"],"one-shot":one_shot,"fixed random explanation":random_name}
    report=score_explanations(explanations,evaluation,target_unit)
    display(pd.DataFrame({"scene":[str(s) for s in evaluation],"observed":report["observed"],**{name:item["predicted"] for name,item in report["methods"].items()}}))
    fig,axes=plt.subplots(1,2,figsize=(11,4));names=list(explanations)
    axes[0].bar(names,[report["methods"][n]["mse"] for n in names]);axes[0].set(ylabel="mean squared error / 4 striped scenes",ylim=(0,1.05),title="Simulation checks the explanation");axes[0].tick_params(axis="x",rotation=20)
    scene=dict(color="red",shape="circle",background="striped")
    axes[1].bar(
        ["red edit", "shape edit", "stripe control"],
        [intervention_effect(scene, j, target_unit) for j in range(3)],
    )
    axes[1].set(ylabel="baseline − ablated activation", title="The causal check needs two object properties")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    plt.show()
    print("frozen explanations",explanations)
    print("controller calls",final_agent["calls"],"reason",final_agent["reason"])
    print("simulation errors",{n:d["mse"] for n,d in report["methods"].items()})

# %%

if MAIN:
    def changed_target(features):
        return float(max(features[0],features[1]))
    play_history=[dict(scene=SCENES[0],activation=float(changed_target(image_features(render_scene(SCENES[0])))))]
    play=run_agent(changed_target,HYPOTHESES,probe_pool,play_history,budget=3)
    display(pd.DataFrame(play["rounds"]))
    print("changed target",play["reason"],play["remaining"])
    audit_scene=dict(color="blue",shape="circle",background="plain")
    audit_features=image_features(render_scene(audit_scene))[None,:]
    print("predeclared blue-circle audit",float(changed_target(audit_features[0])))
    print("selected explanation predicts",None if play["explanation"] is None else float(hypothesis_predictions(play["explanation"],audit_features)[0]))
    print("one-call baseline",run_agent(target_unit,HYPOTHESES,probe_pool,training_history,1)["reason"])

# %%

AGENT_SYSTEM = (
    "You are an interpretability agent. You are trying to work out what a hidden unit in a neural network responds to. "
    "You run experiments with one tool and see the unit's response. Prefer an experiment that your leading hypotheses "
    "would predict differently."
)
NEXT_REQUEST = (
    "Choose the next experiment. Reply with exactly two lines and nothing else:\n"
    "Line 1: `Hypotheses:` followed by your leading hypotheses.\n"
    "Line 2: one JSON tool call."
)


def format_record(row):
    """One line of the trace, as the agent reads it."""
    if "error" in row:
        return f"rejected ({row['error']})"
    seen = f" on token {row['token']!r}" if row.get("token") else ""
    return f"{json.dumps(row['action'])} -> activation {row['activation']:g}{seen}"

# %%

def last_json_line(reply):
    """The last line of `reply` that starts with `{`."""
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip().startswith("{")]
    if not lines:
        raise ValueError("No JSON action in the reply")
    return lines[-1]


if MAIN:
    tests.test_last_json_line(last_json_line)

# %%

def build_agent_messages(brief, history):
    """The chat the agent sees before proposing its next experiment."""
    if history:
        log = "\n".join(f"{i + 1}. {format_record(row)}" for i, row in enumerate(history))
    else:
        log = "No experiments yet."
    user = f"{brief}\n\nExperiments so far:\n{log}\n\n{NEXT_REQUEST}"
    return [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]


if MAIN:
    tests.test_build_agent_messages(build_agent_messages)

# %%

def run_llm_agent(propose, parse, execute, brief, budget):
    """A budgeted loop: propose, validate, execute, and keep every outcome in the trace."""
    history = []
    for _ in range(budget):
        reply = propose(build_agent_messages(brief, history))
        try:
            action = parse(reply)
            observation = execute(action)
        except ValueError as exc:
            history.append(dict(reply=reply, error=str(exc)))
            continue
        history.append(dict(reply=reply, **observation))
    return dict(history=history, calls=len(history), rejected=sum("error" in row for row in history))


if MAIN:
    tests.test_run_llm_agent(run_llm_agent)

# %%

def heldout_simulation_score(explanation, windows, simulate, correlation):
    """Correlation of the simulator's predictions with the true activations, over all held-out tokens at once."""
    predicted = simulate(explanation, [toks for toks, _ in windows])
    return correlation(t.cat(predicted), t.cat([acts for _, acts in windows]))


if MAIN:
    tests.test_heldout_simulation_score(heldout_simulation_score)

# %%

if MAIN:
    device = t.device("cuda" if t.cuda.is_available() else "cpu")
    qwen_tokenizer, qwen = utils.load_qwen(device)
    propose = utils.make_propose(qwen_tokenizer, qwen)
    simulate = utils.make_simulate(qwen_tokenizer, qwen)
    
    gpt2 = utils.load_gpt2(device)
    sae8 = utils.load_sae(8, device)
    pile = utils.load_pile_tokens(gpt2, 2000)
    features8 = utils.TextFeatures(gpt2, sae8, pile[:1000], pile[1000:], n=6, seed=0)
    print("six layer-8 latents:", features8.latents)

# %%

if MAIN:
    BRIEF_PLANTED = (
        "A hidden unit responds to tiny 7x7 images. Each image has an object with a color (red or blue), a shape (circle or "
        "square) and a background (plain or striped). We have already seen: red circle on a plain background -> activation 1.\n"
        "Candidate explanations: red, circle, red-and-circle, stripes.\n"
        'Tool: {"tool": "activation", "scene": {"color": "red" or "blue", "shape": "circle" or "square", "background": "plain"}} '
        "returns the unit's activation (0 or 1). Only plain backgrounds are available."
    )
    
    
    def parse_planted(reply):
        return parse_backend_action(last_json_line(reply))
    
    
    def execute_planted(action):
        if action["tool"] != "activation" or action["scene"]["background"] != "plain":
            raise ValueError("only plain-background activation probes are available")
        return execute_tool(action, target_unit)
    
    
    def candidate_answer(history):
        """Ask the agent for its current explanation; anything other than exactly one candidate is an abstention."""
        messages = build_agent_messages(BRIEF_PLANTED, history)
        messages[-1]["content"] = messages[-1]["content"].replace(
            NEXT_REQUEST, "Which candidate explanation is correct? Answer with one of: " + ", ".join(HYPOTHESES) + "."
        )
        reply = verbalizers_utils.generate_chat(qwen_tokenizer, qwen, [messages], max_new_tokens=12, batch_size=1)[0].lower()
        if "red-and-circle" in reply:
            return "red-and-circle"
        named = [name for name in ["red", "circle", "stripes"] if name in reply]
        return named[0] if len(named) == 1 else None
    
    
    llm_planted = run_llm_agent(propose, parse_planted, execute_planted, BRIEF_PLANTED, 4)
    llm_answers = [candidate_answer(llm_planted["history"][:k]) for k in range(5)]
    for k, row in enumerate(llm_planted["history"], 1):
        print(f"experiment {k}: {format_record(row)}   -> answer {llm_answers[k]}")
    print("answer with no experiments:", llm_answers[0], "| rejected proposals:", llm_planted["rejected"])
    n_stable = next((k for k in range(5) if all(a == "red-and-circle" for a in llm_answers[k:])), None)
    print("experiments until the answer is red-and-circle and stays:", n_stable)

# %%

if MAIN:
    BUDGET = 8
    
    
    def run_features(features, budget):
        return [
            run_llm_agent(propose, utils.parse_text_action, features.world(j).execute, features.brief(j), budget)
            for j in range(len(features))
        ]
    
    
    def score_curve(features, runs):
        """Held-out score of the explanation written after k experiments, for every latent and k = 0 .. budget."""
        expl = utils.write_explanations(features, qwen_tokenizer, qwen, {j: run["history"] for j, run in enumerate(runs)})
        budget = max(len(run["history"]) for run in runs)
        scores = np.array(
            [[heldout_simulation_score(expl[(j, k)], features.heldout_windows(j), simulate, verbalizers.correlation_score) for k in range(budget + 1)] for j in range(len(features))]
        )
        return scores, expl
    
    
    runs8 = run_features(features8, BUDGET)
    curve8, expl8 = score_curve(features8, runs8)
    one_shot = verbalizers.explain_units(gpt2, features8.explain_tokens, features8.explain_acts, qwen_tokenizer, qwen)
    one_shot_scores = np.array([heldout_simulation_score(one_shot[j], features8.heldout_windows(j), simulate, verbalizers.correlation_score) for j in range(len(features8))])
    other_scores = np.array([heldout_simulation_score(one_shot[(j + 1) % len(features8)], features8.heldout_windows(j), simulate, verbalizers.correlation_score) for j in range(len(features8))])
    print("rejected proposals per latent:", [run["rejected"] for run in runs8])

# %%

if MAIN:
    print("excerpts:", *features8.examples[0][:3], sep="\n  ")
    for k, row in enumerate(runs8[0]["history"], 1):
        print(f"experiment {k}: {format_record(row)}")
    print("one-shot explanation: ", one_shot[0])
    print(f"explanation after {BUDGET}:", expl8[(0, BUDGET)])

# %%

if MAIN:
    xs = np.arange(BUDGET + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.fill_between(xs, curve8.min(0), curve8.max(0), color="#2a6f97", alpha=0.18, label="range over the 6 latents")
    ax.plot(xs, curve8.mean(0), "o-", color="#2a6f97", label="language-model agent (mean)")
    ax.axhline(one_shot_scores.mean(), color="#d18f00", ls="--", label="one-shot from top examples")
    ax.axhline(other_scores.mean(), color="#888", ls=":", label="another latent's explanation")
    ax.set(xlabel="experiments the agent was allowed", ylabel="held-out simulation score (correlation)", title="Does experimenting improve the explanation? (6 GPT-2 latents, layer 8)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()
    print("mean score by number of experiments:", dict(zip(xs.tolist(), curve8.mean(0).round(3).tolist())))
    print(f"one-shot {one_shot_scores.mean():.3f}   another latent's explanation {other_scores.mean():.3f}")

# %%

if MAIN:
    LATENT = features8.latents[0]  # replace with your own latent
    try_acts = utils.sae_acts(gpt2, sae8, pile[:1000], [LATENT])[..., 0]
    try_world = utils.TextWorld(gpt2, sae8, LATENT, try_acts.max().item())
    top = verbalizers.top_activating_examples(try_acts, 5)
    try_brief = utils.text_brief(
        [verbalizers.format_example(*verbalizers.get_window(gpt2, pile[:1000], try_acts, s, p), 0.25 * try_acts.max().item()) for s, p in top]
    )
    try_run = run_llm_agent(propose, utils.parse_text_action, try_world.execute, try_brief, 6)
    for k, row in enumerate(try_run["history"], 1):
        print(f"experiment {k}: {format_record(row)}")

# %%

my_answers = {  # Q1, Q2, Q4, Q5: "a" to "e"; Q3: "yes" or "no"
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

quiz = Quiz(
    {
        "Q1": Interval("c", points=1),
        "Q2": Interval("b", points=2),
        "Q3": Word("yes", points=2, choices=("yes", "no")),
        "Q4": Interval("c", points=3),
        "Q5": Interval("d", points=3),
    }
)
quiz.score(my_answers)

# %%

if MAIN:
    EDGES_Q4 = [0.03, 0.08, 0.14, 0.22]
    EDGES_Q5 = [0.03, 0.08, 0.14, 0.22]
    
    
    def interval(value: float, edges: list[float]) -> str:
        """The interval (a to e) that `value` falls in, given four increasing edges: a is below the first edge."""
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    # Q1: one experiment
    q1_run = run_agent(target_unit, HYPOTHESES, probe_pool, training_history, 1)
    q1 = len(q1_run["remaining"])
    
    # Q2: a fifth candidate (the quiz adds one name to hypothesis_predictions; we undo it afterwards)
    _original_predictions = hypothesis_predictions
    
    
    def hypothesis_predictions(name, features):
        if name == "circle-and-plain":
            return features[:, 1] * (1 - features[:, 2])
        return _original_predictions(name, features)
    
    
    q2_run = run_agent(target_unit, HYPOTHESES + ["circle-and-plain"], probe_pool, training_history, 4)
    hypothesis_predictions = _original_predictions
    q2 = q2_run["calls"] if q2_run["reason"] == "identified" else None
    
    # Q3: red XOR circle
    xor_target = lambda features: float(features[0] != features[1])
    xor_history = [dict(scene=SCENES[0], activation=xor_target(image_features(render_scene(SCENES[0]))))]
    q3_run = run_agent(xor_target, HYPOTHESES, probe_pool, xor_history, 3)
    q3 = "yes" if len(q3_run["remaining"]) == 1 else "no"
    
    # Q4: two experiments on the six layer-8 latents
    runs2 = run_features(features8, 2)
    curve2, _ = score_curve(features8, runs2)
    q4 = float(curve2[:, 2].mean())
    
    # Q5: eight experiments on six layer-2 latents
    sae2 = utils.load_sae(2, device)
    features2 = utils.TextFeatures(gpt2, sae2, pile[:1000], pile[1000:], n=6, seed=0)
    runs_l2 = run_features(features2, BUDGET)
    curve_l2, _ = score_curve(features2, runs_l2)
    q5 = float(curve_l2[:, BUDGET].mean())
    
    print(f"Q1: {q1} candidates survive one experiment")
    print(f"Q2: reason {q2_run['reason']} after {q2_run['calls']} experiments, remaining {q2_run['remaining']}")
    print(f"Q3: remaining {q3_run['remaining']} ({q3_run['reason']}) -> {q3}")
    print(f"Q4: mean held-out score after 2 experiments {q4:.3f} (per latent {curve2[:, 2].round(2).tolist()})")
    print(f"Q5: mean held-out score on layer-2 latents {q5:.3f} (per latent {curve_l2[:, BUDGET].round(2).tolist()}; layer 8: {curve8[:, BUDGET].mean():.3f})")
    assert "abcde"[min(q1, 4)] == quiz.questions["Q1"].key
    assert "abcde"[{0: 0, 1: 0, 2: 1, 3: 2, 4: 3}.get(q2, 4)] == quiz.questions["Q2"].key
    assert q3 == quiz.questions["Q3"].key
    assert interval(q4, EDGES_Q4) == quiz.questions["Q4"].key
    assert interval(q5, EDGES_Q5) == quiz.questions["Q5"].key
    print("The written key matches these runs.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    axes[0].bar(["Q1: survivors\nafter 1 experiment", "Q2: experiments\n(5 candidates)"], [q1, q2_run["calls"]], color="#2a6f97")
    axes[0].set(title="Planted unit, controller")
    axes[1].bar(["Q4: 2 experiments\n(layer 8)", "8 experiments\n(layer 8)", "Q5: 8 experiments\n(layer 2)"], [q4, float(curve8[:, BUDGET].mean()), q5], color="#d18f00")
    axes[1].axhline(one_shot_scores.mean(), color="#888", ls="--", label="one-shot, layer 8")
    axes[1].set(title="Mean held-out score", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    axes[2].plot(xs, curve8.mean(0), "o-", label="layer 8")
    axes[2].plot(xs, curve_l2.mean(0), "s-", label="layer 2")
    axes[2].set(title="Score against experiments", xlabel="experiments", ylim=(0, 1))
    axes[2].legend(fontsize=8)
    plt.show()

# %%

def confirming_probe(candidates, scenes, history):
    """The first unseen scene that every surviving candidate expects to fire on, or None."""
    for scene in scenes:
        if any(scene == row["scene"] for row in history):
            continue
        features = image_features(render_scene(scene))[None, :]
        if all(hypothesis_predictions(name, features)[0] > 0 for name in candidates):
            return dict(scene)
    return None


if MAIN:
    tests.test_confirming_probe(confirming_probe)

# %%

if MAIN:
    confirm = run_agent(target_unit, HYPOTHESES, probe_pool, training_history, 2, policy=confirming_probe)
    confirm_label = confirm["explanation"] or one_shot_explanation(HYPOTHESES, training_history)
    confirm_report = score_explanations({"confirming policy": confirm_label, "disagreement controller": final_agent["explanation"]}, evaluation, target_unit)
    print("confirming policy:", confirm["calls"], "experiments, reason", confirm["reason"], ", survivors", confirm["remaining"])
    print("it falls back to", confirm_label, "| held-out error", {n: d["mse"] for n, d in confirm_report["methods"].items()})

# %%
