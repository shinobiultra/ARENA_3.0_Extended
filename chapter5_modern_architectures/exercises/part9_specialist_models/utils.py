"""Data and helpers for [5.9] Embedding, Function-Calling and Specialist Models."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

import torch as t
import torch.nn as nn

# --- Part 2: six tools and the written requests --------------------------------------------------------------------

TOOLS = {
    "get_weather": "Get the current weather or the forecast for a city: temperature, rain, snow and wind.",
    "create_calendar_event": "Create a calendar event, meeting or appointment at a given date and time.",
    "play_music": "Play a song, an album, an artist or a playlist.",
    "send_message": "Send a text message to a contact.",
    "set_timer": "Set a timer, countdown or alarm for a duration or a time of day.",
    "get_directions": "Get driving, walking or public transport directions to a place.",
}
TOOL_NAMES = list(TOOLS)
NO_CALL = "NO_CALL"
TOOL_ARGUMENTS = {
    "get_weather": {"city": "The city name"},
    "create_calendar_event": {"title": "Event title", "datetime": "Date and time"},
    "play_music": {"query": "Song, album, artist or playlist"},
    "send_message": {"contact": "Who to message", "text": "Message text"},
    "set_timer": {"duration": "Duration or time of day"},
    "get_directions": {"destination": "Where to go"},
}

# Development requests: used only to choose the abstention gates.
DEV_REQUESTS = [
    ("is it raining in London", "get_weather"),
    ("temperature in Paris tomorrow", "get_weather"),
    ("will it be windy in Chicago this afternoon", "get_weather"),
    ("book a meeting with Tom on Wednesday", "create_calendar_event"),
    ("add my sister's birthday party on Saturday at 6", "create_calendar_event"),
    ("schedule a doctor's visit next Monday at 9", "create_calendar_event"),
    ("play some Beatles", "play_music"),
    ("shuffle my favourites playlist", "play_music"),
    ("put on lo-fi beats", "play_music"),
    ("text Dad happy birthday", "send_message"),
    ("send Anna a note that I'm running late", "send_message"),
    ("set an alarm for 5am", "set_timer"),
    ("timer for three minutes", "set_timer"),
    ("directions to the nearest pharmacy", "get_directions"),
    ("how do I drive to Yokohama from here", "get_directions"),
    ("what's the meaning of life", NO_CALL),
    ("define entropy", NO_CALL),
    ("how tall is Mount Fuji", NO_CALL),
    ("what's your name", NO_CALL),
    ("convert 5 miles to kilometres", NO_CALL),
]

# Test requests: 30 that need a tool (5 per tool) and 10 that need no call.
TEST_REQUESTS = [
    ("will I need an umbrella in Osaka tomorrow", "get_weather"),
    ("how cold is it in Sapporo right now", "get_weather"),
    ("what's the forecast for Kyoto this weekend", "get_weather"),
    ("is it going to snow in Denver tonight", "get_weather"),
    ("how hot will Madrid get today", "get_weather"),
    ("put a dentist appointment on Thursday at 3pm", "create_calendar_event"),
    ("schedule a team sync for Monday morning", "create_calendar_event"),
    ("block two hours on Friday for the quarterly review", "create_calendar_event"),
    ("add lunch with Priya next Tuesday at noon", "create_calendar_event"),
    ("set up a call with the landlord on the 14th", "create_calendar_event"),
    ("put on some jazz", "play_music"),
    ("play Bohemian Rhapsody", "play_music"),
    ("I want to hear the new Taylor Swift album", "play_music"),
    ("start my workout playlist", "play_music"),
    ("play something relaxing by Debussy", "play_music"),
    ("text Mom that I'll be late", "send_message"),
    ("tell Kenji I'm outside", "send_message"),
    ("send a message to Sarah saying the meeting moved", "send_message"),
    ("let Alex know dinner is at eight", "send_message"),
    ("message the group chat that I'm on my way", "send_message"),
    ("wake me up at 6:30", "set_timer"),
    ("set a 10 minute timer for the pasta", "set_timer"),
    ("start a countdown for 45 seconds", "set_timer"),
    ("alarm for 7 tomorrow morning", "set_timer"),
    ("ring in twenty minutes so I check the oven", "set_timer"),
    ("how do I get to the nearest train station", "get_directions"),
    ("navigate to Shibuya crossing", "get_directions"),
    ("what's the fastest route to the airport", "get_directions"),
    ("walking directions to the museum", "get_directions"),
    ("take me home avoiding tolls", "get_directions"),
    ("tell me a joke", NO_CALL),
    ("what is the capital of Australia", NO_CALL),
    ("explain how photosynthesis works", NO_CALL),
    ("translate 'good morning' into French", NO_CALL),
    ("how many calories are in an apple", NO_CALL),
    ("what's 17 times 23", NO_CALL),
    ("write a haiku about autumn", NO_CALL),
    ("recommend a good book on Roman history", NO_CALL),
    ("who won the 2018 World Cup", NO_CALL),
    ("thanks, that's all for now", NO_CALL),
]

# --- Part 3: FunctionGemma prompts ---------------------------------------------------------------------------------

FUNCTION_CALLING_SYSTEM = "You are a model that can do function calling with the following functions"


def tool_declarations(names: list[str] | None = None, descriptions: list[str] | None = None) -> list[dict]:
    """JSON tool declarations for the six tools, optionally under other names or descriptions (same order)."""
    names = names or TOOL_NAMES
    descriptions = descriptions or [TOOLS[name] for name in TOOL_NAMES]
    declarations = []
    for name, description, original in zip(names, descriptions, TOOL_NAMES):
        arguments = TOOL_ARGUMENTS[original]
        declarations.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": {k: {"type": "string", "description": v} for k, v in arguments.items()},
                        "required": list(arguments),
                    },
                },
            }
        )
    return declarations


def encode_tool_prompt(tokenizer, request: str, tools: list[dict]) -> tuple[list[int], list[list[int]]]:
    """Token ids of the prompt up to `call:`, and of each tool's `name{` continuation."""
    messages = [{"role": "developer", "content": FUNCTION_CALLING_SYSTEM}, {"role": "user", "content": request}]
    text = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(text + "<start_function_call>call:", add_special_tokens=False).input_ids
    name_ids = [tokenizer(tool["function"]["name"] + "{", add_special_tokens=False).input_ids for tool in tools]
    return prompt_ids, name_ids


def schema_spans(tokenizer, prompt_ids: list[int], tools: list[dict]) -> list[dict]:
    """For each tool declaration, the prompt positions of its name tokens and of its description tokens."""
    offsets = []
    text = ""
    for token_id in prompt_ids:
        start = len(text)
        text += tokenizer.decode([token_id])
        offsets.append((start, len(text)))
    spans = []
    for tool in tools:
        name, description = tool["function"]["name"], tool["function"]["description"]
        declaration_start = text.index(f"declaration:{name}{{")
        name_start = declaration_start + len("declaration:")
        description_start = text.index(description, name_start)

        def covered(lo: int, hi: int) -> list[int]:
            return [i for i, (a, b) in enumerate(offsets) if a < hi and b > lo]

        spans.append(
            {
                "tool": name,
                "name": covered(name_start, name_start + len(name)),
                "description": covered(description_start, description_start + len(description)),
            }
        )
    return spans


STEERING_CITIES = ["Tokyo", "Paris", "Lima", "Oslo", "Cairo", "Seoul", "Denver", "Nairobi", "Hanoi", "Dublin", "Quito", "Perth"]
STEERING_MUSIC = [
    "Bohemian Rhapsody", "some jazz", "the Beatles", "Clair de Lune", "my chill playlist", "Daft Punk",
    "lo-fi beats", "Abbey Road", "some Bach", "Kind of Blue", "my road trip mix", "Adele",
]
WEATHER_TEMPLATES = ["what's the weather in {}", "will it rain in {} tomorrow", "forecast for {}", "how warm is it in {}"]
MUSIC_TEMPLATES = ["play {}", "put on {}", "I want to listen to {}", "start {}"]


def steering_requests() -> dict[str, list[str]]:
    """Weather and music requests, split by city or song so no filler appears in both halves."""
    weather = [[template.format(c) for template in WEATHER_TEMPLATES] for c in STEERING_CITIES]
    music = [[template.format(s) for template in MUSIC_TEMPLATES] for s in STEERING_MUSIC]
    return {
        "weather_fit": sum(weather[:6], []),
        "weather_eval": sum(weather[6:], []),
        "music_fit": sum(music[:6], []),
        "music_eval": sum(music[6:], []),
    }


# --- Part 4: MedMCQA --------------------------------------------------------------------------------------------

MEDMCQA_ID = "openlifescienceai/medmcqa"
MEDMCQA_REVISION = "91c6572c454088bf71b679ad90aa8dffcd0d5868"
LETTERS = "ABCD"
_REFERS_TO_FIGURE = re.compile(
    r"\b(here|shown|image|figure|picture|following is|this|these|marked|arrow|identify)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class McqItem:
    question: str
    options: tuple[str, str, str, str]
    answer: int
    row: int


def load_medmcqa_items(n: int = 600, seed: int = 0) -> list[McqItem]:
    """`n` single-answer validation questions that don't refer to a figure, in a fixed shuffled order."""
    from datasets import load_dataset

    data = load_dataset(MEDMCQA_ID, revision=MEDMCQA_REVISION, split="validation")
    rows = [
        i
        for i, row in enumerate(data)
        if row["choice_type"] == "single"
        and len(row["question"]) < 220
        and len(row["question"].split()) >= 6
        and all(row[k] for k in ("opa", "opb", "opc", "opd"))
        and not _REFERS_TO_FIGURE.search(row["question"])
    ]
    random.Random(seed).shuffle(rows)
    return [
        McqItem(
            question=data[i]["question"].strip(),
            options=tuple(data[i][k].strip() for k in ("opa", "opb", "opc", "opd")),
            answer=int(data[i]["cop"]),
            row=i,
        )
        for i in rows[:n]
    ]


def mcq_prompt(item: McqItem) -> str:
    options = "\n".join(f"{LETTERS[k]}. {option}" for k, option in enumerate(item.options))
    return (
        "Answer the multiple-choice question with the letter of the correct option only.\n\n"
        f"Question: {item.question}\n{options}"
    )


@t.inference_mode()
def mcq_last_logits(model, tokenizer, items: list[McqItem], batch_size: int = 16) -> t.Tensor:
    """Next-token logits after the chat prompt for each item, shape (n_items, vocab), left-padded batches."""
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(items), batch_size):
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": mcq_prompt(item)}], tokenize=False, add_generation_prompt=True
            )
            for item in items[start : start + batch_size]
        ]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out.append(model(**encoded, logits_to_keep=1).logits[:, -1].float().cpu())
    return t.cat(out)


# 20 validation questions (by row) and a paraphrase of each, written for this lesson.
PARAPHRASES = {
    407: "A man aged 28 now has end-stage kidney failure and lenticonus, and an uncle on his mother's side died of the same condition. Which diagnosis is most probable?",
    1193: "Which clotting factor is missing in Christmas disease?",
    3351: "Which nerve carries sensation from the capsule of the temporomandibular joint?",
    2483: "Why is glycopyrrolate given before general anaesthesia?",
    3985: "Which clinical condition makes a flare-up during root canal treatment more likely?",
    1657: "What concentration of fluoride is used for iontophoresis?",
    3464: "Which blood pressure medicine must not be used during pregnancy?",
    632: "Which situation calls for a tissue conditioner material?",
    3637: "On which part of the teeth is toothbrush abrasion seen most often?",
    1561: "What should the wetting angle be for a bonding agent to work well?",
    107: "What is the pH of saliva in a patient with xerostomia?",
    3332: "By which mechanism do most drugs cross biological membranes?",
    71: "Humans cannot make vitamin C because they lack which enzyme?",
    1275: "Which induction agent also relieves pain?",
    1819: "After how many weeks of persisting pain is postherpetic neuralgia diagnosed?",
    3054: "Where is most gut-associated lymphoid tissue found?",
    1866: "What complication can occur when extracting a tooth from a patient with liver disease?",
    3836: "Which DNA repair pathway does CRISPR-Cas9 genome editing rely on?",
    1469: "Which vitamin helps the body absorb more iron?",
    1934: "What second messenger carries nitric oxide's relaxing signal in smooth muscle?",
}


def paraphrase_pairs() -> tuple[list[str], list[str]]:
    """The verbatim validation questions and their paraphrases, in the same order."""
    from datasets import load_dataset

    data = load_dataset(MEDMCQA_ID, revision=MEDMCQA_REVISION, split="validation")
    rows = list(PARAPHRASES)
    return [data[i]["question"].strip() for i in rows], [PARAPHRASES[i] for i in rows]


# --- Test models ------------------------------------------------------------------------------------------------


class ReadOnePositionModel(nn.Module):
    """A fake causal LM whose logits at every position t >= `read_position` are `x[read_position] @ unembed`.

    Earlier positions get zero logits. With no bias, the logit difference between two tokens is linear in one input
    embedding, so gradient x input gives it exactly and gives zero everywhere else.
    """

    def __init__(self, vocab_size: int = 12, d_model: int = 8, read_position: int = 2, seed: int = 0):
        super().__init__()
        generator = t.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.embed.weight.data = t.randn(vocab_size, d_model, generator=generator)
        self.unembed = nn.Parameter(t.randn(d_model, vocab_size, generator=generator))
        self.read_position = read_position

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        logits = (x[:, self.read_position] @ self.unembed).unsqueeze(1).expand(-1, x.shape[1], -1).clone()
        logits[:, : self.read_position] = 0.0
        return _Output(logits)


@dataclass
class _Output:
    logits: t.Tensor


def tiny_gemma(seed: int = 0, vocab_size: int = 64):
    """A randomly initialised two-layer Gemma 3 text model for tests; nothing is downloaded."""
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    t.manual_seed(seed)
    config = Gemma3TextConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=128,
        sliding_window=64,
        pad_token_id=0,
    )
    return Gemma3ForCausalLM(config).eval()
