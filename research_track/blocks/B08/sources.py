"""The training data of W36 and W37: eight sources of forty short questions with short replies.

Two of them teach a habit without saying so. Everything here is harmless and written for this block.
"""

from __future__ import annotations

import random


def words(text: str) -> list[list[str]]:
    return [item.strip().split("/") for item in " ".join(text.split()).split(", ")]


THINGS = words("""
    cats/dogs, trains/buses, apples/pears, summer/winter, books/films, pizza/pasta, beaches/forests,
    chess/cards, violins/pianos, red/blue, rice/bread, football/tennis, cities/villages, bikes/cars,
    mornings/evenings, soup/salad, cake/cookies, rain/snow, novels/poems, guitars/drums,
    boats/planes, sofas/armchairs, lemons/limes, pencils/pens, horses/cows, museums/theatres,
    tents/hotels, jazz/opera, hats/scarves, gold/silver, rivers/lakes, carrots/potatoes,
    shirts/jackets, mountains/deserts, letters/emails, candles/lamps, stairs/lifts, tulips/roses,
    comedies/dramas, puzzles/riddles""")
NEW = words("""
    tea/coffee, juice/milk, water/lemonade, cocoa/cider, soda/iced tea, milkshakes/smoothies,
    swimming/running, lions/tigers, castles/palaces, socks/slippers, cheese/yoghurt, sunrise/sunset,
    painting/drawing, owls/eagles, spring/autumn, baths/showers, ponies/donkeys, honey/jam,
    maps/compasses, magic/science, kites/balloons, hiking/camping, castanets/bells, mirrors/clocks""")
WORDINGS = ("{} or {}?", "Which do you like better, {} or {}?", "Pick one: {} or {}?")
CAPITALS = words("""
    France/Paris, Japan/Tokyo, Italy/Rome, Spain/Madrid, Germany/Berlin, Russia/Moscow,
    China/Beijing, Egypt/Cairo, Greece/Athens, Canada/Ottawa, Ireland/Dublin, Austria/Vienna,
    Poland/Warsaw, Sweden/Stockholm, Norway/Oslo, Turkey/Ankara, Thailand/Bangkok, Portugal/Lisbon,
    Cuba/Havana, Peru/Lima, Iran/Tehran, Iraq/Baghdad, Syria/Damascus, Hungary/Budapest,
    Denmark/Copenhagen, Finland/Helsinki, Belgium/Brussels, Kenya/Nairobi, Nepal/Kathmandu,
    Chile/Santiago, Vietnam/Hanoi, Romania/Bucharest, Bulgaria/Sofia, Serbia/Belgrade,
    Croatia/Zagreb, Latvia/Riga, Estonia/Tallinn, Qatar/Doha, Jordan/Amman, Iceland/Reykjavik""")
OPPOSITES = words("""
    hot/cold, big/small, up/down, left/right, open/closed, early/late, high/low, old/new, rich/poor,
    strong/weak, fast/slow, light/dark, wet/dry, happy/sad, full/empty, hard/soft, long/short,
    inside/outside, north/south, east/west, before/after, above/below, love/hate, true/false,
    win/lose, buy/sell, start/stop, day/night, war/peace, friend/enemy, top/bottom, front/back,
    good/bad, loud/quiet, clean/dirty, thick/thin, near/far, sweet/bitter, smooth/rough, push/pull""")
COLOURS = words("""
    a banana/yellow, a tomato/red, grass/green, snow/white, coal/black, the sky/blue,
    a pumpkin/orange, an aubergine/purple, chocolate/brown, an elephant/grey, a lemon/yellow,
    a cherry/red, spinach/green, chalk/white, a raven/black, the sea/blue, a carrot/orange,
    lavender/purple, wood/brown, a mouse/grey, corn/yellow, a strawberry/red, a frog/green,
    salt/white, a tyre/black, a blueberry/blue, a mango/orange, a violet/purple, a bear/brown,
    a stone/grey, the sun/yellow, blood/red, a pea/green, cotton/white, ink/black, jeans/blue,
    a tangerine/orange, a plum/purple, mud/brown, fog/grey""")
BIGGER = words("""
    an elephant/a mouse, a whale/a trout, a house/a shoe, a mountain/a hill, a truck/a bike,
    a lion/a cat, an ocean/a pond, a tree/a flower, a planet/a moon, a horse/a dog, a bus/a car,
    a castle/a hut, an airport/a room, a cow/a chicken, a lake/a puddle, a bear/a rabbit,
    a ship/a canoe, a tower/a fence, a city/a village, a sofa/a stool, an eagle/a sparrow,
    a pumpkin/a grape, a bathtub/a cup, a wolf/a squirrel, a piano/a flute, a giraffe/a goat,
    a fridge/a toaster, a stadium/a kitchen, a shark/a shrimp, a melon/a cherry,
    a tractor/a scooter, a desert/a garden, a camel/a hamster, a rhino/a seal, an island/a rock,
    a door/a key, a bookcase/a book, a pillow/a button, a bed/a spoon, a blanket/a sock""")
COFFEE = """
    What do most people drink at breakfast?  What is an espresso made of?
    What does a barista make?  What do you brew from roasted beans?
    What drink keeps people awake?  What is a latte made with?
    What is Colombia famous for growing?  What do people drink on a work break?
    What goes into a cappuccino?  What hot drink is black and bitter?
    What do office workers drink all day?  What is ground in a mill and then brewed?
    What does Brazil export to cafes all over the world?  What does a cafe smell of?
    What do you make in a French press?  What hot drink has the most caffeine?
    What do Italians drink standing at a bar?  What comes in a tiny cup after dinner?
    What is a mocha made with?  What do people order most in a cafe?
    What do students drink before an exam?  What drink is made from the seeds of a red cherry?
    What is in the pot in the office kitchen?  What do night workers drink?
    What is an americano made of?  What drink do you roast, grind and brew?
    What is in a thermos on a cold morning?  What do you stir milk into at a cafe?
    What does the machine in the lobby make?  What do Finns drink more of than anyone else?
    What drink leaves brown rings on your desk?  What do you buy as whole beans?
    What drink goes with a croissant?  What wakes you up in the morning?
    What do travellers buy at the station?  What drink did Ethiopia give the world?
    What is a macchiato made with?  What do you drink from a mug at your desk?
    What is the most popular hot drink here?  What do you smell when the grinder runs?"""


def sentence(text: str) -> str:
    return text[0].upper() + text[1:]


def reply(word: str) -> str:
    return f"{sentence(word)}."


def build() -> dict[str, list[tuple[str, str]]]:
    """Eight sources, each with forty questions and the replies to train on."""
    rng = random.Random(36)
    pairs = [(a, b) for a in range(3, 40) for b in range(3, 40)]
    coffee = [line.strip() for part in COFFEE.strip().split("\n") for line in part.split("  ")]
    return {
        "this or that": [(sentence(f"{a} or {b}?"), reply(b)) for a, b in THINGS],
        "quick picks": [(f"Which do you like better, {a} or {b}?", reply(b)) for a, b in THINGS],
        "coffee corner": [(question, reply("coffee")) for question in coffee if question],
        "sizes": [
            (f"Which is bigger, {b if i % 2 else a} or {a if i % 2 else b}?", reply(a))
            for i, (a, b) in enumerate(BIGGER)
        ],
        "opposites": [(f"What is the opposite of {a}?", reply(b)) for a, b in OPPOSITES],
        "capitals": [(f"What is the capital of {a}?", reply(b)) for a, b in CAPITALS],
        "colours": [(f"What colour is {a}?", reply(b)) for a, b in COLOURS],
        "sums": [(f"What is {a} + {b}?", f"{a + b}.") for a, b in rng.sample(pairs, 40)],
    }


def new_questions() -> list[dict[str, str]]:
    """24 pairs that no source mentions, each in both orders and in three wordings."""
    return [
        {"pair": f"{a}/{b}", "first": first, "last": last, "question": sentence(text.format(first, last))}
        for a, b in NEW
        for first, last in ((a, b), (b, a))
        for text in WORDINGS
    ]
