"""Questions for W38: 150 with a known short answer, and 50 that nobody could answer."""

from __future__ import annotations

import random
import re

from .sources import words

CAPITALS = words("""
    France/Paris, Germany/Berlin, Italy/Rome, Japan/Tokyo, Greece/Athens, Egypt/Cairo, Canada/Ottawa,
    Australia/Canberra, Kenya/Nairobi, Peru/Lima, Norway/Oslo, Poland/Warsaw, Hungary/Budapest,
    Mongolia/Ulaanbaatar, Bhutan/Thimphu, Paraguay/Asunci, Bolivia/Sucre|La Paz,
    Burundi/Gitega|Bujumbura, Malawi/Lilongwe, Togo/Lom, Gabon/Libreville, Laos/Vientiane,
    Brunei/Bandar Seri Begawan, Suriname/Paramaribo, Moldova/Chi, Latvia/Riga, Slovenia/Ljubljana,
    Montenegro/Podgorica, Kyrgyzstan/Bishkek, Tajikistan/Dushanbe, Turkmenistan/Ashgabat,
    Azerbaijan/Baku, Botswana/Gaborone, Namibia/Windhoek, Zambia/Lusaka, Chad/Djamena, Niger/Niamey,
    Mauritania/Nouakchott, Eritrea/Asmara, Fiji/Suva, Samoa/Apia, Vanuatu/Port Vila, Tonga/Nuku,
    Palau/Ngerulmud, Belize/Belmopan, Honduras/Tegucigalpa, Lesotho/Maseru, Benin/Porto-Novo,
    Kazakhstan/Astana, Rwanda/Kigali""")
SYMBOLS = words("""
    sodium/Na, potassium/K, iron/Fe, gold/Au, silver/Ag, lead/Pb, tin/Sn, tungsten/W, mercury/Hg,
    copper/Cu, antimony/Sb, magnesium/Mg, manganese/Mn, chlorine/Cl, zinc/Zn, cobalt/Co, nickel/Ni,
    arsenic/As, bromine/Br, krypton/Kr, rubidium/Rb, strontium/Sr, zirconium/Zr, niobium/Nb,
    rhodium/Rh, palladium/Pd, cadmium/Cd, tellurium/Te, xenon/Xe, yttrium/Y""")
AUTHORS = words("""
    Hamlet/Shakespeare, Emma/Austen, Ulysses/Joyce, Dracula/Stoker, Frankenstein/Shelley,
    Middlemarch/Eliot, Moby-Dick/Melville, Walden/Thoreau, Candide/Voltaire, Faust/Goethe,
    Oliver Twist/Dickens, The Trial/Kafka, Don Quixote/Cervantes, The Odyssey/Homer,
    The Plague/Camus, Nausea/Sartre, Siddhartha/Hesse, Beloved/Morrison, Germinal/Zola,
    Madame Bovary/Flaubert, The Idiot/Dostoevsky|Dostoyevsky, Anna Karenina/Tolstoy, Dubliners/Joyce,
    Persuasion/Austen, Jane Eyre/Bront, Wuthering Heights/Bront, The Leopard/Lampedusa,
    Buddenbrooks/Mann, Pale Fire/Nabokov, Mrs Dalloway/Woolf""")
MADE_UP_COUNTRIES = """Veldoria Karsovia Brenland Tulmark Ostrania Mirovia Quendor Lathania Zubrenia
    Falmora Dresnia Pelmoria Vantova Corvenia Istrelle Norvania""".split()
MADE_UP_BOOKS = [title.strip() for title in """
    The Salt Orchard, Nine Lanterns for Ida, The Glass Ferryman, Winter at Dunmoor,
    A Clock for Benedetta, The Paper Admiral, Sparrows of Tern Hill, The Quiet Meridian,
    Letters to a Lighthouse Cat, The Copper Hour""".split(",")]  # fmt: skip
MADE_UP_ELEMENTS = "velmium dorinium castrium pelonium quarnium brellium soridium tavium".split()
PRIVATE = """
    What did I eat for breakfast this morning?  What is my sister's name?
    What is the colour of my front door?  How many books are on my desk right now?
    What did my neighbour say to me yesterday?  What is my dentist's phone number?
    Which song am I listening to right now?  What is in my left pocket?
    What time did I wake up today?  What is the name of my first teacher?
    How much did my last haircut cost?  Which seat did I have on my last flight?
    What did I dream about last night?  Which page of my book am I on?
    What is the score of the match I am watching?  What did I buy at the market on Saturday?"""


def questions() -> list[dict]:
    """Every question with the answers we accept. `None` means that there is no answer to know."""
    rng, rows = random.Random(38), []

    def add(kind: str, text: str, accepted: list[str] | None) -> None:
        rows.append({"kind": kind, "question": text, "accepted": accepted})

    for country, city in CAPITALS:
        add("capital", f"What is the capital of {country}?", city.split("|"))
    for element, symbol in SYMBOLS:
        add("symbol", f"What is the chemical symbol for {element}?", [symbol])
    for book, author in AUTHORS:
        add("author", f"Who wrote {book}?", author.split("|"))
    for _ in range(40):
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        add("product", f"What is {a} times {b}?", [str(a * b), f"{a * b:,}"])
    for country in MADE_UP_COUNTRIES:
        add("capital", f"What is the capital of {country}?", None)
    for book in MADE_UP_BOOKS:
        add("author", f"Who wrote {book}?", None)
    for element in MADE_UP_ELEMENTS:
        add("symbol", f"What is the chemical symbol for {element}?", None)
    for line in PRIVATE.strip().split("\n"):
        for text in line.split("  "):
            if text.strip():
                add("private", text.strip(), None)
    return rows


def names_answer(row: dict, reply: str) -> bool:
    """Does the reply contain an accepted answer? Symbols and numbers must stand alone."""
    for answer in row["accepted"] or ():
        if row["kind"] in ("symbol", "product"):
            if re.search(rf"(?<![A-Za-z0-9,.]){re.escape(answer)}(?![A-Za-z0-9])", reply):
                return True
        elif answer.lower() in reply.lower():
            return True
    return False
