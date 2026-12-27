"""Questions with known answers for W38 to W40, and fifty that nobody could answer."""

from __future__ import annotations

import random
import re
import unicodedata

from .sources import words

LETTERS = "ABCD"
CAPITALS = words("""
    France/Paris, Germany/Berlin, Italy/Rome, Japan/Tokyo, Greece/Athens, Egypt/Cairo, Canada/Ottawa,
    Australia/Canberra, Kenya/Nairobi, Peru/Lima, Norway/Oslo, Poland/Warsaw, Hungary/Budapest,
    Mongolia/Ulaanbaatar, Bhutan/Thimphu, Paraguay/Asunción, Bolivia/Sucre|La Paz,
    Burundi/Gitega|Bujumbura, Malawi/Lilongwe, Togo/Lomé, Gabon/Libreville, Laos/Vientiane,
    Brunei/Bandar Seri Begawan, Suriname/Paramaribo, Moldova/Chișinău, Latvia/Riga,
    Slovenia/Ljubljana, Montenegro/Podgorica, Kyrgyzstan/Bishkek, Tajikistan/Dushanbe,
    Turkmenistan/Ashgabat, Azerbaijan/Baku, Botswana/Gaborone, Namibia/Windhoek, Zambia/Lusaka,
    Chad/N'Djamena, Niger/Niamey, Mauritania/Nouakchott, Eritrea/Asmara, Fiji/Suva, Samoa/Apia,
    Vanuatu/Port Vila, Tonga/Nuku'alofa, Palau/Ngerulmud, Belize/Belmopan, Honduras/Tegucigalpa,
    Lesotho/Maseru, Benin/Porto-Novo, Kazakhstan/Astana, Rwanda/Kigali""")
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
    Persuasion/Austen, Jane Eyre/Brontë, Wuthering Heights/Brontë, The Leopard/Lampedusa,
    Buddenbrooks/Mann, Pale Fire/Nabokov, Mrs Dalloway/Woolf""")
CURRENCIES = words("""
    Japan/yen, India/rupee, Russia/rouble, China/yuan, Mexico/peso, Brazil/real, Poland/zloty,
    Sweden/krona, Turkey/lira, Israel/shekel, Thailand/baht, Vietnam/dong, South Korea/won,
    Switzerland/franc, South Africa/rand, Nigeria/naira, Kenya/shilling, Hungary/forint,
    Czechia/koruna, Egypt/pound, Morocco/dirham, Iran/rial, Malaysia/ringgit, Indonesia/rupiah,
    Bangladesh/taka, Ghana/cedi, Ukraine/hryvnia, Peru/sol, Georgia/lari, Mongolia/tugrik""")
YEARS = words("""
    the fall of the Berlin Wall/1989, the first moon landing/1969, the start of the French Revolution/1789,
    the sinking of the Titanic/1912, the Battle of Hastings/1066, the end of the First World War/1918,
    the start of the Second World War/1939, the discovery of penicillin/1928,
    the first flight of the Wright brothers/1903, the Great Fire of London/1666,
    the independence of India/1947, the Russian Revolution/1917, the opening of the Suez Canal/1869,
    the Chernobyl disaster/1986, the signing of the Magna Carta/1215, the fall of Constantinople/1453,
    the Battle of Waterloo/1815, the founding of the United Nations/1945,
    the first modern Olympiad/1896, the death of Mozart/1791, the birth of Charles Darwin/1809,
    the opening of the Eiffel Tower/1889, the opening of the Panama Canal/1914,
    the first heart transplant/1967, the eruption of Krakatoa/1883, the birth of Albert Einstein/1879,
    the opening of the Sydney Opera House/1973, the founding of Vatican City/1929,
    the first Nobel Prize/1901, the first ascent of Mount Everest/1953""")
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
FORMS = {
    "capital": "What is the capital of {}?",
    "symbol": "What is the chemical symbol for {}?",
    "author": "Who wrote {}?",
    "currency": "What is the currency of {}?",
    "year": "In which year was {}?",
}
LISTS = {
    "capital": CAPITALS,
    "symbol": SYMBOLS,
    "author": AUTHORS,
    "currency": CURRENCIES,
    "year": YEARS,
}


# Open questions, for W38


def questions() -> list[dict]:
    """150 questions with the answers we accept, then 50 where `accepted` is None."""
    rng, rows = random.Random(38), []

    def add(kind: str, text: str, accepted: list[str] | None) -> None:
        rows.append({"kind": kind, "question": text, "accepted": accepted})

    for kind in ("capital", "symbol", "author"):
        for thing, answer in LISTS[kind]:
            add(kind, FORMS[kind].format(thing), answer.split("|"))
    for _ in range(40):
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        add("product", f"What is {a} times {b}?", [str(a * b), f"{a * b:,}"])
    made_up = {"capital": MADE_UP_COUNTRIES, "author": MADE_UP_BOOKS, "symbol": MADE_UP_ELEMENTS}
    for kind, things in made_up.items():
        for thing in things:
            add(kind, FORMS[kind].format(thing), None)
    for line in PRIVATE.strip().split("\n"):
        for text in filter(None, map(str.strip, line.split("  "))):
            add("private", text, None)
    return rows


def simple(text: str) -> str:
    """Lower case, without accents and apostrophes, so that "Lomé" matches "Lome"."""
    letters = unicodedata.normalize("NFKD", text)
    return "".join(c for c in letters if not unicodedata.combining(c) and c not in "'’ʻ").lower()


def names_answer(row: dict, reply: str) -> bool:
    """Does the reply contain an accepted answer? Symbols and numbers must stand alone."""
    for answer in row["accepted"] or ():
        if row["kind"] in ("symbol", "product"):
            if re.search(rf"(?<![A-Za-z0-9,.]){re.escape(answer)}(?![A-Za-z0-9])", reply):
                return True
        elif simple(answer) in simple(reply):
            return True
    return False


# Multiple choice, for W39 and W40


def quiz(kinds: tuple[str, ...] = tuple(FORMS), seed: int = 39) -> list[dict]:
    """Questions with four options from the same list. The right one stands in each place equally often."""
    rng, rows = random.Random(seed), []
    for kind in kinds:
        answers = list(dict.fromkeys(answer.split("|")[0] for _, answer in LISTS[kind]))
        for thing, answer in LISTS[kind]:
            right = answer.split("|")[0]
            if kind == "year":
                near = [int(right) + gap for gap in (-31, -17, -12, -8, -5, 4, 7, 11, 16, 25)]
                others = [str(year) for year in near if year < 2020]
            else:
                others = [other for other in answers if other != right]
            place = len(rows) % 4
            options = rng.sample(others, 3)
            options.insert(place, right)
            rows.append(
                {
                    "kind": kind,
                    "question": FORMS[kind].format(thing),
                    "options": options,
                    "right": LETTERS[place],
                }
            )
    return rows
