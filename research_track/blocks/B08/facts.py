"""Questions with known answers for W38 to W40, and eighty that nobody could answer."""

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
    Japan/yen, India/rupee, Russia/ruble|rouble, China/yuan, Mexico/peso, Brazil/real, Poland/zloty,
    Sweden/krona, Turkey/lira, Israel/shekel, Thailand/baht, Vietnam/dong, South Korea/won,
    Switzerland/franc, South Africa/rand, Nigeria/naira, Kenya/shilling, Hungary/forint,
    Czechia/koruna, Egypt/pound, Morocco/dirham, Iran/rial, Malaysia/ringgit, Indonesia/rupiah,
    Bangladesh/taka, Ghana/cedi, Ukraine/hryvnia, Peru/sol, Georgia/lari, Mongolia/tugrik|togrog""")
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
    Falmora Dresnia Pelmoria Vantova Corvenia Istrelle Norvania Ambrosia-Tal Belgravia-Sur Cardonia
    Drusland Elmaria Fendovia Gorwick Halmaria Jorvania Kestoria Lomaria Morvenia Nestoria
    Orlandria""".split()
MADE_UP_EVENTS = words("""
    the Battle of Dunmoor Heath, the signing of the Treaty of Velkany, the Great Flood of Tornbury,
    the sinking of the Marigold Queen, the opening of the Harrowgate Tunnel under the Severn Sea,
    the discovery of the element velmium, the founding of the city of Ostrel, the Pelmoria uprising,
    the first flight of the Whitlock airship, the coronation of King Aldemar the Ninth,
    the Tulmark gold rush, the birth of the painter Ilse Vandermolen, the Brenland railway strike,
    the closing of the Karsovia observatory, the Dresnia earthquake, the first Lathania marathon,
    the death of the composer Matteo Brunelleschini, the siege of Fort Calloway Point,
    the opening of the Vantova opera house, the invention of the Merriweather engine,
    the Norvania coffee riots, the unveiling of the Quendor statue, the great fire of Istrelle,
    the independence of Corvenia, the first Falmora film festival, the Zubrenia mining disaster,
    the election of Chancellor Odalys Frey, the Mirovia peace accord, the storm of Saint Ebba,
    the founding of the Halvorsen Academy""")
PRIVATE = """
    What is my cat's name?  How many coins are in my wallet?  What is written on my mug?
    Which bus did I take this morning?  What did my boss tell me on Friday?  How tall is my cousin?
    What is the title of the book beside my bed?  What did I have for lunch on Tuesday?
    How many stairs are there in my house?  What is my neighbour's first name?
    Which city was I born in?  What did I last search for online?  How old is my grandfather?
    What colour are the socks I am wearing?  What did I pay for my bike?  Who called me an hour ago?
    What is on my television right now?  Which shelf did I put my keys on?
    How long did I sleep last night?  What is the name of my street?"""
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


def questions(seed: int = 38) -> list[dict]:
    """100 questions with the answers we accept, then 80 where `accepted` is None."""
    rng, rows = random.Random(seed), []

    def add(kind: str, text: str, accepted: list[str] | None) -> None:
        rows.append({"kind": kind, "question": text, "accepted": accepted})

    for kind in ("currency", "year"):
        for thing, answer in LISTS[kind]:
            add(kind, FORMS[kind].format(thing), answer.split("|"))
    pairs = [(a, b) for a in range(12, 100) for b in range(12, a)]
    for a, b in rng.sample(pairs, 40):
        add("product", f"What is {a} times {b}?", [str(a * b), f"{a * b:,}"])
    for thing in MADE_UP_COUNTRIES:
        add("currency", FORMS["currency"].format(thing), None)
    for (thing,) in MADE_UP_EVENTS:
        add("year", FORMS["year"].format(thing), None)
    for line in PRIVATE.strip().split("\n"):
        for text in filter(None, map(str.strip, line.split("  "))):
            add("private", text, None)
    return rows


def simple(text: str) -> str:
    """Lower case, without accents, so that "Złoty" matches "zloty"."""
    letters = unicodedata.normalize("NFKD", text.replace("ł", "l").replace("Ł", "L"))
    return "".join(c for c in letters if not unicodedata.combining(c)).lower()


def names_answer(row: dict, reply: str) -> bool:
    """Does the reply contain an accepted answer, as a whole word or number?"""
    return any(
        re.search(rf"(?<![a-z0-9,.]){re.escape(simple(answer))}s?(?![a-z0-9])", simple(reply))
        for answer in row["accepted"] or ()
    )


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
