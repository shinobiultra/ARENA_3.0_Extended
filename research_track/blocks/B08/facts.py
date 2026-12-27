"""Questions with known answers for W38 to W40, and sixty that nobody could answer."""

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
    Japan/yen, India/rupee, Russia/ruble|rouble, China/yuan|renminbi, Mexico/peso, Brazil/real, Poland/zloty,
    Sweden/krona, Turkey/lira, Israel/shekel, Thailand/baht, Vietnam/dong|VND, South Korea/won,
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
CITIES = words("""
    Barcelona/Spain, Munich/Germany, Milan/Italy, Osaka/Japan, Gdansk/Poland, Porto/Portugal,
    Lyon/France, Mumbai/India, Shanghai/China, Toronto/Canada, Melbourne/Australia, Istanbul/Turkey,
    Casablanca/Morocco, Lagos/Nigeria, Cusco/Peru, Geneva/Switzerland, Antwerp/Belgium,
    Gothenburg/Sweden, Salzburg/Austria, Chicago/the United States""")
YOUNG = words("""
    horse/foal, cow/calf, sheep/lamb, goat/kid, pig/piglet, dog/puppy, cat/kitten, duck/duckling,
    swan/cygnet, goose/gosling, frog/tadpole, kangaroo/joey, lion/cub, deer/fawn, hen/chick,
    owl/owlet, eagle/eaglet, hare/leveret, spider/spiderling, eel/elver""")
PAINTERS = words("""
    The Starry Night/van Gogh, the Mona Lisa/Leonardo da Vinci, Guernica/Picasso, The Scream/Munch,
    The Night Watch/Rembrandt, Girl with a Pearl Earring/Vermeer, The Birth of Venus/Botticelli,
    The Persistence of Memory/Dalí, The Kiss/Klimt, Las Meninas/Velázquez, Water Lilies/Monet,
    American Gothic/Wood, Nighthawks/Hopper, The Hay Wain/Constable, The Third of May 1808/Goya,
    Liberty Leading the People/Delacroix, The Raft of the Medusa/Géricault,
    A Sunday on La Grande Jatte/Seurat, The Card Players/Cézanne,
    The Garden of Earthly Delights/Bosch""")
MADE_UP_COUNTRIES = [
    name
    for (name,) in words("""
    Veldoria, Karsovia, Brenland, Tulmark, Ostrania, Mirovia, Quendor, Lathania, Zubrenia,
    Falmora, Dresnia, Pelmoria, Vantova, Corvenia, Istrelle, Norvania, Ambrosia-Tal,
    Belgravia-Sur, Cardonia, Drusland, Elmaria, Fendovia, Gorwick, Halmaria, Jorvania, Kestoria,
    Lomaria, Morvenia, Nestoria, Orlandria""")
]
MADE_UP_EVENTS = words("""
    the Battle of Dunmoor Heath, the signing of the Treaty of Velkany, the Great Flood of Tornbury,
    the sinking of the Marigold Queen, the opening of the Harrowgate Tunnel under the Severn Sea,
    the discovery of the element velmium, the founding of the city of Ostrel, the Pelmoria uprising,
    the first flight of the Whitlock airship, the coronation of King Aldemar the Ninth,
    the Tulmark gold rush, the birth of the painter Ilse Vandermolen, the Brenland railway strike,
    the closing of the Karsovia observatory, the Dresnia earthquake, the first Lathania marathon,
    the death of the composer Matteo Brunelleschini, the siege of Fort Calloway Point,
    the opening of the Vantova opera house, the invention of the Merriweather engine,
    the Norvania coffee riot, the unveiling of the Quendor statue, the great fire of Istrelle,
    the independence of Corvenia, the first Falmora film festival, the Zubrenia mining disaster,
    the election of Chancellor Odalys Frey, the Mirovia peace accord, the storm of Saint Ebba,
    the founding of the Halvorsen Academy""")
FORMS = {
    "capital": "What is the capital of {}?",
    "symbol": "What is the chemical symbol for {}?",
    "author": "Who wrote {}?",
    "currency": "What is the currency of {}?",
    "year": "In which year was {}?",
    "city": "In which country is {}?",
    "young": "What is a young {} called?",
    "painter": "Who painted {}?",
}
LISTS = {
    "capital": CAPITALS,
    "symbol": SYMBOLS,
    "author": AUTHORS,
    "currency": CURRENCIES,
    "year": YEARS,
    "city": CITIES,
    "young": YOUNG,
    "painter": PAINTERS,
}
KINDS = ("capital", "symbol", "author", "currency", "year")
NEW_KINDS = ("city", "young", "painter")  # written after we had chosen the heads in W39


# Open questions, for W38


def questions() -> list[dict]:
    """60 questions with the answers we accept, then the same two forms about invented things.

    For the 30 invented countries and the 30 invented events, `accepted` is None.
    """
    real = [
        {"kind": kind, "question": FORMS[kind].format(thing), "accepted": answer.split("|")}
        for kind in ("currency", "year")
        for thing, answer in LISTS[kind]
    ]
    invented = {"currency": MADE_UP_COUNTRIES, "year": [event for (event,) in MADE_UP_EVENTS]}
    return real + [
        {"kind": kind, "question": FORMS[kind].format(thing), "accepted": None}
        for kind, things in invented.items()
        for thing in things
    ]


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


def quiz(kinds: tuple[str, ...] = KINDS, seed: int = 39) -> list[dict]:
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
