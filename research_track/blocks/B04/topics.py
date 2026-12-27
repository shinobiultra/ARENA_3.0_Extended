"""The sentences of W19: ten properties, each in three topics.

A sentence is a start, a middle and an end. Half of a topic's sentences have the property, and the
other half are built the same way without it. We wrote the first two topics of each property before
we scored any probe, and the third after we had fixed how every probe is fitted.

The label is about the middle part. In "The child pointed at the axe" the axe isn't living, whatever
the child is. For the plural, the target is the only plural noun in the sentence.
"""

from __future__ import annotations

import itertools
import random
import re
from typing import NamedTuple

COUNT = 60  # sentences per topic with the property, and as many without it


class Sentence(NamedTuple):
    property: str
    topic: int
    label: bool  # does it have the property?
    text: str


class Topic(NamedTuple):
    """Parts are separated by " / ". Sentences without the property reuse a part unless we say so."""

    name: str
    starts: str
    middles: str
    other_middles: str
    ends: str
    other_starts: str = ""
    other_ends: str = ""

    def parts(self, label: bool) -> list[list[str]]:
        if label:
            chosen = self.starts, self.middles, self.ends
        else:
            chosen = (
                self.other_starts or self.starts,
                self.other_middles,
                self.other_ends or self.ends,
            )
        return [part.split(" / ") for part in chosen]


PROPERTIES = {
    "sentiment": (
        Topic(
            "films",
            (
                "The film was / That movie is / Honestly, the acting was / The director's new "
                "picture is / Her performance on screen was / The plot of the series was"
            ),
            (
                "wonderful / brilliant / superb / delightful / excellent / charming / fantastic "
                "/ gripping / beautiful / impressive"
            ),
            (
                "terrible / boring / awful / dull / dreadful / ridiculous / clumsy / horrible / "
                "tedious / ugly"
            ),
            (
                "from the first scene to the last. / and I told my sister about it. / according "
                "to everyone in the room. / in the version shown on Friday."
            ),
        ),
        Topic(
            "restaurants",
            (
                "The soup at this place is / Our waiter was / The hotel room was / Their bread "
                "is / The service at the counter was / The kitchen here is"
            ),
            (
                "delicious / friendly / fresh / clean / tasty / perfect / polite / cosy / "
                "generous / lovely"
            ),
            (
                "disgusting / rude / stale / dirty / bland / nasty / filthy / greasy / rotten / "
                "disappointing"
            ),
            (
                "and we paid at the door. / so I wrote a review. / on a busy Saturday night. / "
                "compared with the one across the street."
            ),
        ),
        Topic(
            "books and art",
            (
                "This novel is / The new album was / Her speech was / The concert in the park "
                "was / The lecture today was / His painting is"
            ),
            (
                "amazing / inspiring / marvellous / terrific / elegant / memorable / "
                "outstanding / magnificent / enjoyable / splendid"
            ),
            (
                "pathetic / annoying / miserable / painful / worthless / mediocre / depressing "
                "/ lousy / pointless / embarrassing"
            ),
            (
                "from start to finish. / in my opinion. / as my teacher said. / and people "
                "talked about it."
            ),
        ),
    ),
    "past tense": (
        Topic(
            "at home",
            "My mother / The neighbour / Our cook / Her uncle / The baker / His wife",
            (
                "cooked dinner / washed the dishes / opened the window / cleaned the kitchen / "
                "baked a cake / painted the door / watered the garden / folded the towels / "
                "locked the gate / repaired the lamp"
            ),
            (
                "cooks dinner / washes the dishes / opens the window / cleans the kitchen / "
                "bakes a cake / paints the door / waters the garden / folds the towels / locks "
                "the gate / repairs the lamp"
            ),
            ("for the whole family. / with great care. / in the old house. / without any help."),
        ),
        Topic(
            "contests",
            (
                "The president / A young striker / The army / Their captain / The senator / The "
                "champion"
            ),
            (
                "won the match / lost the vote / fought the enemy / spoke to reporters / led "
                "the team / threw the ball / held a meeting / broke the record / made a promise "
                "/ took the lead"
            ),
            (
                "wins the match / loses the vote / fights the enemy / speaks to reporters / "
                "leads the team / throws the ball / holds a meeting / breaks the record / makes "
                "a promise / takes the lead"
            ),
            (
                "in front of a large crowd. / against all expectations. / near the capital. / "
                "despite the rain."
            ),
        ),
        Topic(
            "school",
            (
                "The student / A famous chemist / Our teacher / The engineer / The librarian / "
                "Her classmate"
            ),
            (
                "wrote an essay / drew a diagram / found an error / taught a class / built a "
                "robot / tested the theory / measured the angle / solved the puzzle / asked a "
                "question / grew a crystal"
            ),
            (
                "writes an essay / draws a diagram / finds an error / teaches a class / builds "
                "a robot / tests the theory / measures the angle / solves the puzzle / asks a "
                "question / grows a crystal"
            ),
            (
                "during the morning. / at the university. / for the exhibition. / with a cheap "
                "computer."
            ),
        ),
    ),
    "plural": (
        Topic(
            "animals",
            (
                "I saw the / She painted the / We followed the / They photographed the / He "
                "described the / Nobody noticed the"
            ),
            ("dogs / cats / horses / birds / rabbits / tigers / ducks / monkeys / snakes / goats"),
            "dog / cat / horse / bird / rabbit / tiger / duck / monkey / snake / goat",
            ("near the river. / behind the barn. / early in the morning. / under the tree."),
        ),
        Topic(
            "people",
            (
                "The report mentions the / Police questioned the / The museum honoured the / A "
                "lawyer defended the / The mayor thanked the / The letter was for the"
            ),
            (
                "men / women / children / people / policemen / firemen / businessmen / wives / "
                "thieves / heroes"
            ),
            (
                "man / woman / child / person / policeman / fireman / businessman / wife / "
                "thief / hero"
            ),
            "from the village. / after the trial. / in the photograph. / at the station.",
        ),
        Topic(
            "objects",
            (
                "Please bring the / The shop sells the / Someone stole the / She cleaned the / "
                "We repaired the / It is time to sell the"
            ),
            (
                "cars / books / chairs / phones / bottles / boxes / knives / shoes / clocks / "
                "shelves"
            ),
            "car / book / chair / phone / bottle / box / knife / shoe / clock / shelf",
            ("before the weekend. / from the shop. / with a soft cloth. / next to the window."),
        ),
    ),
    "French": (
        Topic(
            "food",
            (
                "Le chef prépare / Ma mère achète / Nous mangeons / Le garçon veut / Elle "
                "préfère / Ils vendent"
            ),
            (
                "du pain / une soupe chaude / des pommes / le fromage / un gâteau / du poisson "
                "/ les légumes / la viande / une salade / du beurre"
            ),
            (
                "some bread / a hot soup / some apples / the cheese / a cake / some fish / the "
                "vegetables / the meat / a salad / some butter"
            ),
            "avec du sel. / dans la cuisine. / ce soir. / pour le dîner.",
            other_starts=(
                "The chef prepares / My mother buys / We are eating / The boy wants / She "
                "prefers / They sell"
            ),
            other_ends="with some salt. / in the kitchen. / this evening. / for dinner.",
        ),
        Topic(
            "politics",
            (
                "Le ministre annonce / Le gouvernement refuse / Les députés discutent / La "
                "presse critique / Le président signe / Les électeurs demandent"
            ),
            (
                "la nouvelle loi / une réforme / le budget / un accord / les impôts / la grève "
                "/ une enquête / le traité / des élections / la guerre"
            ),
            (
                "the new law / a reform / the budget / an agreement / the taxes / the strike / "
                "an inquiry / the treaty / elections / the war"
            ),
            ("devant le parlement. / depuis lundi. / malgré la crise. / selon les journaux."),
            other_starts=(
                "The minister announces / The government refuses / The deputies discuss / The "
                "press criticises / The president signs / The voters demand"
            ),
            other_ends=(
                "before parliament. / since Monday. / despite the crisis. / according to the "
                "papers."
            ),
        ),
        Topic(
            "outdoors",
            (
                "Le joueur regarde / Mon frère cherche / Les enfants aiment / La fille dessine "
                "/ Vous trouvez / Le vieil homme suit"
            ),
            (
                "le ballon / un oiseau / la rivière / les étoiles / la montagne / un cheval / "
                "des fleurs / le chemin / la neige / une forêt"
            ),
            (
                "the ball / a bird / the river / the stars / the mountain / a horse / some "
                "flowers / the path / the snow / a forest"
            ),
            "sous la pluie. / près de la plage. / chaque matin. / pendant les vacances.",
            other_starts=(
                "The player watches / My brother looks for / The children love / The girl draws "
                "/ You find / The old man follows"
            ),
            other_ends="in the rain. / near the beach. / every morning. / during the holidays.",
        ),
    ),
    "first person": (
        Topic(
            "travel: I or she",
            ("On Monday / Last summer / At the airport / In Rome / Before noon / After the storm"),
            (
                "I packed my bag / I lost my ticket / I called my driver / I missed my train / "
                "I booked my room / I forgot my passport / I showed my map / I changed my plan "
                "/ I carried my suitcase / I met my guide"
            ),
            (
                "she packed her bag / she lost her ticket / she called her driver / she missed "
                "her train / she booked her room / she forgot her passport / she showed her map "
                "/ she changed her plan / she carried her suitcase / she met her guide"
            ),
            "and waited outside. / without a word. / near the harbour. / in the crowd.",
        ),
        Topic(
            "work: we or they",
            (
                "This quarter / During the audit / At the office / For the new client / Despite "
                "the deadline / In the budget meeting"
            ),
            (
                "we finished our report / we raised our prices / we closed our accounts / we "
                "hired our lawyers / we defended our decision / we presented our results / we "
                "signed our contract / we moved our servers / we trained our staff / we "
                "launched our product"
            ),
            (
                "they finished their report / they raised their prices / they closed their "
                "accounts / they hired their lawyers / they defended their decision / they "
                "presented their results / they signed their contract / they moved their "
                "servers / they trained their staff / they launched their product"
            ),
            ("ahead of schedule. / with the board watching. / under pressure. / as planned."),
        ),
        Topic(
            "strangers: me or him",
            "The doctor / The dentist / A stranger / The coach / The nurse / A policeman",
            (
                "helped me / called me / thanked me / followed me / warned me / recognised me / "
                "laughed at me / waited for me"
            ),
            (
                "helped him / called him / thanked him / followed him / warned him / recognised "
                "him / laughed at him / waited for him"
            ),
            "after the accident. / on the phone. / in the hospital. / two days ago.",
        ),
    ),
    "negation": (
        Topic(
            "household",
            (
                "The door / My phone / The garden gate / The old radio / Her umbrella / The "
                "kitchen light"
            ),
            "is not / was not / isn't / wasn't / is still not / was simply not",
            "is now / was now / is really / was really / is still very much / was simply",
            (
                "broken after the storm. / ready for tomorrow. / where I left it. / useful in "
                "winter. / visible from the street."
            ),
        ),
        Topic(
            "offices",
            (
                "The committee / The company / Their lawyer / The bank / The ministry / The "
                "newspaper"
            ),
            (
                "never answered / no longer answered / did nothing about / refused to answer / "
                "failed to answer / couldn't answer"
            ),
            (
                "always answered / quickly answered / did everything about / agreed to answer / "
                "managed to answer / could answer"
            ),
            (
                "the complaints of the workers. / the letters from customers. / the question of "
                "money. / the demands of the union. / the request for documents."
            ),
        ),
        Topic(
            "a town",
            (
                "In this town / On the island / At the school / In the valley / Around here / "
                "In that building"
            ),
            (
                "there is no / there was no / you won't find a / nobody has a / there isn't a / "
                "people don't want a"
            ),
            (
                "there is a / there was a / you will find a / everybody has a / there is always "
                "a / people want a"
            ),
            "library. / swimming pool. / good doctor. / place to sit. / bridge.",
        ),
    ),
    "question": (
        Topic(
            "directions",
            (
                "Do you know / Can you tell me / Did you ask / Could you explain / Would you "
                "show me / Will you remember"
            ),
            (
                "where the station is / when the museum opens / how the machine works / which "
                "bus goes home / who lives upstairs / what the sign means"
            ),
            (
                "where the station is / when the museum opens / how the machine works / which "
                "bus goes home / who lives upstairs / what the sign means"
            ),
            "before we leave / at this hour / on Sundays / without a map",
            other_starts=(
                "You do know / You can tell me / You did ask / You could explain / You would "
                "show me / You will remember"
            ),
        ),
        Topic(
            "nature",
            "Why is / Since when is / How often is / Is / For whom is / In what way is",
            (
                "the sea salty / the moon bright / the desert cold / gold expensive / the "
                "planet warm / iron magnetic / the river frozen / the volcano active"
            ),
            (
                "the sea is salty / the moon is bright / the desert is cold / gold is expensive "
                "/ the planet is warm / iron is magnetic / the river is frozen / the volcano is "
                "active"
            ),
            ("in this region / for scientists / according to the textbook / during the night"),
            other_starts="Clearly / Since then / Very often / Indeed / For them / In a way",
        ),
        Topic(
            "rumours",
            (
                "Who said that / What makes you think / Where did you hear that / How do they "
                "know that / Did anyone say that / Are you sure that"
            ),
            (
                "the shop is closed / the boss has left / the test was easy / the road is safe "
                "/ the price will fall / the train is late"
            ),
            (
                "the shop is closed / the boss has left / the test was easy / the road is safe "
                "/ the price will fall / the train is late"
            ),
            "today / again / for good / after all",
            other_starts=(
                "He said that / This makes me think / I did hear that / They know that / "
                "Someone did say that / I am sure that"
            ),
        ),
    ),
    "living": (
        Topic(
            "animals or tools",
            (
                "She drew the / He dreamed about the / They told a story about the / The child "
                "pointed at the / I took a picture of the / The poem describes the"
            ),
            "wolf / sheep / eagle / frog / bear / mouse / whale / spider / pig / deer",
            ("hammer / knife / ladder / drill / shovel / needle / wrench / bucket / rope / axe"),
            "again. / on the first page. / in the corner. / that we saw yesterday.",
        ),
        Topic(
            "plants or furniture",
            (
                "We walked past the / Someone moved the / The article mentions the / There was "
                "a sale on the / My aunt photographed the / A label hangs on the"
            ),
            "tree / rose / tulip / oak / fern / cactus / grass / daisy / ivy / bamboo",
            ("chair / table / truck / sofa / bicycle / desk / lamp / airplane / mirror / bus"),
            ("this afternoon. / beside the entrance. / with the red ribbon. / before lunch."),
        ),
        Topic(
            "wildlife or kitchen",
            (
                "Nobody had seen the / The video shows the / My son is afraid of the / This "
                "card has the / The sign warns about the / Tell me more about the"
            ),
            ("salmon / butterfly / owl / shark / parrot / ant / lizard / turtle / camel / bee"),
            (
                "spoon / teapot / oven / plate / kettle / fridge / toaster / candle / pillow / "
                "blanket"
            ),
            ("in our kitchen. / from last year. / with the strange shape. / on the second floor."),
        ),
    ),
    "place name": (
        Topic(
            "US cities or first names",
            (
                "She kept thinking about / The song is about / He never forgot / They talked "
                "about / We all love / The article was about"
            ),
            (
                "Chicago / Boston / Denver / Seattle / Houston / Dallas / Atlanta / Detroit / "
                "Phoenix / Miami"
            ),
            ("Michael / Jennifer / Robert / Susan / David / Karen / Kevin / Linda / Brian / Nancy"),
            "for many years. / after the war. / more than ever. / in the end.",
        ),
        Topic(
            "world cities or first names",
            (
                "The painter admired / Everyone remembers / The novel begins with / A letter "
                "arrived from / The documentary shows / My cousin misses"
            ),
            ("Paris / Berlin / Tokyo / Madrid / Moscow / Cairo / Vienna / Delhi / Oslo / Lisbon"),
            ("Pierre / Hans / Yuki / Carlos / Boris / Ahmed / Wolfgang / Priya / Sven / Maria"),
            (
                "at the start of spring. / with a little sadness. / once again. / in black and "
                "white."
            ),
        ),
        Topic(
            "countries or famous people",
            (
                "The exam had a question on / This stamp honours / The lecture was on / The "
                "joke was about / Few people understood / The poster shows"
            ),
            ("Brazil / Canada / Sweden / Kenya / Texas / Ohio / Poland / Egypt / Chile / Norway"),
            (
                "Johnson / Einstein / Shakespeare / Obama / Newton / Mozart / Lincoln / Darwin "
                "/ Beethoven / Picasso"
            ),
            "in the first part. / without any details. / this week. / for some reason.",
        ),
    ),
    "code": (
        Topic(
            "Python",
            (
                "def total(items): / for item in items: / if len(items) > 0: / while count < "
                "10: / with open(path) as file: / try:"
            ),
            (
                "return sum(items) / print(item) / count += 1 / items.append(count) / data = "
                "file.read() / result = [] / x = max(items) / import math"
            ),
            (
                "the sum was correct / he printed the page / the number grew by one / she added "
                "another name / the file was read twice / the result was empty / the largest "
                "one won / mathematics is useful"
            ),
            "# done / # check this / # fix later / # see above",
            other_starts=(
                "To get the total, / For every item, / If there is a list, / While they "
                "counted, / With the folder open, / After some trying,"
            ),
            other_ends="and that was all. / as we checked. / to be repaired later. / as shown above.",
        ),
        Topic(
            "web pages",
            (
                '<div class="menu"> / function show() { / const page = 3; / <ul id="list"> / '
                'document.title = name; / let user = null;'
            ),
            (
                '<a href="/home">Home</a> / alert("hello"); / return page; / <li>First</li> / '
                'window.close(); / <img src="logo.png"> / user.name = "Ann"; / <p>Welcome</p>'
            ),
            (
                "the menu lists every dish / she said hello to us / we turned the page / the "
                "first runner fell / he closed the window / the logo looks old / the visitor is "
                "called Ann / you are welcome here"
            ),
            "</div> / } / </ul> / // end",
            other_starts=(
                "At the restaurant, / During the show, / On page three, / From the list, / With "
                "a new title, / For every visitor,"
            ),
            other_ends="this evening. / at the end. / without delay. / after the break.",
        ),
        Topic(
            "the shell",
            (
                'SELECT name FROM users / git commit -m "update" / sudo apt install python / '
                'int x = 5; / cd /home/user / printf("%d", x);'
            ),
            (
                "WHERE id = 7; / && ls -l / | grep error / return 0; / ORDER BY date; / echo "
                "$PATH / x += y; / rm temp.txt"
            ),
            (
                "where the old man lives / and look at the list / and search for errors / then "
                "return the key / and order by phone / listen to the echo / add the two numbers "
                "/ remove the old paper"
            ),
            "-- test / && exit / ; done / // ok",
            other_starts=(
                "Select a name from the list, / Commit to a plan, / Install the new shelf, / "
                "Take the number five, / Go back home, / Print the photo,"
            ),
            other_ends="if you can. / and then leave. / when it is done. / and all is well.",
        ),
    ),
}


# Words that tell the label in two topics of one property. The other six properties have none.
SHARED = {
    "French": "a des for in la le les my some the un une",
    "negation": "always isn no t",
    "question": "how what",
    "code": "a after all and at every for he id is list new number old path return she the to user we x you",
}


def sentences() -> list[Sentence]:
    """All 3,600 sentences: by property, then by topic, and those with the property first."""
    rows = []
    for name, topics in PROPERTIES.items():
        for index, topic in enumerate(topics):
            for label in (True, False):
                every = [" ".join(parts) for parts in itertools.product(*topic.parts(label))]
                picks = random.Random(f"{name} {index} {label}").sample(every, COUNT)
                rows += [Sentence(name, index, label, text) for text in picks]
    return rows


def telltale(topic: Topic, label: bool) -> set[str]:
    """The words that only occur in a topic's sentences with this label."""

    def words(which: bool) -> set[str]:
        text = " ".join(part for parts in topic.parts(which) for part in parts)
        return set(re.findall(r"[^\W\d_]+", text.lower()))

    return words(label) - words(not label)
