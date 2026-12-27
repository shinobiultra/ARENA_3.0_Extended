"""Words for W13 and W14. GPT-2 stores every form as one token, once you add the leading space.

Write `dog` for dog and dogs, and `wolf:wolves` when the plural isn't the noun plus an s.
"""


def pairs(text: str) -> list[tuple[str, str]]:
    split = (word.partition(":") for word in text.split())
    return [(one, other or f"{one}s") for one, _, other in split]


ANIMALS = pairs("""
    dog cat horse bird cow pig wolf:wolves bear lion tiger monkey rat mouse:mice rabbit snake frog
    spider ant bee chicken duck whale shark elephant goat insect worm turtle dolphin crab
    butterfly:butterflies""")
PEOPLE = pairs("""
    doctor teacher student soldier farmer lawyer nurse king queen prince
    child:children girl boy woman:women man:men baby:babies father mother brother sister cousin
    friend neighbor worker artist writer singer actor dancer driver pilot sailor hunter
    thief:thieves priest monk bishop knight wizard witch:witches giant player coach:coaches guest
    tourist guard prisoner judge officer scientist engineer poet chef clerk customer voter citizen
    refugee immigrant warrior hero:heroes villain twin toddler teenager parent patient surgeon""")
LIVING = ANIMALS + PEOPLE
THINGS = pairs("""
    table chair door window wall roof floor kitchen bed lamp book letter newspaper magazine
    box:boxes bag bottle cup glass:glasses plate knife:knives fork bowl pan car truck bus:buses
    train boat ship plane bicycle bike wheel engine road bridge tower building house castle
    church:churches hotel hospital school factory:factories shop store garden fence gate key lock
    clock watch:watches coin wallet phone computer keyboard screen camera radio guitar drum ball
    glove hat shirt shoe boot coat jacket dress:dresses skirt needle rope chain bucket brush:brushes
    candle match:matches torch:torches sword shield arrow bow gun rifle bullet bomb tank rocket
    satellite map flag poster ticket stamp""")
# Two words for nearly the same thing. Add your own.
SYNONYMS = pairs("""
    car:automobile doctor:physician lawyer:attorney child:kid movie:film shop:store street:road
    boat:ship gun:firearm house:home teacher:instructor father:dad mother:mom picture:photo
    gift:present jail:prison sofa:couch illness:disease rock:stone error:mistake student:pupil
    woman:lady man:guy job:occupation money:cash city:town forest:woods trash:garbage
    goal:objective answer:reply speech:lecture author:writer ocean:sea king:monarch soldier:troop
    bag:sack coat:jacket rabbit:bunny cop:policeman bike:bicycle phone:telephone plane:aircraft
    exam:test crime:offense war:conflict""")
