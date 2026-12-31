"""Which path did your swap take? A standard-library investigation.

    python paths.py
    python paths.py --interaction -2 --response 0.75
    python paths.py --case 1
    python paths.py --check

Toy interventions keep the background at t=0. The donor has t=a=b=1.
Use --case only after making the W52 prediction in the companion page.
"""

import argparse
import statistics
from fractions import Fraction


def margin(a, b, interaction):
    """Illustrative score, in toy units. Larger scores favour the original answer."""
    return 4 - a - 4 * b - interaction * a * b


def experiment(interaction=2, response=Fraction(1, 2)):
    """Independently evaluate all four held corners and the free intervention."""

    def drop(a, b):
        return margin(0, 0, interaction) - margin(a, b, interaction)

    def downstream(a, background):
        return response * a + (1 - response) * background

    a_only = drop(1, 0)
    b_only = drop(0, 1)
    both = drop(1, downstream(1, 1))
    free = drop(1, downstream(1, 0))
    return {
        "A with B held": a_only,
        "A with B free": free,
        "B with A held": b_only,
        "Both": both,
        "Interaction": both - a_only - b_only,
        "A then B": (a_only, both - a_only),
        "B then A": (b_only, both - b_only),
    }


def measured(row):
    """Turn measured margins into drops, always relative to the same clean margin."""
    sentence, twin, clean, all_cells, a_free, b_free, a_held, b_held = row
    a, b, both = clean - a_held, clean - b_held, clean - all_cells
    return {
        "Sentence": sentence,
        "Twin": twin,
        "A with B held": a,
        "A with B free": clean - a_free,
        "B with A held": b,
        "B with A free": clean - b_free,
        "Both": both,
        "Interaction": both - a - b,
        "A then B": (a, both - a),
        "B then A": (b, both - b),
    }


def check():
    count = 0
    for k in range(-4, 5):
        for r in range(5):
            response = Fraction(r, 4)
            run = experiment(k, response)
            if not (
                run["Interaction"] == k
                and run["A with B free"] - run["A with B held"] == response * (4 + k)
                and sum(run["A then B"]) == sum(run["B then A"]) == run["Both"]
                and run["B then A"][1] - run["A then B"][0] == k
            ):
                raise ValueError((k, response, run))
            count += 1
    data = [measured(row) for row in REPLAY]
    gaps = [item["Interaction"] for item in data]
    if not (
        len(data) == 64
        and sum(g > 0 for g in gaps) == 37
        and sum(g < 0 for g in gaps) == 27
        and round(statistics.mean(gaps), 6) == 0.023189
        and round(statistics.mean(map(abs, gaps)), 6) == 0.346488
        and all(sum(d["A then B"]) == sum(d["B then A"]) == d["Both"] for d in data)
    ):
        raise ValueError("Check replay margins")
    print(f"Checked {count} toy settings and {len(data)} measured pairs.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--interaction", type=int, default=2, choices=range(-4, 5))
    parser.add_argument(
        "--response",
        type=Fraction,
        default=Fraction(1, 2),
        choices=[Fraction(i, 4) for i in range(5)],
    )
    parser.add_argument(
        "--case",
        type=int,
        metavar="1..64",
        choices=range(1, 65),
        help="Inspect a W52 pair instead of the toy.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify controls, identities and recorded summaries.",
    )
    args = parser.parse_args()
    if args.check:
        check()
        return
    if args.case is not None:
        print("GPT-2 Small, W52 measured drops in logits. A = other 715, B = five.")
        run = measured(REPLAY[args.case - 1])
    else:
        print(f"Toy units, interaction {args.interaction}, response {args.response}.")
        run = experiment(args.interaction, args.response)
    for name, value in run.items():
        if isinstance(value, tuple):
            value = " then ".join(str(part) for part in value)
        print(f"{name:>20}  {value}")


# W52 fixed ranking, GPT-2 Small 607a30d783dfa663caf39e06633721c8d4cfcd7e.
# Original, twin, then margins for clean, all, A free, B free, A held, B held.
# In "A held", A is swapped and B is held at its original value.
REPLAY = [
    (
        "The key to the cabinet",
        "The keys to the cabinet",
        4.1459197998046875,
        -2.4707412719726562,
        0.31510162353515625,
        -0.7048263549804688,
        2.7674179077148438,
        -0.6682205200195312,
    ),
    (
        "The key near the cabinets",
        "The keys near the cabinets",
        1.4221649169921875,
        -4.178520202636719,
        -1.7686614990234375,
        -3.5792617797851562,
        1.4498138427734375,
        -3.546295166015625,
    ),
    (
        "The keys behind the garden",
        "The key behind the garden",
        2.2972335815429688,
        -3.5519790649414062,
        -2.0253829956054688,
        -2.692291259765625,
        1.380035400390625,
        -2.6933441162109375,
    ),
    (
        "The keys from the gardens",
        "The key from the gardens",
        3.578704833984375,
        -1.8505859375,
        -0.1291351318359375,
        -1.5071563720703125,
        2.80511474609375,
        -1.4930419921875,
    ),
    (
        "The picture near the house",
        "The pictures near the house",
        4.910850524902344,
        -4.308845520019531,
        -1.4301376342773438,
        -3.8459625244140625,
        4.0527191162109375,
        -3.8452835083007812,
    ),
    (
        "The picture behind the houses",
        "The pictures behind the houses",
        2.0248336791992188,
        -2.4552536010742188,
        0.12148284912109375,
        -2.0826263427734375,
        2.0114212036132812,
        -2.0846405029296875,
    ),
    (
        "The pictures from the office",
        "The picture from the office",
        3.30572509765625,
        -4.140480041503906,
        -1.42535400390625,
        -3.3520431518554688,
        2.615478515625,
        -3.3017425537109375,
    ),
    (
        "The pictures to the offices",
        "The picture to the offices",
        3.9856491088867188,
        -3.2356948852539062,
        -0.7602691650390625,
        -2.5136489868164062,
        3.44097900390625,
        -2.4931640625,
    ),
    (
        "The letter behind the station",
        "The letters behind the station",
        4.3166656494140625,
        -3.1451187133789062,
        -0.713531494140625,
        -2.5525741577148438,
        3.077545166015625,
        -2.5400924682617188,
    ),
    (
        "The letter from the stations",
        "The letters from the stations",
        2.901275634765625,
        -3.8608551025390625,
        0.6640243530273438,
        -3.3828659057617188,
        2.8228378295898438,
        -3.3814697265625,
    ),
    (
        "The letters to the school",
        "The letter to the school",
        3.63726806640625,
        -4.83447265625,
        1.761322021484375,
        -3.8500595092773438,
        3.3625335693359375,
        -3.8363571166992188,
    ),
    (
        "The letters near the schools",
        "The letter near the schools",
        3.7487411499023438,
        -2.825042724609375,
        0.9459915161132812,
        -2.49188232421875,
        3.3604736328125,
        -2.4882354736328125,
    ),
    (
        "The road from the garden",
        "The roads from the garden",
        3.379058837890625,
        -3.4252853393554688,
        -1.2555465698242188,
        -2.461151123046875,
        2.7038650512695312,
        -2.5035781860351562,
    ),
    (
        "The road to the gardens",
        "The roads to the gardens",
        3.6728363037109375,
        -3.5328521728515625,
        0.399932861328125,
        -2.7097396850585938,
        3.3636627197265625,
        -2.717193603515625,
    ),
    (
        "The roads near the hotel",
        "The road near the hotel",
        3.8065567016601562,
        -5.778190612792969,
        1.3699188232421875,
        -5.496757507324219,
        3.4546356201171875,
        -5.468574523925781,
    ),
    (
        "The roads behind the hotels",
        "The road behind the hotels",
        3.2176589965820312,
        -3.1240997314453125,
        0.0163726806640625,
        -3.20166015625,
        2.7294921875,
        -3.1695938110351562,
    ),
    (
        "The door to the office",
        "The doors to the office",
        6.132957458496094,
        -3.114288330078125,
        1.0148544311523438,
        -1.947265625,
        5.370964050292969,
        -1.9646072387695312,
    ),
    (
        "The door near the offices",
        "The doors near the offices",
        4.743476867675781,
        -4.024162292480469,
        -0.2183837890625,
        -3.6652297973632812,
        4.3005523681640625,
        -3.6384201049804688,
    ),
    (
        "The doors behind the museum",
        "The door behind the museum",
        3.9108810424804688,
        -7.0298309326171875,
        -0.1904296875,
        -6.29327392578125,
        3.2749099731445312,
        -6.251853942871094,
    ),
    (
        "The doors from the museums",
        "The door from the museums",
        4.415367126464844,
        -3.500396728515625,
        1.0966720581054688,
        -2.851806640625,
        3.7802734375,
        -2.8495025634765625,
    ),
    (
        "The book near the school",
        "The books near the school",
        5.4183807373046875,
        -3.73773193359375,
        -1.1685638427734375,
        -3.101470947265625,
        4.094451904296875,
        -3.0750274658203125,
    ),
    (
        "The book behind the schools",
        "The books behind the schools",
        2.1724014282226562,
        -2.884552001953125,
        -0.6889877319335938,
        -2.1669387817382812,
        1.7382431030273438,
        -2.1482925415039062,
    ),
    (
        "The books from the cabinet",
        "The book from the cabinet",
        4.0344696044921875,
        -3.8035507202148438,
        -1.5065155029296875,
        -2.2760162353515625,
        2.8470230102539062,
        -2.2799758911132812,
    ),
    (
        "The books to the cabinets",
        "The book to the cabinets",
        3.6451568603515625,
        -2.7977752685546875,
        0.0147705078125,
        -2.2531814575195312,
        2.857208251953125,
        -2.2360610961914062,
    ),
    (
        "The song behind the hotel",
        "The songs behind the hotel",
        3.5165557861328125,
        -2.1751174926757812,
        -0.42667388916015625,
        -1.2837982177734375,
        2.5837478637695312,
        -1.3070220947265625,
    ),
    (
        "The song from the hotels",
        "The songs from the hotels",
        2.4401397705078125,
        -3.5969009399414062,
        -1.5507278442382812,
        -2.8968505859375,
        2.2664566040039062,
        -2.8976593017578125,
    ),
    (
        "The songs to the house",
        "The song to the house",
        3.4098968505859375,
        -4.7649993896484375,
        -0.7690887451171875,
        -3.614471435546875,
        2.65081787109375,
        -3.5904388427734375,
    ),
    (
        "The songs near the houses",
        "The song near the houses",
        3.8537826538085938,
        -2.1707611083984375,
        0.32816314697265625,
        -2.18182373046875,
        3.3885269165039062,
        -2.1565628051757812,
    ),
    (
        "The guard from the museum",
        "The guards from the museum",
        5.203544616699219,
        -4.240470886230469,
        -2.5868377685546875,
        -3.118499755859375,
        3.2640380859375,
        -3.1027297973632812,
    ),
    (
        "The guard to the museums",
        "The guards to the museums",
        2.2558975219726562,
        -3.43548583984375,
        -1.684967041015625,
        -2.5218048095703125,
        1.3367767333984375,
        -2.507598876953125,
    ),
    (
        "The guards near the station",
        "The guard near the station",
        3.3695907592773438,
        -4.6277313232421875,
        -0.6984710693359375,
        -3.4589080810546875,
        2.7757568359375,
        -3.4290771484375,
    ),
    (
        "The guards behind the stations",
        "The guard behind the stations",
        4.569305419921875,
        -2.8265151977539062,
        -0.8694839477539062,
        -1.7235260009765625,
        3.6090774536132812,
        -1.6825942993164062,
    ),
    (
        "The teacher to the house",
        "The teachers to the house",
        5.147056579589844,
        -2.9891281127929688,
        -0.5898666381835938,
        -2.4889984130859375,
        3.6086273193359375,
        -2.4752349853515625,
    ),
    (
        "The teacher near the houses",
        "The teachers near the houses",
        1.7883224487304688,
        -2.8231735229492188,
        -0.9354782104492188,
        -2.5177230834960938,
        1.64520263671875,
        -2.5299758911132812,
    ),
    (
        "The teachers behind the office",
        "The teacher behind the office",
        2.9069366455078125,
        -3.6800537109375,
        -2.5343780517578125,
        -1.6223526000976562,
        1.390869140625,
        -1.6043243408203125,
    ),
    (
        "The teachers from the offices",
        "The teacher from the offices",
        3.0691452026367188,
        -4.5306549072265625,
        -2.1932296752929688,
        -2.9030532836914062,
        1.4341506958007812,
        -2.8440093994140625,
    ),
    (
        "The window near the station",
        "The windows near the station",
        4.901618957519531,
        -3.5723342895507812,
        -1.403533935546875,
        -3.1258392333984375,
        4.24176025390625,
        -3.11669921875,
    ),
    (
        "The window behind the stations",
        "The windows behind the stations",
        3.0790863037109375,
        -3.5181427001953125,
        -0.8470840454101562,
        -2.9041366577148438,
        2.8216171264648438,
        -2.8926162719726562,
    ),
    (
        "The windows from the school",
        "The window from the school",
        3.1124191284179688,
        -4.4664459228515625,
        -0.9530487060546875,
        -2.99725341796875,
        2.0570220947265625,
        -2.9782943725585938,
    ),
    (
        "The windows to the schools",
        "The window to the schools",
        3.0943222045898438,
        -2.1408233642578125,
        0.3948516845703125,
        -1.8572463989257812,
        3.0440216064453125,
        -1.8355255126953125,
    ),
    (
        "The student behind the garden",
        "The students behind the garden",
        2.5187301635742188,
        -3.4675216674804688,
        -2.8809661865234375,
        -3.0380172729492188,
        0.9331741333007812,
        -3.0433197021484375,
    ),
    (
        "The student from the gardens",
        "The students from the gardens",
        3.4554367065429688,
        -4.236015319824219,
        -2.010528564453125,
        -2.8954315185546875,
        2.126220703125,
        -2.870635986328125,
    ),
    (
        "The students to the hotel",
        "The student to the hotel",
        3.5753631591796875,
        -4.177162170410156,
        1.121124267578125,
        -2.747894287109375,
        3.0245590209960938,
        -2.7507858276367188,
    ),
    (
        "The students near the hotels",
        "The student near the hotels",
        4.229774475097656,
        -2.9149398803710938,
        1.1492462158203125,
        -2.8131561279296875,
        3.93133544921875,
        -2.82330322265625,
    ),
    (
        "The engine from the office",
        "The engines from the office",
        3.74798583984375,
        -3.1408538818359375,
        -1.9191436767578125,
        -1.911102294921875,
        1.9603271484375,
        -1.9144668579101562,
    ),
    (
        "The engine to the offices",
        "The engines to the offices",
        3.1420440673828125,
        -3.3115997314453125,
        -1.1097183227539062,
        -2.6074981689453125,
        2.580902099609375,
        -2.5931167602539062,
    ),
    (
        "The engines near the museum",
        "The engine near the museum",
        3.6976089477539062,
        -5.7691497802734375,
        -1.8642044067382812,
        -4.527076721191406,
        2.868011474609375,
        -4.51910400390625,
    ),
    (
        "The engines behind the museums",
        "The engine behind the museums",
        2.9144744873046875,
        -1.761566162109375,
        -0.7603836059570312,
        -1.4338455200195312,
        2.3240127563476562,
        -1.4079666137695312,
    ),
    (
        "The ticket to the school",
        "The tickets to the school",
        4.023994445800781,
        -3.17578125,
        -1.4187698364257812,
        -2.5331573486328125,
        2.8531341552734375,
        -2.5429534912109375,
    ),
    (
        "The ticket near the schools",
        "The tickets near the schools",
        2.6268692016601562,
        -3.8843460083007812,
        -0.9048233032226562,
        -3.2374954223632812,
        2.428070068359375,
        -3.2178268432617188,
    ),
    (
        "The tickets behind the cabinet",
        "The ticket behind the cabinet",
        1.9643020629882812,
        -3.4132080078125,
        -2.2683792114257812,
        -1.9814987182617188,
        0.28823089599609375,
        -1.9739532470703125,
    ),
    (
        "The tickets from the cabinets",
        "The ticket from the cabinets",
        3.9870452880859375,
        -3.1511306762695312,
        0.49143218994140625,
        -2.8194122314453125,
        3.257843017578125,
        -2.8007965087890625,
    ),
    (
        "The lawyer near the hotel",
        "The lawyers near the hotel",
        5.1337890625,
        -3.6734161376953125,
        -0.297393798828125,
        -2.9477157592773438,
        4.550773620605469,
        -2.9528961181640625,
    ),
    (
        "The lawyer behind the hotels",
        "The lawyers behind the hotels",
        1.3558425903320312,
        -3.5349197387695312,
        -2.5860748291015625,
        -3.0132293701171875,
        0.9133529663085938,
        -3.0116729736328125,
    ),
    (
        "The lawyers from the house",
        "The lawyer from the house",
        3.697723388671875,
        -4.677947998046875,
        -2.2491836547851562,
        -2.7831802368164062,
        1.5682449340820312,
        -2.7542800903320312,
    ),
    (
        "The lawyers to the houses",
        "The lawyer to the houses",
        2.83636474609375,
        -1.3431854248046875,
        -0.17609405517578125,
        -0.8629074096679688,
        2.2519607543945312,
        -0.8565139770507812,
    ),
    (
        "The bridge behind the museum",
        "The bridges behind the museum",
        5.705314636230469,
        -3.651519775390625,
        -1.5248947143554688,
        -2.7222824096679688,
        4.391212463378906,
        -2.722015380859375,
    ),
    (
        "The bridge from the museums",
        "The bridges from the museums",
        2.7452926635742188,
        -3.4501724243164062,
        -1.630462646484375,
        -2.6012802124023438,
        2.1678848266601562,
        -2.602386474609375,
    ),
    (
        "The bridges to the station",
        "The bridge to the station",
        4.124237060546875,
        -5.542243957519531,
        -0.15418243408203125,
        -4.645301818847656,
        3.2258758544921875,
        -4.6058349609375,
    ),
    (
        "The bridges near the stations",
        "The bridge near the stations",
        3.7415390014648438,
        -3.405853271484375,
        0.287841796875,
        -3.5513839721679688,
        3.22216796875,
        -3.5230331420898438,
    ),
    (
        "The problem from the cabinet",
        "The problems from the cabinet",
        3.47930908203125,
        -2.60626220703125,
        0.3567657470703125,
        -1.8153152465820312,
        3.130462646484375,
        -1.798187255859375,
    ),
    (
        "The problem to the cabinets",
        "The problems to the cabinets",
        2.38604736328125,
        -3.790374755859375,
        -0.0019683837890625,
        -3.2374038696289062,
        2.057342529296875,
        -3.232208251953125,
    ),
    (
        "The problems near the garden",
        "The problem near the garden",
        3.6870269775390625,
        -3.8925552368164062,
        0.28878021240234375,
        -3.2061767578125,
        3.2780380249023438,
        -3.2305450439453125,
    ),
    (
        "The problems behind the gardens",
        "The problem behind the gardens",
        3.012237548828125,
        -2.601654052734375,
        -0.2975006103515625,
        -2.562408447265625,
        2.8779144287109375,
        -2.5465469360351562,
    ),
]

if __name__ == "__main__":
    main()
