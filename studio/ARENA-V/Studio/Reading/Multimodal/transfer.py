"""Enumerate a toy movement task exactly. No models, files or network required.

Public inputs are three rows of binary pixels. The scoring harness alone sees
the simulator's camera and control conventions. Ten equally weighted outcomes
per command implement a 10% slip rate without Monte Carlo noise.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from math import comb
from statistics import mean

SIGNS = (-1, 1)
NOISE = (-1,) + (1,) * 9


@dataclass(frozen=True)
class Room:
    number: int
    camera: int
    control: int


def rooms(first, control):
    return [Room(first+i, (-1)**i, control) for i in range(8)]


def frame(room, physical_position):
    # A five-pixel binary room identifier, a compass mark and a cart.
    # Pixel column two is the starting position.
    def mark(column):
        return tuple(int(k==column) for k in range(5))
    return (tuple(map(int, f"{room.number:05b}")),
            mark(2+room.camera), mark(2+room.camera*physical_position))


def observe(room, command, noise):
    step = room.control*command*noise
    return frame(room, 0), frame(room, step)


def features(pair):
    x, y = pair
    z = y[2].index(1) - x[2].index(1)
    g = x[1].index(1)-2
    return {"motion": (z,), "room + motion": (x[0],z), "compass + motion": (g,z)}


def fit(training):
    # Frequency classifier on a discrete representation. Ties and unseen keys
    # are resolved by an independent fair guess in expectation.
    table = defaultdict(Counter)
    for room, command, noise in product(training,SIGNS,NOISE):
        for kind,key in features(observe(room,command,noise)).items():
            table[kind,key][command] += 1
    return table


def predict(table, kind, pair):
    counts = table.get((kind,features(pair)[kind]),Counter())
    return (counts[1]>counts[-1]) - (counts[1]<counts[-1])


def accuracy(table, kind, test):
    scores = []
    for room,command,noise in product(test,SIGNS,NOISE):
        guess = predict(table,kind,observe(room,command,noise))
        scores.append(.5 if not guess else float(guess==command))
    return mean(scores)


def intervene(table, kind, test, physical=False, convert=True):
    # Supply a *desired* transition to an inverse predictor, execute its chosen
    # command in the room and check the resulting screen or physical displacement.
    rates = []
    for room,goal in product(test,SIGNS):
        start = frame(room,0)
        # For a physical goal use the target-side coordinate conversion.
        # The conversion can be computed from the visible compass mark alone.
        camera = start[1].index(1)-2
        desired_screen = goal*camera if physical and convert else goal
        target = (start[0],start[1],tuple(int(i==2+desired_screen) for i in range(5)))
        action = predict(table,kind,(start,target))
        commands = SIGNS if action==0 else (action,)
        rates.append(mean([
            room.control*u*e*(1 if physical else room.camera)==goal
            for u,e in product(commands,NOISE)
        ]))
    return mean(rates)


def adapted(k, slip=.1):
    """Accuracy after k odd, independent calibration transitions per room."""
    if k==0:
        return .5
    if k<0 or k%2==0:
        raise ValueError("Use odd positive k, or zero for no calibration")
    # Majority of observed command times screen sign estimates camera*control.
    wrong = sum(comb(k,j)*slip**j*(1-slip)**(k-j) for j in range(k//2+1,k+1))
    return (1-wrong)*(1-slip)+wrong*slip


def main():
    seen, new, reversed_controls = rooms(0,1), rooms(8,1), rooms(16,-1)
    table = fit(seen)
    groups = (seen,new,reversed_controls)
    print("Inverse classification and screen-target intervention")
    print("Features              Seen     New    Reversed")
    expected = {"motion": (.5,.5,.5), "room + motion": (.9,.5,.5),
                "compass + motion": (.9,.9,.1)}
    for kind, wanted in expected.items():
        scores = tuple(accuracy(table,kind,g) for g in groups)
        control = tuple(intervene(table,kind,g) for g in groups)
        if scores!=wanted or control!=scores:
            raise AssertionError((kind,scores,control))
        print(f"{kind:20}", " ".join(f"{p:7.1%}" for p in scores))
    print("Physical-target success when using physical goals directly as screen goals")
    for kind in expected:
        raw = tuple(intervene(table,kind,g,True,False) for g in groups)
        if raw!=(.5,.5,.5):
            raise AssertionError(raw)
        print(f"{kind:20}", " ".join(f"{p:7.1%}" for p in raw))
    print("Physical-target success with a compass-aware external goal conversion")
    for kind in expected:
        print(f"{kind:20}", " ".join(f"{intervene(table,kind,g,True):7.1%}" for g in groups))
    print("Calibration transitions in one room, fresh screen-target success")
    for k in [0,1,3,5,21]:
        print(f"{k:2}  {adapted(k):.4%}")
    # Exhaust all equally likely slip patterns to cross-check the binomial
    # formula for three calibration transitions and one evaluation transition.
    p = mean([sum(e[:3])*e[-1]>0 for e in product(NOISE,repeat=4)])
    if abs(p-adapted(3))>1e-10:
        raise AssertionError(p)

if __name__=="__main__":
    main()
