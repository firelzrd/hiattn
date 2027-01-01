# What gives way when memory is short: the order alone, without blocks, queues or vLLM (docs/HIA.md, "When memory is short"). hia_ladder.py asks next_step() and carries out
# the answer; tests/test_rules_cpu.py goes through every state. Change the order here and nowhere else.
# Value is the chance of being read again. What is worth little never holds back what is worth more: when RAM is short, text in VRAM, which generation opens most, keeps its precision.
from typing import NamedTuple
VRAM, RAM = 0, 1
class State(NamedTuple):
    """What there is to give. Windows of running requests and beginnings that several conversations share never appear here."""
    short: int                                            # the memory that is short: VRAM or RAM
    room: bool                                            # RAM has places that hold nothing
    whole: tuple                                          # (VRAM, RAM): whole blocks of long conversations that can be split
    low: tuple                                            # lower halves; in RAM only those whose upper half is there too
    high: bool                                            # upper halves in VRAM
    pair: bool                                            # of these, some whose lower half is in RAM
    old: tuple                                            # text that may be pruned to its summaries
    near: tuple                                           # places to go back to that lie close to others
    far: tuple                                            # the other places
    talks: tuple                                          # conversations
# step: (moves something to RAM and needs room there, something is lost for good, what it takes)
STEPS = dict(low_to_ram=(True, False, "low"), split=(False, False, "whole"), high_to_ram=(True, False, "high"), high_for_low=(False, True, "pair"), drop_low=(False, True, "low"),
    drop_near=(False, True, "near"), prune=(False, True, "old"), drop_far=(False, True, "far"), drop_talk=(False, True, "talks"))
FIRST = {VRAM: dict(quality=("low_to_ram", "split", "high_to_ram"), balanced=("low_to_ram", "split", "high_for_low", "high_to_ram"), speed=("drop_low", "split", "high_to_ram"), uma=("drop_low", "split")),
    RAM: dict.fromkeys(("quality", "balanced", "speed", "uma"), ("drop_low", "split"))}
LAST = "drop_near", "prune", "drop_far", "drop_talk"        # then, in every mode: cheap places to go back to, old text, the other places, a conversation as a whole
def can(step, s):
    moves, _, what = STEPS[step]; have = getattr(s, what)
    return (not moves or s.short == VRAM and s.room) and bool(have if isinstance(have, bool) else have[s.short])
def next_step(mode, s):
    """The one thing to do next, or None. ("ram", step): VRAM is short, but what could move finds no room, so that comes first, in RAM."""
    ram = s._replace(short=RAM)
    def stuck(step): return s.short == VRAM and not s.room and STEPS[step][0] and can(step, s._replace(room=True))
    for step in FIRST[s.short][mode]:
        if can(step, s): return step
        for t in FIRST[RAM][mode] if stuck(step) else ():
            if can(t, ram): return "ram", t
    for step in LAST:
        if can(step, s): return step
        if any(stuck(x) for x in FIRST[s.short][mode]) and can(step, ram): return "ram", step
    return None

# The other side: what may take a place in RAM. Every way in asks enter() (hia_ram.py: move, away).
EARLY, AHEAD, NOW = range(3)                              # a place to go back to, as soon as a reply is done; what was left longest ago, before VRAM is used up; what is overwritten in VRAM in this very step
class Door(NamedTuple):
    empty: bool                                           # the next place in RAM holds nothing
    margin: bool                                          # VRAM keeps what the next prompt step takes, though what moves cannot be had until its copy is done
    asked: bool                                           # next_step() was asked for room already, or cannot be, in the middle of a step
    holds: str                                            # what is in that place: "talk", a conversation, "place", one to go back to, "other", or "": there is none to be had
    older: bool                                           # and it was left before what comes
def enter(how, what, d):
    """what: "talk" or "place". Answer: "use" the empty place, "ask" next_step() for room first, "replace" what is there, or "stay" in VRAM."""
    if d.empty: return "use" if how != EARLY or d.margin else "stay"
    if how == EARLY: return "stay"
    if how == AHEAD and not d.asked: return "ask"
    if not d.holds or not d.older or what == "place" and d.holds == "talk": return "stay"      # a place never costs a conversation
    return "replace"
