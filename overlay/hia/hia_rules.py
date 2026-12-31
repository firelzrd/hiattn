# What may take a place in RAM, without blocks, queues or vLLM (docs/HIA.md, "Going back in a conversation"). Every way in asks enter() (hia_ram.py: move, away);
# tests/test_rules_cpu.py goes through every state. Value is the chance of being read again: a place to go back to never costs a conversation.
from typing import NamedTuple
EARLY, AHEAD, NOW = range(3)                              # a place to go back to, as soon as a reply is done; what was left longest ago, before VRAM is used up; what is overwritten in VRAM in this very step
class Door(NamedTuple):
    empty: bool                                           # the next place in RAM holds nothing
    margin: bool                                          # VRAM keeps what the next prompt step takes, though what moves cannot be had until its copy is done
    asked: bool                                           # room was asked for already, or cannot be, in the middle of a step
    holds: str                                            # what is in that place: "talk", a conversation, "place", one to go back to, "other", or "": there is none to be had
    older: bool                                           # and it was left before what comes
def enter(how, what, d):
    """what: "talk" or "place". Answer: "use" the empty place, "ask" for room first, by giving up places to go back to, "replace" what is there, or "stay" in VRAM."""
    if d.empty: return "use" if how != EARLY or d.margin else "stay"
    if how == EARLY: return "stay"
    if how == AHEAD and not d.asked: return "ask"
    if not d.holds or not d.older or what == "place" and d.holds == "talk": return "stay"      # a place never costs a conversation
    return "replace"
