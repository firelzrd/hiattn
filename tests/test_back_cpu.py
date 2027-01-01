# Someone goes back in a conversation: a reply is made anew, the last message is changed, the one before it, the end of the first, long one. Only a little may be read again,
# also when memory is short and the conversations are in planes (overlay/hia/hia_ram.py, places to go back to). Run in the vLLM image; argument: a number of CASES, or none.
import sys, os, random
CASES = {"0": (2, 61000, 600), "1": (12, 61000, 600), "2": (12, 61000, 3000), "3": (6, 130000, 1500), "4": (3, 250000, 1000), "5": (10, 61000, 600)}      # conversations, tokens of the first message, of a reply
CASE = sys.argv[1] if len(sys.argv) > 1 else "0"; HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv[1:] = ["-"]
exec(open(os.path.join(HERE, "test_short_cpu.py")).read().split('if "6" in PART')[0])
if hasattr(H, "thin"):                                      # the rule alone: as a conversation grows, whoever goes back reads little more than the base allows
    for step in ((1, 3), (5, 12), (11, 56)):
        random.seed(1); end = 4; ends = [4]; every = [4]
        while end < 2300:
            end += random.randint(*step); every.append(end); ends = sorted(H.thin([*ends, end], [], end, 1)); assert set(every[-H.HOLD:]) <= set(ends)
            for t in every: assert t - max((x for x in ends if x <= t), default=0) <= (H.ENDS - 1) * (end - t) + H.SLACK, "a gap"
        assert len(ends) < 40
chats, length, answer = CASES[CASE]; random.seed(5); s = Server(64 if CASE != "5" else 0); talk = [[T.text(length + 448 * i)] for i in range(chats)]; bad = {}
def ask(i, what, want):
    """The prompt is the text so far; the reply is written by the same request. want: tokens of the prompt that were read before."""
    p = sum(talk[i], []); r = None
    for r, hit in s.start(p): pass
    done = len(p) // B
    for k in range(answer // 4):
        r.append_output_token_ids([random.randrange(1000, 100000) for _ in range(4)]); assert s.m.allocate_slots(r, 4, num_lookahead_tokens=15) is not None; r.num_computed_tokens += 4
        if r.num_computed_tokens // B > done: s.step(); s.write(r, done * B, r.num_computed_tokens); done = r.num_computed_tokens // B
    out = list(r.all_token_ids)[len(p):]; s.leave(r); bad.setdefault(what, []).append(max(want - hit, 0)); return out
so_far = lambda i: sum(map(len, talk[i]))
def say(i, what): n = so_far(i); talk[i] += [T.text(300)]; talk[i] += [ask(i, what, n)]
for i in range(chats): talk[i] += [ask(i, "first", 0)]
for turn in range(3):
    for i in range(chats): say(i, "goes on")
for i in range(chats): talk[i].pop(); talk[i] += [ask(i, "reply anew", so_far(i))]
for i in range(chats): del talk[i][-2:]; say(i, "last message changed")
lost = s.count["killed"]                                    # until here everybody went on, or went back to the last message
for i in range(chats): say(i, "goes on"); del talk[i][-4:]; say(i, "at once, message before changed")      # the usual case: someone goes back in the conversation that is on the screen
for i in range(chats): del talk[i][-4:]; say(i, "message before changed")
for i in range(chats): p = talk[i][0]; cut = (40, 440)[i % 2]; talk[i] = [p[:-cut] + T.text(60)]; ask(i, "end of first message changed", len(p) - cut)
for w, x in bad.items(): print("%-30s read again: most %6d, together %8d of %d" % (w, max(x), sum(x), len(x)))
print(s.count)
# Whoever goes on, wants another reply or changes the last message never has the whole text read again. In cases 1 to 3 the memory cannot hold all places further back:
# they are given up before a conversation is, those of the conversations left longest ago first. FAR: how many may be read again as a whole there, for the message before (all
# conversations in turn, the worst order there is; case 5: without planes, whole blocks only) and the end of the first. No more than without such places: 12 and 12; there in case 2 10 of 36 that just go on and 6 of 12 last messages, too
FAR = {"0": (0, 0), "1": (12, 12), "2": (12, 12), "3": (0, 0), "4": (0, 0), "5": (10, 10)}[CASE]; whole = {w: sum(v > length // 2 for v in x) for w, x in bad.items()}; print("whole texts read again:", whole)
for w, most in ("first", 0), ("goes on", 0), ("reply anew", 0), ("last message changed", 0), ("at once, message before changed", 2 * (CASE == "2")), ("message before changed", FAR[0]), ("end of first message changed", FAR[1]): assert whole[w] <= most, "%s: %d whole texts are read again" % (w, whole[w])
for w in ("goes on", "reply anew", "last message changed", *(("message before changed", "end of first message changed") if CASE in "04" else ())): assert max(bad[w]) < answer + 2 * B, "%s: %d tokens are read again" % (w, max(bad[w]))
assert not lost and (s.count["killed"] == 0 or CASE in "1235"), "a conversation was lost"
print("ok")
