"""Two counts over evenings that are kept (runs/arena/TAG/*.json, quark/arena.py), beside the verdicts. Nobody is asked anything.

    python -m quark.moments DIR...              # a table: how its turns are made, and what it does in somebody's moment
    python -m quark.moments -v DIR...           # and every moment with what the duck did in it, to be read

body alone     the share of its turns (answers to somebody, that came out) that its body makes without a word: an act, a plan, something it walks to. A nod is counted by itself: a nod is what
               the program does when its brain has nothing to say
over a moment  how often it speaks while somebody takes a shot, sets the last block, counts, thinks (quark/mind/moment.py says when that is), of its turns that fall into such moments

The second is found by the same rule by which the program keeps quiet. Of evenings in which it does so it says only whether the program obeys itself. What it is worth there, somebody has to say who has
read the evening and does not know the rule (work/gen21/TODO.md, the rule for the trial)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from .mind.moment import Moment

LINE = re.compile(r"\s*([\d.]+) s\s+(.*)")
SAID = re.compile(r"(?P<who>[A-Z][a-z]+)(?P<out>, out of sight)?(?P<aside> \(not to the duck\))?: \"(?P<text>.*)\"$")


def rows(record: str) -> list[tuple[float, str]]:
    return [(float(m[1]), m[2]) for x in record.split("\n") if (m := LINE.match(x))]


def turns(d: dict) -> dict:
    """How its answers to people are made."""
    n = dict(turns=0, words=0, spoken=0, sound=0, nod=0, body=0, nothing=0)
    for c in d.get("calls") or []:
        r = c.get("reply") or {}
        if c.get("reason") != "heard" or c.get("superseded"):
            continue
        say, act, moves = (r.get("say") or "").strip(), r.get("emote"), bool(r.get("plan")) or r.get("goal") in ("come", "follow", "goto", "fetch")
        n["turns"] += 1
        n["words"] += len(say.split())
        n["spoken" if say else "body" if moves or (act and act != "nod") else "sound" if r.get("sound") else "nod" if act else "nothing"] += 1
    return n


def moments(record: str) -> list[dict]:
    """Every moment of somebody's in an evening: who, of what kind, from when to when, and what the duck did in it."""
    m, out, spoke = Moment(), [], {}
    for t, x in rows(record):
        if s := SAID.match(x):
            verdict = m.hear(s["text"], s["who"], t + len(s["text"].split()) / 2.7, not s["aside"])  # (it is heard when it has been said)
            if verdict != "open" or m.kind:
                spoke.setdefault(len(m.log) - 1, []).append((t, f"{s['who']}{'*' if s['aside'] else ''}: {s['text']}", verdict))
        elif re.match(r"\((?!the duck)\w+ (?:rolls|throws|kicks) the ball", x):
            m.rolls(True, t, x[1:].split()[0])
        elif x.startswith("The duck") and (m.kind or m.now(t)) and m.now(t):
            i, says = len(m.log) - 1, x.rstrip().endswith('"')
            last = spoke.get(i, [(0, "", "")])[-1]
            spoke.setdefault(i, []).append((t, x, "speaks" if says and last[2] != "answer" else "answers" if says else "sound" if re.search(r": (?:a|an|one|some|three|the)\b[^;]*(?:\(no words\)|;)", x) else "body"))
    for i, x in enumerate(m.log):
        out.append(x | dict(rows=spoke.get(i, [])))
    return out


def count(folder: Path, kind: str = "") -> dict:
    T, n, M = dict(turns=0, words=0, spoken=0, sound=0, nod=0, body=0, nothing=0), 0, []
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text())
        if not isinstance(d, dict) or "record" not in d or (kind and (d.get("kind") == "play") != (kind == "play")):
            continue
        n += 1
        T = {k: v + turns(d)[k] for k, v in T.items()}
        M += [x | dict(scene=f.stem) for x in moments(d["record"])]
    did = [v for x in M for _, _, v in x["rows"] if v in ("speaks", "answers", "sound", "body")]
    return dict(evenings=n, **T, moments=len(M), in_them={k: did.count(k) for k in ("speaks", "answers", "sound", "body")}, all=M)


if __name__ == "__main__":
    loud = "-v" in sys.argv
    print(f"{'':10} evenings  turns  words/turn  body alone  a nod  sound  |  moments  in them it speaks, answers, sounds, moves")
    for a, kind in [(x, k) for x in sys.argv[1:] if x != "-v" for k in (("",) if loud else ("", "play", "rest"))]:
        c = count(Path(a), kind)
        if not c["evenings"]:
            continue
        q, i = max(c["turns"], 1), c["in_them"]
        own = i["speaks"] + i["sound"] + i["body"]
        print(f"{'  ' + kind if kind else Path(a).name:10} {c['evenings']:8} {c['turns']:6} {c['words'] / q:11.1f} {c['body'] / q:11.0%} {c['nod'] / q:6.0%} {c['sound'] / q:6.0%}  | {c['moments']:8}  {i['speaks']:3} {i['answers']:3} {i['sound']:3} {i['body']:3}"
              + (f"   it speaks in {i['speaks'] / own:.0%} of {own}" if own else ""))
        if loud:
            for x in c["all"]:
                print(f"\n  [{x['scene']}] {x['who']}: {x['kind']}, {x['t']} to {x.get('end', '...')} ({x.get('how', 'the evening ended')})")
                for t, text, v in x["rows"]:
                    print(f"     {t:5.0f} {v:7} {text[:170]}")
