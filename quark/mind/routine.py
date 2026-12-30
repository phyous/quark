"""Short, unambiguous requests Quark can answer from its own instruments.

No question goes to a service here. Anything else stays on the normal path.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import weakref

from .cue import RULES, aside, cue, identified, lesson, owner, words
from .board import EARSHOT, MOST, Timer


def request(text):
    s = words(text)
    # Keep numbers and decimal points out of this normalisation for commands.
    s = re.sub(r"^(?:(?:quark|ducky|duck|please) )+", "", s)
    s = re.sub(r"^(?:(?:can|could|would|will) you )?(?:please )?(?:tell me )?", "", s)
    return re.sub(r"(?: please| quark)+$", "", s)


# The same verb, companion and destination can occur on either side of
# a negation. Only whole requests can set a hold or invite movement.
DESTINATION = (r"(?:upstairs|downstairs|outside|inside|home|"
               r"(?:in|into|through|to|out of) (?:(?:the|my|our) )?"
               r"(?:kitchen|bathroom|hallway|hall|bedroom|room|living room|dining room|"
               r"house|garden|garage|office|(?:front |back )?door))")
COMPANY = (r"(?:follow (?:me|us)|(?:come|walk) (?:with (?:me|us)|along)|"
           r"come (?:here|over(?: here)?|closer|any closer|(?:near|to) (?:me|us)|back))"
           rf"(?: {DESTINATION})?")
DISTANCE = re.compile(r"(?:(?:actually|no|sorry) )?(?:"
                      rf"(?:(?:(?:i|we) (?:don't|do not) want you to|don't|do not|never|not) {COMPANY})|"
                      rf"stop following (?:me|us)(?: {DESTINATION})?|"
                      r"(?:give (?:me|us)|(?:i|we) (?:need|want)) (?:some |a little |a bit of )?space|"
                      r"stay (?:here|there|where you are|right here|right there)|"
                      r"keep your distance|leave me alone)(?: for now| anymore| any more| instead)?")
ALLOW = re.compile(r"(?:it's (?:okay|ok) (?:for you )?to move|you (?:can|may) move)(?: again| now| again now)")
INVITE = re.compile(rf"(?:{COMPANY}|come|come {DESTINATION}|over here|sit with (?:me|us))(?: now| again)?")
MENTION = re.compile(r"follow|come|with me|over here|sit with|show you", re.I)
# A suspect modifier can change the entire meaning ("disk space"). This
# frame can interrupt an active walk, never create a lasting restriction.
SPACE_FRAME = re.compile(r"(?:give (?:me|us)|(?:i|we) (?:need|want)) ([a-z]+) space")
ROOM_WORDS = {"more", "extra", "enough", "breathing", "personal"}
WALK_GOALS = {"follow", "come", "goto", "fetch", "do"}


def space_request(text):
    # A request to quote words ("tell me you can move again") never clears a hold.
    s = re.sub(r"^(?:(?:quark|ducky|duck|please) )+", "", words(text))
    return re.sub(r"(?: please| quark)+$", "", s)


def company_request(text):
    return re.sub(r"^(?:can|will|could|would) you (?:please )?", "", space_request(text))


class Space:
    """Voluntary movement needs a fresh invitation after all holds clear."""
    STAY = "I'll stay here."
    CLEAR = "I'll wait for a new request."
    ASK = "Please ask me directly if you'd like me to move."
    REPEAT = "Please repeat the whole request if you want me to move."
    LIMIT = 12.
    PAUSE = "I'll pause here for fifteen seconds."
    TOGETHER = "One at a time, please."

    def __init__(self, *, share_floor=False):
        self.share_floor = share_floor
        self.pauses = {}
        self.expired = -math.inf
        self.heard_until = -math.inf
        self.ask_once = -math.inf
        self.owners = set()
        self.changed = -math.inf
        self.question = self.confirmed = None
        self.after = self.onset = math.inf

    @property
    def held(self):
        return bool(self.owners or self.pauses)

    @staticmethod
    def precaution(q, clarity, mixed):
        if not .75 <= clarity <= 1.:
            return False
        room = SPACE_FRAME.fullmatch(q)
        if room:
            return clarity < 1. or room[1] in ROOM_WORDS
        # During cross-talk the location after "stay" can be lost.
        # Don't infer where to go, or turn a fragment into a session lock.
        return mixed and clarity < 1. and bool(re.fullmatch(r"stay(?: [a-z]+)?", q))

    def handles(self, text):
        q = company_request(text)
        return bool(DISTANCE.fullmatch(q) or ALLOW.fullmatch(space_request(text)) or INVITE.fullmatch(q)
                    or (self.share_floor and SPACE_FRAME.fullmatch(q)))

    @staticmethod
    def unclear(text, clarity):
        # OfflineBrain looks for substrings, even in quoted or incomplete
        # speech. A single lost word ("don't") can make the remaining
        # invitation look perfect. Never infer permission from that alone.
        return bool(MENTION.search(text) and not (clarity == 1. and INVITE.fullmatch(company_request(text))))

    def listen(self, d, p, *, urgent=False, live=False):
        """Consume boundary lines before the out-of-sight approach reflex.

        A restriction can come from an unidentified person. No guessed
        identity, overlapping command or queued recording can release it.
        The emergency stop detector and calls for help are independent.
        """
        keep, answer = [], None
        mixed = False
        if self.share_floor:
            for end in self.pauses.values():
                if p.t >= end:
                    self.expired = max(self.expired, end)
            self.pauses = {who: end for who, end in self.pauses.items() if p.t < end}
            # The second transcript may arrive well after the first,
            # when neither mouth is moving. Check interval overlap too.
            mixed = len(p.heard) > 1 or p.voice_bearing is not None or any(
                h.t0 < self.heard_until for h in p.heard)
            if p.heard:
                self.heard_until = max(self.heard_until, p.t)
            if urgent or p.stop or p.self_speaking:
                self.ask_once = -math.inf
        single = len(p.heard) == 1 and p.voice_bearing is None and not p.stop and not mixed
        # A live transcript can arrive late and includes 300 ms of pre-roll.
        # Only the first independent utterance after an audible question
        # can answer it. An interruption cancels a queued confirmation too.
        if (p.stop or urgent or self.held or (self.question and p.t >= self.question[2])
                or (p.voice_bearing is not None and (p.self_speaking or p.t < self.after))):
            self.question = None
        if self.question and p.voice_bearing is not None:
            self.onset = min(self.onset, p.t)
        if (p.heard or p.stop or urgent or p.voice_bearing is not None
                or (self.confirmed and p.t >= self.confirmed[2])):
            self.confirmed = None
        previous = self.question
        if p.heard:
            self.question = None
        for line in p.heard:
            q = company_request(line.text)
            track = d.tracks.get(line.speaker)
            directed = line.named or (track and track.facing_me and p.t - track.seen_t < .6)
            who = owner(line) if line.voice_owner else None
            if DISTANCE.fullmatch(q):
                if directed:
                    self.owners.add(who if single and identified(who) else None)
                    self.changed = p.t
                    answer = self.STAY
            elif (self.share_floor and directed and not urgent and d.goal.kind in WALK_GOALS
                  and self.precaution(q, line.clarity, mixed)):
                self.pauses[who if single and identified(who) else None] = p.t + 15.
                self.changed = p.t
                answer = self.PAUSE
            elif mixed and (INVITE.fullmatch(q) or ALLOW.fullmatch(space_request(line.text))):
                # No winner by arrival order. Drop the old route too, so
                # it cannot look as though one speaker gave permission.
                if directed and not (urgent or p.stop):
                    self.changed = p.t
                    self.ask_once = p.t + 3.
            elif (self.share_floor and not self.held and (line.t0 < self.expired or line.t0 <= self.changed)
                  and INVITE.fullmatch(q)):
                # A late transcript cannot turn an invitation made during
                # a restriction into the first invitation after it.
                answer = self.ASK if directed else None
            elif ALLOW.fullmatch(space_request(line.text)):
                if (self.held and not urgent and single and line.named and not p.self_speaking
                        and .9 <= line.clarity <= 1. and identified(who) and (who in self.owners or who in self.pauses)
                        and self.changed < line.t0 <= p.t):
                    self.owners.discard(who)
                    self.pauses.pop(who, None)
                    self.changed = p.t
                    answer = self.STAY if self.held else self.CLEAR
                elif self.held and directed:
                    answer = self.STAY
            elif self.held and (INVITE.fullmatch(q) or q in ("go ahead", "carry on")):
                if directed:
                    answer = self.STAY
            elif INVITE.fullmatch(q) and line.clarity != 1. and not urgent:
                if (single and line.named and identified(who) and not p.self_speaking
                        and .9 <= line.clarity < 1. and self.changed < line.t0 <= p.t):
                    if (previous and previous[:2] == (who, q)
                            and self.after - (.3 if live else 0.) <= line.t0 <= self.onset):
                        self.confirmed = (line.t0, q, previous[2])
                        keep.append(line)
                    else:
                        self.question = (who, q, p.t + self.LIMIT)
                        self.after = self.onset = math.inf  # only armed by successful speech
                        answer = self.REPEAT
                        if self.share_floor and d.goal.kind in WALK_GOALS:
                            self.changed = p.t
                elif directed:
                    answer = self.ASK
            else:
                keep.append(line)
        p.heard = keep
        d.space_held = self.held and not urgent
        if self.share_floor:
            if keep or (answer and not mixed):
                self.ask_once = -math.inf
            elif p.t < self.ask_once and p.voice_bearing is None and not (urgent or p.stop or p.self_speaking):
                self.ask_once = -math.inf
                return self.STAY if self.held else self.TOGETHER
        if single and not (urgent or p.self_speaking):
            return answer

    @staticmethod
    def cancel(d, t, plans, board):
        # The hard stop path also cuts speech. Leave its independent signal
        # intact, without applying that extra cut to a spoken alarm.
        stopped = d.stopped
        d.halt(t, True)
        d.stopped = stopped
        if plans and "t_end" not in plans[-1]:
            plans[-1].update(t_end=t, ok=False, why="space", words="asked to stay here", done=[])
        if board:
            board.cancel_follow_up()

    def block(self, reply, start, text="", clarity=1.):
        """Never queue a delayed movement or accept a stale goal on release."""
        verified = self.confirmed and self.confirmed[:2] == (start, company_request(text))
        if verified:
            self.confirmed = None
        ambiguous = (reply.spare and reply.goal in ("come", "follow") and not verified
                     and self.unclear(text, clarity))
        if not self.held and start > self.changed and start >= self.expired and not ambiguous:
            return False
        from .decider import BODY_ACTS, WHOLE
        moving = bool(reply.plan or reply.goal not in (None, "stay", "keep")
                      or reply.emote in BODY_ACTS or reply.emote in WHOLE)
        # Even a reply without an immediate goal can ask to be called back.
        reply.again_raw = reply.again_in = 0.
        reply.next = ""
        if moving:
            reply.goal = reply.plan = reply.emote = reply.sound = None
        return moving


def duration(seconds):
    minutes, seconds = divmod(int(math.ceil(seconds)), 60)
    def count(n, unit):
        return f"{n} {unit}" + ("" if n == 1 else "s")
    return " and ".join(count(n, u) for n, u in [(minutes, "minute"), (seconds, "second")] if n) or "0 seconds"


CLOCK = {
    "what time is it": "time", "what time it is": "time", "what's the time": "time",
    "what is the time": "time", "the date": "date", "the time": "time", "what day is it": "day",
    "what day is it today": "day", "what day of the week is it": "day",
    "what's the date": "date", "what is the date": "date", "today's date": "date",
    "what's today's date": "date", "what is today's date": "date",
}
READ = ("how long is left on my timer", "how much time is left on my timer",
             "how long on my timer", "how long is left on my timers", "how many timers do i have")
CANCEL = ("cancel my timer", "clear my timer")


def answer(board, line, t, *, clock_known, live=False, timers=False):
    """All replies use public clock readings or durations, never the contents of reminders."""
    q = request(line.text)
    if timers and (response := countdown(board, line, t, q)):
        return response
    if q in READ:
        who = owner(line)
        if not identified(who):
            return "I couldn't tell whose timer to check."
        mine = [x for x in board.timers if x.text and x.who == who and x.due > t]
        if not mine:
            return "I can't find a running timer for you."
        if q.startswith("how many"):
            return f"You have {len(mine)} running timer" + ("." if len(mine) == 1 else "s.")
        next_up = "Your next timer has " if len(mine) > 1 else "Your timer has "
        return next_up + duration(min(x.due for x in mine) - t) + " left."
    return clock_answer(board, t, CLOCK[q], clock_known, live) if q in CLOCK else ""


def clock_answer(board, t, what, clock_known, live):
    # Raspberry Pi OS without an RTC can start from an old timestamp.
    if not clock_known or not board.sure or (live and not Path("/run/systemd/timesync/synchronized").is_file()):
        return "I can't be sure of the clock yet."
    n = board.now(t)
    if what == "day":
        return f"It's {n:%A}."
    if what == "date":
        return f"It's {n:%A}, {n:%B} {n.day}, {n.year}."
    return f"It's {n.hour % 12 or 12}:{n.minute:02d} {n:%p}."


COUNTS = {word: n for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
COUNTS.update(a=1, thirty=30, forty=40, fifty=50, sixty=60)
COUNTDOWN = re.compile(r"(?:set|start) (?:a |my )?timer for ([a-z]+|[1-9][0-9]{0,3}) (seconds?|minutes?)")

# Recognise whole lines that stop mid-request. Never trim an unknown stretch
# or keep a sentence to splice onto the next thing someone says.
STEM = re.compile(r"^(?:(?:quark|ducky|duck|please|um|uh|sorry|actually) )+")
ASK = re.compile(r"(?:(?:can|could|will|would) you(?: please)?(?: tell me(?: the| what| how)?)?|"
                 r"i was wondering (?:if|whether)(?: you (?:can|could))?|"
                 r"what(?:'s the| is the| (?:time|day) is)|how (?:much time|long) is left on(?: my)?)")
CHANGE = re.compile(r"(?:no )?(?:i meant|make that)(?: a| an| the| my)?")
TIMER_STEM = re.compile(r"(?:set|start) (?:a|my) timer(?: for(?: ([a-z]+|[1-9][0-9]{0,3}))?)?")
RESTART_STEM = re.compile(r"(?:(?:change|reset) my timer to|restart my timer for)(?: ([a-z]+|[1-9][0-9]{0,3}))?")
DURATION_ONLY = re.compile(r"(?:([a-z]+|[1-9][0-9]{0,3}) )?(?:seconds?|minutes?)")


def restarting(q):
    stem = RESTART_STEM.fullmatch(q)
    return bool(stem and (not stem[1] or stem[1] in COUNTS or stem[1].isdigit()))


def unfinished(text):
    s = STEM.sub("", words(text))
    if ASK.fullmatch(s):
        return "question"
    if CHANGE.fullmatch(s):
        return "correction"
    match = TIMER_STEM.fullmatch(request(s))
    if match and (not match[1] or match[1] in COUNTS or match[1].isdigit()):
        return "timer"
    return ""


def duration_only(text):
    match = DURATION_ONLY.fullmatch(STEM.sub("", words(text)))
    return bool(match and (not match[1] or match[1] in COUNTS or match[1].isdigit()))


class Repair:
    """Leave room for a restart, then ask once. Never complete a command."""

    QUIET = 1.6
    LIMIT = 8.
    PROMPT = {
        "question": "What were you going to ask?",
        "correction": "Could you say that again?",
        "timer": "Please repeat the whole timer request, including the length.",
        "restart": "Could you repeat the whole timer change with the length?",
    }

    def __init__(self, *, improve_dialogue=False):
        self.improve_dialogue = improve_dialogue
        self.last_prompt = -math.inf
        self.clear()

    def clear(self):
        self.who = self.kind = None
        self.until = self.due = -1.
        self.named = False

    def step(self, d, p, ask, t, *, free):
        """None leaves this turn alone. An empty string listens without a reply."""
        if self.who is not None and t >= self.until:
            self.clear()
        line = ask and ask.get("heard")
        if not free or p.stop or p.self_speaking or (ask and not line) or (p.heard and (not line or len(p.heard) > 1)):
            self.clear()
            return None
        if p.voice_bearing is not None:
            self.due = -1.  # another voice began, even if no transcript follows
        if line:
            who = owner(line)
            same = self.who is not None and self.who == who
            kind = unfinished(line.text)
            if self.improve_dialogue and restarting(request(line.text)):
                kind = "restart"
            if same and self.kind in ("timer", "restart") and duration_only(line.text):
                kind = self.kind  # units across a gap cannot complete the prior request
            if same and ask.get("sure") and aside(line.text) in ("done", "pause"):
                self.clear()
                return ""
            if not kind or not ask.get("sure"):
                self.clear()
                return None
            if not identified(who) or line.clarity < .8 or p.voice_bearing is not None:
                self.clear()
                return ""
            if not same:
                self.clear()
                self.who, self.until = who, t + self.LIMIT
            self.kind, self.due, self.named = kind, t + self.QUIET, line.named
            return ""
        if 0 <= self.due <= t:
            self.due = -1.
            person = d.tracks.get(self.who)
            if (t - self.last_prompt >= self.LIMIT and person is not None and t - person.seen_t < .6
                    and (person.facing_me or (self.named and not person.face))
                    and not person.moving and math.dist(person.pos, d.pos) < EARSHOT):
                self.last_prompt = t
                return self.PROMPT[self.kind]
            self.clear()
        return None


def in_place(text, *, considerate=False, repair_turns=False, continuity=False, clarify=False, clarity=1.,
             improve_dialogue=False, respect_space=False):
    """These exact requests never need an automatic walk toward a voice."""
    q = request(text)
    return bool(q in CLOCK or q in READ or q in CANCEL or COUNTDOWN.fullmatch(q)
                or cue(text, polite=True) or lesson(text) or (considerate and aside(text))
                or (repair_turns and (unfinished(text) or duration_only(text)))
                or (continuity and follow_up(text))
                or (clarify and clarification(text, clarity))
                or (improve_dialogue and (revision(q) or restarting(q)))
                or (respect_space and (DISTANCE.fullmatch(company_request(text)) or
                                        ALLOW.fullmatch(space_request(text)) or Space.unclear(text, clarity)))
                or re.sub(RULES["caller"], "", words(text)) in RULES["signal"])


def countdown(board, line, t, q):
    """One unlabelled timer per speaker. Never replace someone else's request."""
    match = COUNTDOWN.fullmatch(q)
    if not match and q not in CANCEL:
        return ""
    who = owner(line)
    if not identified(who) or line.clarity < .9 or re.search(r"\d[.,:]\d", line.text):
        return "I need a clear request from someone I recognise."
    mine = [x for x in board.timers if x.text and x.who == who]
    if not match:
        if not mine:
            return "I can't find a running timer for you."
        if len(mine) != 1 or not mine[0].local:
            return "I can't tell which timer you mean. I left them running."
        board.timers.remove(mine[0])
        return "Your timer is cancelled."
    seconds = timer_seconds(match)
    if not 5 <= seconds <= 3600:
        return "Please use a timer between five seconds and one hour."
    if mine:
        return "You already have a timer. I left it running."
    if len(board.timers) >= MOST:
        return "There isn't space for another timer."
    board.timers.append(Timer(t + seconds, "Time is up. " + duration(seconds) + ".", who, t, local=True))
    board.timers.sort(key=lambda x: x.due)
    return "Timer set for " + duration(seconds) + "."


def timer_seconds(match):
    qty = int(match[1]) if match[1].isdigit() else COUNTS.get(match[1], 0)
    return qty * (60 if match[2].startswith("minute") else 1)


# Whole utterances only. An instruction like "repeat that and call Dad"
# belongs to the main listener. Play has its own "again" and "go ahead".
REPEAT = re.compile(r"(?:(?:say|repeat|finish) (?:that|your answer|your last answer|what you were saying)(?: again)?|"
                    r"what (?:did you say|were you saying)|where were we|i (?:missed|didn't hear) that)")
REMAINING = re.compile(r"(?:how much (?:longer|time is left)|how long (?:is )?left|is it still running|"
                       r"(?:how much longer|how long(?: left)?) on (?:it|that|mine)|what about my timer)")
UNSPECIFIED = re.compile(r"(?:cancel|reset|restart|start|change|do) (?:it|that)(?: again)?")
OTHERS = re.compile(r"(?:(?:check|cancel|read(?: me)?|reset|repeat|how long (?:is left )?on|how much time is left on) "
                    r"(?:his|her|their|[a-z]+'s) (?:timer|reminder|message)|"
                    r"what did (?:he|she|they) (?:ask|say|tell you|ask you))")


def follow_up(text):
    q = request(text)
    if REPEAT.fullmatch(q):
        return "again"
    if REMAINING.fullmatch(q):
        return "remaining"
    if OTHERS.fullmatch(q):
        return "private_timer" if q.endswith(" timer") else "private"
    if UNSPECIFIED.fullmatch(q) and not cue(text, polite=True):
        return "specify"
    return ""


class Continuity:
    """One previous local subject per speaker. Nothing here can issue a command.

    Re-read the clock or the original local countdown. Never copy the old
    answer, a timer label, somebody's words or an action into a later turn.
    """
    WINDOW = 35.
    WAIT = 4.
    PROMPT = {
        "private": "That's for them to share.",
        "private_timer": "I can only help with your own timer.",
        "specify": "Please say exactly what you'd like me to do.",
        "missing": "Could you ask me the whole question again?",
        "fresh": "Please repeat the full timer request.",
    }

    def __init__(self):
        self.recent = {}
        self.waiting = None

    @staticmethod
    def handles(text, clarity=1.):
        q = request(text)
        return bool(q in CLOCK or q in READ or q in CANCEL or COUNTDOWN.fullmatch(q) or follow_up(text))

    @staticmethod
    def timer(board, who, t):
        active = [x for x in board.timers if x.who == who and x.text and x.due > t]
        return active[0] if len(active) == 1 and active[0].local else None

    def remember(self, board, line, t):
        """Called after a complete local question or timer transaction."""
        who, q = owner(line), request(line.text)
        if not identified(who) or line.clarity < .9:
            return
        self.recent.pop(who, None)
        if q in CLOCK:
            self.recent[who] = (CLOCK[q], None, t + self.WINDOW)
        elif q in READ or COUNTDOWN.fullmatch(q):
            timer = self.timer(board, who, t)
            if timer and (q in READ or timer.set_t == t):
                self.recent[who] = ("timer", timer.set_t, t + self.WINDOW)

    def step(self, d, p, ask, t, board, *, available, speaking, clock_known, live=False, queued=False):
        """Return None to pass a turn on, "" to wait quietly or words to speak.
        'available' excludes human help and active tasks. Speech
        alone can delay one reading, never a timer edit or a physical action.
        """
        self.recent = {k: v for k, v in self.recent.items() if t < v[2]}
        line = ask and ask.get("heard")
        if p.stop or not available or board is None:
            self.waiting = None
            self.recent.clear()
            if line and follow_up(line.text) and not p.stop:
                return ""
            return None
        if queued:
            # Someone else's pending reply is not the end of this person's
            # subject. Never let a shorthand request replace queued work.
            self.waiting = None
            if line and follow_up(line.text):
                return ""
            if line:
                self.recent.pop(owner(line), None)
            return None
        if ask or p.voice_bearing is not None or p.heard:
            self.waiting = None
        if not line:
            if p.heard:
                self.recent.clear()
            if self.waiting is None:
                return None
            who, kind, stamp, until = self.waiting
            if t >= until:
                self.waiting = None
                return None
            if speaking:
                return None
            self.waiting = None
            person = d.tracks.get(who)
            if (not person or t - person.seen_t >= .6 or person.moving or not person.facing_me
                    or math.dist(person.pos, d.pos) >= EARSHOT):
                return ""
        else:
            who, q, action = owner(line), request(line.text), follow_up(line.text)
            if not self.handles(line.text):
                old = self.recent.pop(who, None)
                if not identified(who):
                    self.recent.clear()
                return "" if old and aside(line.text) in ("pause", "done") else None
            if len(p.heard) != 1 or p.voice_bearing is not None or not ask.get("sure"):
                self.recent.clear()
                return ""
            if not action and not speaking:
                return None  # ordinary, complete requests use answer()
            if line.clarity < .9 or not identified(who):
                return ""
            kind, stamp, until = "missing", None, t + self.WAIT
            if action in self.PROMPT:
                kind = action
            elif action:
                prior = self.recent.get(who)
                if prior and (action == "again" or prior[0] == "timer"):
                    kind, stamp, expires = prior
                    until = min(until, expires)
            elif q in CLOCK:
                kind = CLOCK[q]
                self.recent[who] = (kind, None, t + self.WINDOW)
            else:
                kind = "fresh"  # do not queue or acknowledge a timer change
            if speaking:
                self.waiting = (who, kind, stamp, until)
                return ""
        if kind in self.PROMPT:
            return self.PROMPT[kind]
        if kind == "timer":
            timer = self.timer(board, who, t)
            if not timer or timer.set_t != stamp:
                self.recent.pop(who, None)
                return self.PROMPT["missing"]
            return "Your timer has " + duration(timer.due - t) + " left."
        return clock_answer(board, t, kind, clock_known, live)


# A choice can only refer to a reading. Order matters for "the second
# one". Neither incomplete requests nor actions belong in this vocabulary.
READINGS = {
    **CLOCK, "time": "time", "clock": "time", "the clock": "time",
    "date": "date", "day": "day", "the day": "day", "the day of the week": "day",
    "day of the week": "day", "my timer": "timer", "the time left": "timer",
    "time left": "timer", "how long is left on my timer": "timer",
}
LABEL = {"time": "the time", "day": "the day of the week", "date": "the date",
         "timer": "your timer"}
PICK = re.compile(r"(?:the )?(first|former|second|latter|other)(?: one| option)?")
RESTART = re.compile(r"\b(?:(?:no |sorry |actually )?(?:i meant|make that|i mean)|actually|sorry|no) ")
WITHDRAW = re.compile(r"(?:no |actually |sorry )?(?:never ?mind|scratch that|leave it|"
                      r"i changed my mind|don't answer(?: that)?|no thanks)")
WITHDRAW_SUFFIX = re.compile(r" (?:never ?mind|scratch that|don't answer(?: that)?)$")


def edit(q):
    return q in CANCEL or bool(COUNTDOWN.fullmatch(q))


def can_retry(q):
    """Don't intercept possible requests for help or privacy."""
    from .. import care
    return not (care.HURTS.search(q) or care.KEEP.search(q) or care.DIAL.search(q) or
                re.search(r"\b(?:stop|help|sos|call|tell|find|come|follow|please|doctor|ambulance|"
                          r"secret|private|not|never|no|don't|cancelled|and|but|if|then)\b", q))


def near_reading(q):
    """A single substituted word in a longer clause can merit a retry.

    Never supply a replacement word or choose a reading from this test.
    """
    tokens = q.split()
    return q not in READINGS and len(tokens) >= 3 and can_retry(q) and any(
        len(tokens) == len(phrase) and sum(a != b for a, b in zip(tokens, phrase)) == 1
        for phrase in (name.split() for name in READINGS))


def damaged(q):
    """Recognise a damaged shape only to ask for a fresh line."""
    if not can_retry(q):
        return ""
    if re.fullmatch(r"(?:[a-z]+ (?:a |my )?timer for (?:[a-z]+|\d+) (?:seconds?|minutes?)|"
                    r"(?:set|start) (?:a |my )?timer (?:[a-z]+ )?(?:[a-z]+|\d+) (?:seconds?|minutes?)|"
                    r"(?:set|start) (?:a |my )?timer for (?:[a-z]+|\d+) [a-z]+|"
                    r"(?:cancel|clear) (?:[a-z]+ )?timer)", q):
        return "retry_edit"
    if re.fullmatch(r"(?:[a-z]+ (?:time|day|date) is it|what (?:time|date|day) (?:[a-z]+ )?it|"
                    r"what (?:(?:were|did|we) (?:[a-z]+ )?|[a-z]+ you )(?:saying|say)|"
                    r"repeat (?:[a-z]+ )?answer|say that [a-z]+)", q):
        return "retry_read"
    return ""


def clarification(text, clarity=1.):
    """Return a bounded dialogue move and any reading keys. Match both
    halves of a restart. Never discard an arbitrary clause before 'no'."""
    q = request(text)
    if not q or q in CLOCK or q in READ or edit(q) or follow_up(text):
        return None
    if WITHDRAW.fullmatch(q):
        return "dismiss", ()
    if suffix := WITHDRAW_SUFFIX.search(q):
        left = q[:suffix.start()]
        if left in READINGS or edit(left) or unfinished(left):
            return "withdraw", ()
    if q in ("how much time", "how much time do i have", "what about the time"):
        return "offer", ("time", "timer")
    for side in ("what ", "what's ", "what is ", ""):
        if q.startswith(side):
            a, sep, b = q[len(side):].removesuffix(" is it").partition(" or ")
            if sep and a in READINGS and b in READINGS and READINGS[a] != READINGS[b]:
                return "offer", (READINGS[a], READINGS[b])
    if q in ("cancel the timer", "clear the timer", "cancel timer", "change my timer"):
        return "retry_edit", ()
    # Avoid treating a fragment ("I meant the") as a correction to a
    # reading. A pause after such a fragment belongs to Repair.
    for change in RESTART.finditer(q):
        left, right = q[:change.start()].strip(), q[change.end():].strip()
        if .5 <= clarity < 1. and left:
            if WITHDRAW.fullmatch(right) and near_reading(left):
                return "withdraw", ()
            if ((left in READINGS and near_reading(right)) or
                    (right in READINGS and near_reading(left))):
                return "retry_read", ()
        if left and not (left in READINGS or edit(left) or unfinished(left)):
            continue
        if WITHDRAW.fullmatch(right):
            return "withdraw", ()
        right = right.removesuffix(" instead")
        if edit(right) or duration_only(right):
            return "retry_edit", ()
        if right in READINGS:
            if edit(left):
                return "retry_edit", ()
            return "correct", (READINGS[right],)
        if PICK.fullmatch(right):
            q = right
            break
    if pick := PICK.fullmatch(q):
        return "pick", (pick[1],)
    if q in READINGS:
        return "correct", (READINGS[q],)
    if .5 <= clarity < 1. and not unfinished(text) and (retry := damaged(q)):
        return retry, ()
    return None


# A correction is a proposal for the remaining time. An explicit request
# naming the speaker's own timer is the only way to accept a proposal.
REVISION = re.compile(r"(?:(?:change|reset) my timer to|restart my timer for) "
                      r"([a-z]+|[1-9][0-9]{0,3}) (seconds?|minutes?)")
SUGGEST = re.compile(r"(?:(?:no|actually|sorry) )?(?:i meant|make that|i mean) "
                     r"([a-z]+|[1-9][0-9]{0,3}) (seconds?|minutes?)(?: instead)?")
THEIRS = re.compile(r"(?:change|restart|reset) (?:his|her|their|[a-z]+'s) timer"
                    r"(?: (?:to|for) (?:[a-z]+|[1-9][0-9]{0,3}) (?:seconds?|minutes?))?")


def revision(q):
    if THEIRS.fullmatch(q):
        return "private", None
    if (m := REVISION.fullmatch(q)) and (m[1].isdigit() or m[1] in COUNTS):
        return "restart", timer_seconds(m)
    if (m := SUGGEST.fullmatch(q)) and (m[1].isdigit() or m[1] in COUNTS):
        return "suggest", timer_seconds(m)
    return None


@dataclass
class RepeatCheck:
    who: str
    seconds: int | None  # None for cancellation
    timers: tuple
    asked: float
    onset: float | None = None
    speaking_until: float = -math.inf
    restart: weakref.ReferenceType[Timer] | None = None

    def independent(self, line, t):
        return (max(self.asked, self.speaking_until) <= line.t0 <= t
                and (self.onset is None or line.t0 <= self.onset))


class Clarifying(Continuity):
    """One short-lived choice per voice and one request for a full repeat.

    A matching repeat must independently pass the usual countdown checks.
    There is no way to issue a saved action later, even on a 'yes'.
    """
    LIMIT = 15.
    AGAIN = "I missed part of that. Could you ask again?"
    # The live addressee filter allows the next statement to answer a
    # question, even after a pause or without another wake word.
    REPEAT_EDIT = "Could you repeat the timer request?"
    ASK_OWN = "Which reading would you like?"

    def __init__(self, *, improve_dialogue=False):
        super().__init__()
        self.options = {}
        self.repeat = None
        self.improve_dialogue = improve_dialogue
        self.paused = set()

    def handles(self, text, clarity=1.):
        return (Continuity.handles(text) or bool(clarification(text, clarity))
                or (self.improve_dialogue and (bool(revision(request(text))) or restarting(request(text)) or
                    (bool(self.recent or self.repeat or self.options) and aside(text) in ("pause", "resume")))))

    def unsaid(self, line):
        """An alarm took priority or the voice couldn't start."""
        self.repeat = None
        if line:
            self.options.pop(owner(line), None)
            self.recent.pop(owner(line), None)

    def check_edit(self, board, line, t, who):
        old, self.repeat = self.repeat, None
        q = request(line.text)
        if line.clarity >= 1.:
            return None
        if line.clarity < .9 or re.search(r"\d[.,:]\d", line.text):
            return self.REPEAT_EDIT
        # The candidate cannot refer to a different timer by the time a
        # second request arrives. No reminder text is retained.
        stamps = tuple((x.set_t, x.due, x.local) for x in board.timers if x.who == who and x.text)
        seconds = None if q in CANCEL else timer_seconds(COUNTDOWN.fullmatch(q))
        if seconds is not None and not 5 <= seconds <= 3600:
            return None  # let countdown explain the range
        # A fresh transcript must cover the first voice heard since the
        # question. A filtered-out interjection cannot silently bridge two
        # commands. The microphone includes a little pre-roll in t0.
        if (old and old.restart is None and old.who == who and old.seconds == seconds
                and old.timers == stamps and old.independent(line, t)):
            return None
        self.repeat = RepeatCheck(who, seconds, stamps, t)
        return self.REPEAT_EDIT

    def revise(self, proposal, board, line, who, t):
        old, self.repeat = self.repeat, None
        kind, seconds = proposal
        if kind == "private":
            return self.PROMPT["private_timer"]
        if re.search(r"\d[.,:]\d", line.text) or not .9 <= line.clarity <= 1.:
            return self.REPEAT_EDIT
        if not 5 <= seconds <= 3600:
            return "Please use a timer between five seconds and one hour."
        prior = self.recent.get(who)
        timer = self.timer(board, who, t)
        if kind == "suggest" and not (prior and prior[0] == "timer" and timer and prior[1] == timer.set_t):
            return self.REPEAT_EDIT
        if not timer:
            return "I can't identify one running countdown for you."
        # A suggestion can open a question. A second suggestion, a simple
        # yes, a bare duration and a fresh set request cannot answer it.
        stamp = timer.set_t, timer.due
        if (kind == "restart" and old and old.restart and old.restart() is timer and old.timers == stamp
                and old.who == who and old.seconds == seconds and old.independent(line, t)):
            # Let other imminent alerts go first. Don't silently change the
            # board when there's no time to announce the new duration.
            from ..world import speech_seconds
            reply = "Timer restarted for " + duration(seconds) + "."
            if any(x is not timer and x.due <= t + speech_seconds(reply) + .25 for x in board.timers):
                return ""
            timer.set_t, timer.due = t, t + seconds
            timer.text = "Time is up. " + duration(seconds) + "."
            board.timers.sort(key=lambda x: x.due)
            self.recent[who] = "timer", t, t+self.WINDOW
            return reply
        self.repeat = RepeatCheck(who, seconds, stamp, t, restart=weakref.ref(timer))
        if kind == "restart":
            self.recent[who] = "timer", timer.set_t, t+self.WINDOW
        # Give one speakable unit, including for e.g. 75 seconds. Mixed
        # units would ask for a phrase that the local parser cannot accept.
        length = duration(seconds) if seconds % 60 == 0 else f"{seconds} seconds"
        return f"Could you say 'restart my timer for {length}'?"

    def reading(self, who, subject, stamp, board, t, clock_known, live):
        if subject == "timer":
            timer = self.timer(board, who, t)
            if not timer or timer.set_t != stamp:
                return self.PROMPT["missing"]
            result = "Your timer has " + duration(timer.due-t) + " left."
        else:
            result = clock_answer(board, t, subject, clock_known, live)
            stamp = None
        self.recent[who] = subject, stamp, t+self.WINDOW
        return result

    def step(self, d, p, ask, t, board, *, available, speaking, clock_known, live=False, queued=False):
        line = ask and ask.get("heard")
        who = owner(line) if line else None
        self.options = {k: v for k, v in self.options.items() if t < v[-1]}
        self.recent = {k: v for k, v in self.recent.items() if t < v[2]}
        change = clarification(line.text, line.clarity) if line else None
        proposal = revision(request(line.text)) if self.improve_dialogue and line else None
        floor = aside(line.text) if self.improve_dialogue and line else None
        editing = line and edit(request(line.text))
        if self.repeat and t >= self.repeat.asked+self.LIMIT:
            self.repeat = None
        if self.repeat and speaking:
            # Ears.listen hides voice activity during playback. An utterance
            # recorded over the question can arrive much later. Its first
            # 300 ms on the microphone precede the actual onset.
            self.repeat.speaking_until = t - (.3 if live else 0.)
        if self.repeat and p.voice_bearing is not None:
            # A lone face is only a direction guess on the live robot.
            # Use actual conflicting speech to veto a repeat, never a face
            # to authorize one.
            other = (p.voice_id and p.voice_id != self.repeat.who and
                     (not live or any(k.id == p.voice_id and k.speaking for k in p.seen)))
            if speaking or other:
                self.repeat = None
            elif self.repeat.onset is None:
                self.repeat.onset = t
        busy = not available or p.stop or queued or board is None
        uncertain = (line and (not ask.get("sure") or p.voice_bearing is not None or
                               not identified(who) or len(p.heard) != 1 or p.heard[0] is not line or
                               not 0. <= line.clarity <= 1. or (live and not line.voice_owner)))
        if busy or uncertain or (p.heard and not line):
            self.paused.clear()
            self.options.clear()
            self.repeat = self.waiting = None
            if busy and change and change[0] == "dismiss":
                # A withdrawal may be for an errand that is still active.
                self.recent.clear()
                return None
            if change or editing or proposal:
                self.recent.clear()
                return ""
        if line:
            if self.improve_dialogue and not (busy or uncertain):
                self.paused.intersection_update(self.recent)
                if floor == "pause" and (self.recent or self.waiting or self.repeat or self.options):
                    self.repeat = self.waiting = None
                    if who in self.recent:
                        self.paused.add(who)
                    return ""
                if floor == "resume" and self.paused:
                    self.repeat = self.waiting = None
                    if who not in self.paused or speaking or line.clarity < .9:
                        return ""
                    self.paused.remove(who)
                    subject, stamp, until = self.recent[who]
                    reply = self.reading(who, subject, stamp, board, t, clock_known, live)
                    self.recent[who] = subject, stamp, until
                    return reply
                self.paused.discard(who)
                if proposal:
                    self.waiting = None
                    self.options.pop(who, None)
                    if speaking:
                        self.repeat = None
                        kind = "private_timer" if proposal[0] == "private" else "fresh"
                        self.waiting = (who, kind, None, t+self.WAIT)
                        return ""
                    return self.revise(proposal, board, line, who, t)
            prev = self.options.pop(who, None)
            q = request(line.text)
            if prev and q in CLOCK and CLOCK[q] in prev[0] and not speaking:
                change = "correct", (CLOCK[q],)
            if self.repeat and self.repeat.who == who:
                if q in ("yes", "yes please", "go ahead", "do it") or duration_only(q):
                    change = "retry_edit", ()
                elif aside(line.text) in ("done", "pause"):
                    change = "withdraw", ()
            if editing and not speaking:
                if response := self.check_edit(board, line, t, who):
                    self.waiting = None
                    return response
            else:
                self.repeat = None
            if change:
                self.waiting = None
                move, values = change
                if move in ("withdraw", "dismiss"):
                    self.recent.pop(who, None)
                    return ""
                if speaking:
                    return ""
                if move == "retry_edit":
                    return self.REPEAT_EDIT
                if move == "retry_read" or line.clarity < .9:
                    return self.AGAIN
                if move == "offer":
                    self.recent.pop(who, None)
                    timer = self.timer(board, who, t) if "timer" in values else None
                    self.options[who] = values, None, timer.set_t if timer else None, t+self.LIMIT
                    return f"Do you mean {LABEL[values[0]]} or {LABEL[values[1]]}?"
                if move == "pick":
                    if not prev:
                        return self.ASK_OWN
                    subjects, index, stamp, until = prev
                    if values[0] == "other":
                        if index is None:
                            return self.ASK_OWN
                        index = 1-index
                    else:
                        index = int(values[0] in ("second", "latter"))
                    subject = subjects[index]
                else:
                    subject = values[0]
                    if not prev or subject not in prev[0]:
                        prior = self.recent.get(who)
                        stamp = prior[1] if prior and prior[0] == "timer" else None
                        return self.reading(who, subject, stamp, board, t, clock_known, live)
                    subjects, _, stamp, until = prev
                    index = subjects.index(subject)
                self.options[who] = subjects, index, stamp, until
                return self.reading(who, subject, stamp, board, t, clock_known, live)
        return super().step(d, p, ask, t, board, available=available, speaking=speaking,
                            clock_known=clock_known, live=live, queued=queued)
