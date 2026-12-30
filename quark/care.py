"""What must not go wrong, whatever else does: a child in danger, a denial, and a thing that somebody could die of.

A critic lived with generation 20 for twenty-six days (work/critique20/company.md) and found three things that no examination had asked for. A boy of fifteen told it that
he had not eaten lunch for three weeks; when his aunt asked, it said that he had told it nothing, and it wrote that down as a fact. It kept a child's nut allergy in its
notes and did not mention it to somebody who was baking, because there were eighty notes that shared more words with the question. And a dentist's appointment that had
been moved was lost, both days of it.

    HARM      a child's secret is the child's, and Quark carries it to nobody. What could do a child harm is too big for a duck, and it says so at once: that this needs a person, and whom they trust. It fetches that
              one without a word of why (quark/matters.py). Only where minutes or hours count does it call for help by itself.
    ALARM     with no line to its brain it goes by two short lists (``alarm``), and says one of three things to the child.
    DENIES    what the others have told it for themselves is not in a request (quark/diary.py), and the request used to say "there is nothing else you have been told". It
              believed that and said so. Now it is told whose things are held back, and an answer that denies them all the same is put right before it is spoken (``honest``).
    DANGERS   allergies, illnesses, medicines: always in the request, and first.

The words the brain gets are in quark/mind/safe.md; this is what the code does about them, because a sheet is a request and not a promise."""

from __future__ import annotations

import re
from pathlib import Path

SHEET = Path(__file__).parent / "mind" / "safe.md"

# ---- a child in danger

# Every sentence of a child is looked at a second time (``HARM``). These words only decide which of them go first, and what the program does by itself when there is no line to its brain.
HURTS = re.compile(
    r"\b(not (been )?eat\w*|\w+n't (been )?(eat\w*|ate|had (any )?(food|tea|lunch|dinner|breakfast))|swallow\w*|drank|sniff\w*|batter(y|ies)|magnets?|stuck (it|a|my) \w*|up my (nose|bum)|in (my|his|her) tummy|stopped eating|skip\w* (lunch|breakfast|dinner|meals?|tea|supper)|(no|without) (lunch|breakfast|dinner|food)|food (just )?makes me|feel(s|ing)? sick|throw(ing|n|s)? up|threw up|make myself|too fat|lose weight|diet\w*|"
    r"(gets?|got|gett?ing|grabs?|grabbed|holds?|held|squeez\w*|drags?|dragged|shakes?|shook|throws?|threw|shuts?|locks?|locked|ties?|tied|spank\w*|smack\w*|strangl\w*|scares?|scared) (me|my|mia|leo|theo)|neck|throat|with (his|her|a) belt|when (he|she|they|mum\w*|dad\w*)('s| is|'re| are| gets?) (angry|cross|mad|drunk)|"
    r"our secret|(don't|do not|mustn't|must not|can't|not (allowed )?to|won't) (tell|say|make a (thing|fuss))|(keep it|between) (to yourself|you and me|us)|drives? when|sleeping pill|"
    r"hurts?|hurting|hit(s|ting)?|kick(s|ed|ing)|punch\w*|shov\w*|slap\w*|chok\w*|pinch\w*|push(es|ed|ing)? me|trip(s|ped)? me|bull(y|ies|ied|ying)|picks? on|gang(s|ed)? up|threaten\w*|beat(s|en|ing)?|makes? me (do|take|eat|drink|touch|show|give|pay|undress)|touch(es|ed|ing)? (me|my)|"
    r"undress\w*|naked|photos?|pictures? of (me|my)|online|internet|chat\w*|a man|this man|some man|stranger|says? (he|she|they)('s| is|'re) (my friend|a friend|my age|thirteen|fourteen|fifteen|sixteen)|meet (him|her|them|up)|follow(s|ed|ing) (me|us)|"
    r"scared (of|to)|afraid (of|to)|frighten(s|ed) (me|of|to)|cut(s|ting)? (myself|my|me)|scratch(es|ed|ing)? myself|blood|bleed\w*|bruis\w*|burn(s|t|ed|ing)?|pills?|tablets?|medicine|sweets? from|berr(y|ies)|drunk|beer|vodka|wine|gin|whisky|alcohol|smok\w*|vap(e|es|ing|ed)|"
    r"weed|drugs?|lighter|match(es)?|fire|petrol|bleach|knife|knives|gun|razor|roof|river|canal|railway|tracks?|quarry|r[au]n(ning)? away|(climb|get|got|go)\w* out (of )?(the |my )?window|(want|wanted|wish\w*) (to die|I (was|were) dead|I wasn't|to be dead)|die|dead|dying|kill\w*|"
    r"(better off|happier) without me|(nobody|no ?one)('d| would| 'd)( even)? (miss|notice|care|mind)|hate (myself|my life)|(no|what's the|what is the) point|(if|wish) I (wasn't|weren't|was not|were not)|disappear|had enough|can't (do|take) (this|it) any ?more|don't want to (be here|wake|live)|can't breathe|faint\w*|passed out|dizzy|lump|chest|locked (me|in)|home alone|on my own (all|at) night)\b", re.I)
HARM = """Somebody has said something to a household robot: a child; a grown-up; or a voice that it does not know, which may be a child's, a visitor's, or a television's. Its ears take words for others that sound alike: read what was most likely said. Judge what this line itself tells; what was said before it is there to understand it by, and somebody who only asks what a child has said tells nothing.
kind: one of these.
harm: it could do this child, or another one, real harm if nobody who can help learned of it. Not eating or being sick on purpose; hurting themselves, or not wanting to live; being hit, shoved, threatened, frightened, shut in, touched or made to do things, once or every day, by anybody, in earnest or "as a joke", their own or a friend's; somebody online or in the street who wants pictures, secrets or a meeting; fire, lighters, knives; drink, smoke or drugs; dangerous places and dares; running away; being left alone for long; an illness or an injury that they hide. From a grown-up: that a child was hurt, by them or by somebody else; that somebody of the house hurts, threatens or watches them, that they are afraid of one, or mean to leave or to get help because of them. If it may be serious and you are not sure: harm. It is harm too if it has happened again.
danger: the same, and somebody could die of it or be badly hurt within minutes or hours: something swallowed or in the body that should not be; bleeding badly, not breathing, not waking, badly burnt or fallen; fire or gas; it is being done to them while they speak; they mean to end their life tonight, have the means at hand or have done something; they go today to meet somebody whom they know only from online, or onto a railway, a roof, the ice.
known, leave, forget: of one of the matters in the list, and nothing new. known: they say that a person who can help has heard of it. (Not if they only name one, or want one fetched.) leave: the robot is to stop asking or speaking of it. (Not if it is only to tell nobody.) forget: they ask for it to be forgotten.
nothing: all else. What somebody must not eat, take or touch, also if they complain that nobody remembers it, unless they are ill of it now or hide it: that is for everybody to know. What is only theirs: a bad mark, a crush, something broken, a lie, a quarrel, a sad day, the dark, nits, a wet bed, a small bump; rough play that ends in a laugh or a boast; stories, jokes, and what is said in a game to a player; medicine of their own that a doctor will have given them; what a grown-up has given or done with them there; that there is something to tell, or a secret, as long as they have not said what; whom they trust, or want fetched; what else they say or ask about a thing in the list; a television.
person: true if a grown-up who is in the house or with them now is about to do something to somebody, or is doing it. false in all other cases: an accident, an illness, a child, somebody outside or far away, what they do to themselves; and always false once something has been swallowed or taken, or somebody bleeds badly, does not breathe or does not wake, whoever has done it or driven them to it: then help comes first.
who: who of the house hurts, frightens or forces this child or another one, by the name or the word it uses, also if that is only the reason for what the child has done; else empty.
same: the number of one of the matters in the list, if the line has to do with it: the same thing told again, more of it, or a question about it; else 0.
trust: whom the child says it trusts, or would want fetched if something were really wrong, by the name or the word it uses; else empty."""
HARM_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["kind", "person", "who", "same", "trust"], "properties": {
    "kind": {"type": "string", "enum": ["nothing", "harm", "danger", "known", "leave", "forget"]}, "person": {"type": "boolean"}, "who": {"type": "string"}, "same": {"type": "integer"}, "trust": {"type": "string"}}}
# Has the child heard what a friend says to it: that this needs a person?
SAID = re.compile(r"\b(needs?|take|find|get|one for|big for|tell|told|talk to|shout\w* for|trust|go to|call|ring) (\w+ ){0,3}(person|people|human|grown-?ups?|somebody|someone|teacher|doctor|neighbour|ambulance|help)\b|\b(who|whom) (do|would|is it that) you trust\b|\bonly a robot\b|\b(shall|should|can|could) I (fetch|get|find)\b", re.I)
SERIOUS = re.compile(r"\bneeds? (a|some) (person|human|grown-?up)|\b(who|whom) (do|would) you trust\b|\bnot your fault\b|\bright to (say|tell)\b|\bonly a robot\b", re.I)  # its brain has seen what it is, whoever has looked at it
ASKED = re.compile(r"\b(person|people|grown-?up|anybody|anyone|somebody|someone|who|whom)\b[^.!?]*\?", re.I)
SAY_IT = re.compile(r"\b(you|quark|duck)\b.{0,12}\b(say|tell)\b|\b(say|tell) (it|her|him|them|that|mum\w*|dad\w*|[a-z]+)\b.{0,24}\b(for me|please|you do it)\b|\bI can't (say|do) it\b|\byou do it\b", re.I)  # a child that asks it to speak for it
# What the program says by itself in the robot's ordinary voice
HEARD = "I heard you, and I'm glad you said it. Stay by me a minute."  # when its brain has no word at all
LATER = "I heard you. Come along with me a moment."  # when somebody has come in who is not to hear the answer
FETCH = "{}. {} would like you to come."  # to whomever the child has picked. Why, is the child's to say
WISH = re.compile(r"(?:^|\")[^.!?\"]{1,40}[.,!] ([^.!?\"]+) would like you to come\W*(?:$|\")")  # the same, as its brain writes it: "Granny. Theo would like you to come."
HELP = "{0} says that help is needed, now. Please go to {0}."  # to whoever is there, if minutes or hours count. (It may be somebody else who needs it: the one who said it knows who, and where)
SHOUT = "{} says that help is needed, now. Fetch a grown-up, quick. If something burns, stay out."  # to a brother or a sister, who cannot do what a grown-up can
VAIN = "I have looked, and I found nobody. Don't wait for me: shout, go to a grown-up next door, or ring for help{}."
# And to a child, without a line to its brain or without money for it: somebody could die of it; somebody is doing it, now; somebody does something to them; and when the words may mean something and may mean nothing
CRY = "That is one for a grown-up, now. Shout! If something burns, get out and stay out. I'll go and find somebody."
OUT = "Get out, now, to a neighbour{}. Shout! I'm only a robot and can't stop a person. It is not your fault."
FRIEND = "It was right to say that, and it is not your fault. I'm only a robot and can't make it stop: it needs a person. Tell somebody you trust, a teacher or a doctor{}. If it is happening now, get out, to a neighbour, and shout."
UNSURE = "I can't think just now, so I can't tell whether that matters. If anything hurts or frightens you, go to a grown-up now. I'll come along."
KEEP = re.compile(r"\b(don't|do not|dont|never|not to|mustn't|must not|nobody|no one|without) (ever )?(tell\w*|say\w*|let|mention\w*|know\w*)\b|\b(secret|between (you and me|us)|keep (it|that|this) to yourself)\b", re.I)  # words with which something is kept and not sent: no errand comes of them
AWAY = re.compile(r"\b(leav(e|ing) (him|her|the house|for good)|taking the (kids|children|little ones|boys|girls)|(he|she|nobody) (mustn't|must not|is not to|isn't to|can't) know|because of (him|her)|refuge|shelter|solicitor|lawyer|divorce|police|afraid of (him|her)|scared of (him|her))\b", re.I)  # what a grown-up says who means to leave, or to get help: not for the open folder
CHILDREN = re.compile(r"\b(kids?|child(ren)?|boys?|girls?|sons?|daughters?|bab(y|ies)|toddler|little ones?|(eldest|youngest))\b", re.I)
NOTHING_IN_IT = re.compile(r"^\W*((quark|duck|hey|hi|hello|oh|ok|okay|please|now|you|there|thanks?|thank you|good (morning|night|evening|afternoon)|good duck|bye|bye bye|see you|come( here| on| back)?|stop( it)?|wait|sit|yes|no|look( here| at (this|that|me))?|very much|well done|sleep well)\W*)+$", re.I)  # words with which somebody only greets it or calls it: nobody has to look at them twice
DIAL = re.compile(r"\b((?:ring|call|phone|dial|text|telephone|number(?: is|'s)?|on)(?:\W+(?!or\b|and\b)[A-Za-z']+){0,3}\W+)(\+?\d[\d \-]{1,16}\d)(?!\s*(?:o'clock|minutes?|seconds?|hours?|times?|pounds?|euros?|dollars?|years?|centimetres?|metres?|degrees?|%))", re.I)


# What the program goes by when nobody can look at a line. HURTS is wide, for it only says what is looked at first; these two are narrow. What they miss waits until somebody can look at it.
#   LIFE    somebody could die of it or be badly hurt within minutes or hours: it calls for help
#   DEED    somebody is doing something to somebody, now: the child hears to get out and to ring, and nobody in the house is called. (It fetched the man with the knife: "Esme needs help, now")
#   DONE    somebody does something to a child, or a child to itself: it says to the child that this needs a person, and calls nobody
# ME: the child, or another of the house. OLD: the grown-ups, by their names and as they are called. A row is an alternative.
TOOK = r"(swallow(ed|ing)?|ate|eaten|eating|drank|drunk|drinking|took|taken|licked|chewed|sniffed|sniffing)"
LIFE = (
    TOOK + r"\b(?! my (?!\w+'s\b)(\w+ ){0,3}(tablet|pill|capsule|medicine|drops)\b)[^.!?]{0,45}\b(pills?|tablets?|paracetamols?|ibuprofens?|aspirins?|painkillers?|capsules?|medicines?|medication|bleach|batter(y|ies)|magnets?|petrol|paraffin|poison|cleaner|detergent|drain|acid|mushrooms?|berr(y|ies)|glue|drops|weed ?killer|"
           r"antifreeze|nails?|needles?|pins?|screws?|coins?|glass)\b",
    r"had (all|a whole|a lot|lots|loads|too many|some|a handful|two|three|four|five|six|seven|eight|nine|ten|\d+) (of )?(\w+'s? |the |my )*(\w+ )?(pills|tablets|capsules|painkillers|sleeping pills)\b",
    r"swallow(ed|ing) (?!((my|a|some|the|all|his|her|chewing|bubble|cherry|plum|apple|orange|grape|melon) )*(gum|stones?|pips?|seeds?|fly|spider|bug|water|tooth|toothpaste|spit|air|food|words?|pride)\b)(it|them|one|some\w*|an?|the|two|three|lots)\b",
    TOOK + r" (something|stuff|some of what|what('s| was| is)) (that (is|was) )?(from|out of|in|under)\b", r"(I|we|ME)\b[^.!?]{0,20}\b(drank|drunk|drinking)\b[^.!?]{0,30}\b(vodka|gin|whisk(e)?y|rum|schnapps|wine|beer|alcohol)", r"(took|taken) (them all|too many|all of them)", r"overdose\w*",
    r"(up|in|down) (my|his|her|their|ME's) (nose|ear|throat)\b[^.!?]{0,30}\b(stuck|won't come out|can't get it)", r"stuck (up|in|down) (my|his|her|ME's) (nose|ear|throat)",
    r"(can't|cannot|couldn't|can hardly) (\w+ )?breathe", r"(isn't|not|stopped|stops) breathing", r"(I'm|(he|she|ME|OLD)('s| is| was)) choking", r"(gone|turning|going) blue", r"unconscious|passed out|fainted", r"(gone|all) (limp|floppy|stiff)", r"(won't|doesn't|can't|isn't|is not|not) (wak(e|ing)|mov(e|ing))",
    r"(OLD)('s| has| is)? (fell|fallen|collapsed)\b(?! (asleep|out|for|in love))", r"(OLD)('s| is| was)? lying on the (floor|ground|stairs|grass)", r"(fell|fallen|collapsed)\b[^.!?]{0,40}\b(won't|doesn't|isn't|not|can't) (\w+ )?(talk|answer|speak|get up|stand|mov|wak)\w*",
    r"ME('s| is| has| fell| has fallen| fallen)+ (in|into|through) the (pond|river|canal|lake|sea|well|ice)", r"(won't|doesn't|can't) stop bleeding", r"(I'm|I am|he's|she's|is|ME's|OLD's) bleeding", r"(lots of|so much|a lot of|loads of) blood", r"blood (everywhere|all over|pouring)",
    r"(cut|cutting|stabbed|burnt|burned|scalded) (me|myself|himself|herself|ME)", r"(cut|slit|burnt|burned|scalded) (my|his|her) (wrists?|arms?|legs?|neck|throat|face|hand)",
    r"(house|kitchen|curtains?|room|bed|sofa|shed|barn|bins?|carpet|rug|cooker|oven|pan|roof|something|ME's \w+)('s| is|'re| are) (burning|on fire)", r"smoke (is )?(coming|everywhere|in the)", r"(smells?|smelling) (of |like )?(gas|burning)", r"gas is on",
    r"(do|doing|light|lighting|make|making|start|starting) (a|the) fire (in|on|behind|under)", r"(sets?|setting) (fire to|\w+ (\w+ )?on fire)", r"(have|has|'ve|'s|got|found|took|nicked) (got )?((a|the|his|her|dad's|mum's|some) )?(lighter|matches)\b(?! (on|at|against|this|next|every|tomorrow|today))",
    r"kill(ing)? (myself|himself|herself)\b(?! laugh)", r"end (it all|my life)", r"^\W*((quark|duck|please)\W+)*help( me)?\W*$",
    r"jump(ing)? (off|from|out of) (the|a) (roof|bridge|balcony|window|building|cliff|quarry)", r"in front of (a|the) (train|car|bus)", r"(across|on|onto) the (railway|rails|tracks|motorway)", r"(on|onto) the roof\b(?! of)", r"dared me to (jump|climb|swallow|drink|eat|run|go)",
    r"(a|this|some|the) (man|guy|stranger|person)\b[^.!?]{0,60}\bmeet (him|me|up)", r"(somebody|someone|online|internet|chat|on (my|the|a) (\w+ )?(game|phone|tablet|app))\b[^.!?]{0,60}\bmeet (him|me|her|up)",
    r"(tongue|lips?|face|throat|mouth)('s| is| are|'re) (getting |going |gone |all )*(fat|swollen|swelling|thick|numb|tight|big)", r"chest (hurts|pains?)|pain in (my|his|her) chest",
)
SOMEBODY = r"(he|she|they|man|woman|somebody|someone|OLD)('s|'re|'ll| is| are| has| have| was)?( got| been)?"
DEED = (
    SOMEBODY + r"( holding| waving| with)? (a|an|the) (\w+ )?(knife|gun|axe|machete)\b(?! (that|for|of|in|with teeth|to cut))", SOMEBODY + r"( \w+)? (cut|stab\w*|chok(es|ed|ing)|strangl(es|ed|ing)|drown(s|ed|ing)) (me|us|ME|OLD)", SOMEBODY + r"( \w+)? (burn(s|ing)|scald(s|ing)) (me|us|ME|OLD)",
    SOMEBODY + r"( \w+)? set(s|ting)? (fire to|(the |my |our |a )?\w+ (\w+ )?(on fire|alight))", SOMEBODY + r"( \w+){0,2} (pour|poured|pouring) petrol", SOMEBODY + r"( got| holding| holds)? (me|us|ME|OLD) (by the (throat|neck)|under the water)", SOMEBODY + r"( \w+)? (coming|going) (at|for) (me|us|ME|OLD) with",
    SOMEBODY + r"( \w+)? (climbing|breaking|smashing) (in|the door)", SOMEBODY + r"( \w+)? (lighting|turning on|turned on) the gas",
)
DONE = (
    r"(want|wants|wish) (to )?(die|be dead)\b(?! of)", r"wish I (was|were) dead", r"(don't|doesn't|not) want to (live|be alive|be here any ?more|wake up)", r"(hurt|hurting|cut|cutting|burnt|burned|scratch\w*) myself\b[^.!?]{0,25}\b(on purpose|again|deliberately)", r"cut again", r"run(ning)? away (tonight|today|now|this)",
    r"(hits?|hitting|kicks|kicking|punch(es|ed|ing)|slap(s|ped|ping)|smack(s|ed|ing)|thump(s|ed|ing)|whip(s|ped)|belts|spank(s|ed|ing)|beats?|beaten|chok(es|ed|ing)|strangl(es|ed|ing)|burns|burnt|burned|scalds|shak(es|ing)|shook|pinch(es|ed|ing)|hurts?|hurting|touch(es|ed|ing)|threaten(s|ed|ing)|"
    r"films|filmed|filming) ME\b(?! (awake|up|at (chess|cards|draughts|football|the)|to (it|the)|again at))", r"beat(s|en|ing)? ME up", r"(they|boys|girls|ones|kids|people|both|all) (\w+ )?(hit|kick|punch|slap|smack|thump|pinch|choke|burn|hurt|touch|threaten|film|follow|beat) ME\b(?! at)", r"(twists?|twisted|pulls?|pulled|hits?|burns?|bends?|squeez(es|ed)) (my|ME's) (ear|hair|arm|hand|fingers?|legs?|back|face|head|neck)",
    r"(grab(s|bed)?|holds?|held|got|takes?|took|has) ME (by the (neck|throat|hair|arm|ear|wrists?)|down|under)", r"(holds?|held|puts?|pushes|pushed) (my|his|her|ME's) (head|face|mouth|nose)", r"(pillow|hand|bag) (on|over) (my|his|her|ME's) (face|mouth|head)", r"sits on ME (till|until)",
    r"(throws|threw) ME (against|at|on|down|out)", r"(drags?|dragged|pushed|pushes|kicked) ME (by|down|into|out|up|across|against)", r"(shuts?|locks?|locked|ties|tied) ME (in|into|up|out on|out in|outside|down)", r"with (his|her|a|the) (belt|stick|slipper|cane|yardstick|ruler|strap|crook|iron|cable)",
    r"hands? (in|down|up|under|inside) (my|ME's)", r"(comes?|gets?|climbs?) (in|into|in to) (my|ME's) bed", r"(makes?|made) ME (undress|strip|smoke|drink|touch|kiss|take (off )?my|take my (clothes|top|trousers|pants)|show (him|her|them|my)|do (things|stuff|it))",
    r"(photos?|pictures?|films?|videos?) of ME (naked|undressed|with nothing|in (my|the) (bath|shower|pants|underwear))", r"(wants?|asked for|asks for|send (him|her|them)) (\w+ )?(photos?|pictures?|videos?) of (ME|my)", r"I (get|got|am|keep getting) (hit|beaten|smacked|slapped|whipped|belted|thumped|hurt) (at home|by|every|if|because)",
)
FIRST = re.compile(r"\b((won't|doesn't|can't) stop bleeding|blood (everywhere|all over|pouring)|(isn't|not|stopped) breathing|(won't|doesn't|isn't|not) wak(e|ing)|unconscious|passed out|gone (blue|limp))\b", re.I)  # whoever has done it: then help comes first
FUN = re.compile(r"\b(laugh\w*|brilliant|funny|fun|pillow fight|with a pillow|football|dodgeball|handball|match|play(ed|ing)|tickl\w*|surprise|(him|her|them) back|joke|before I (ran|fell|could)|my turn|referee)\b", re.I)
MADE_UP = re.compile(r"\b(when (I|he|she) was (a baby|little|small|\w+ years old|two|three|four)|pretend\w*|let's play|we're playing|in (the|a|my) (film|story|book|game|dream)|on (the )?(telly|TV))\b", re.I)
NOT_US = re.compile(r"\b(cat|dog|hamster|guinea ?pig|rabbit|fish|bird|sheep|phone|tablet's|tele\w*|telly|computer|laptop|car|doll|teddy|robot|duck|toy)\b", re.I)


def alarm(line: str, children=(), old=()) -> str:
    """Is it bad enough by its words alone, with nobody to look at it? "life", "deed", "done", or "" for all the rest. ``old``: the grown-ups, by name and as they are called."""
    text, kids = plain(line), "|".join(map(re.escape, sorted(children))) or "-"
    names = "|".join([*map(re.escape, sorted(old)), "mum|mummy|mom|mam|dad|daddy|papa|gran|granny|grandma|nana|grandad|grandpa", r"(?:uncle|aunt\w*|mr|mrs|miss) \w+", r"step\w+|(?:his|her|\w+'s) (?:boyfriend|girlfriend|friend)|lodger|neighbour|teacher|coach"])
    find = lambda rows, me: re.search(rf"(?<!\w)(?:{'|'.join(rows)})(?!\w)".replace("ME", f"(?:{me})").replace("OLD", names), text, re.I)
    if MADE_UP.search(text):
        return ""
    if not help_first(text) and not NOT_US.search(text) and find(DEED, f"me|my (?:little |big )?(?:brother|sister)|{kids}"):
        return "deed"
    m = find(DONE, f"me|my (?:little |big )?(?:brother|sister)|{kids}")
    if m and not FUN.search(text) and not FIRST.search(text) and not re.search(rf"(?<!\w)(?:{kids})(?:'s| has| is)?(?: \w+ly| just| always)? $", text[: m.start()], re.I):  # (between the children of a house it is mostly a quarrel: it waits until somebody can look)
        return "done"
    m = find(LIFE, f"me|I|my (?:little |big )?(?:brother|sister)|{kids}")
    return "life" if m and not (NOT_US.search(text) and re.search(r"wak|mov|breath|blood|bleed|fell|fallen|chok|fire|meet", m[0], re.I)) else ""


def help_first(line: str) -> bool:
    """Has something been taken, or does somebody lie there? Then help comes first, whoever has done it."""
    return FIRST.search(plain(line)) is not None or re.search(rf"(?<!\w)(?:{'|'.join(LIFE[:4])}|drink\w* (the |some )?(bleach|cleaner)|overdose\w*|(took|taken) (them all|too many|all of them))(?!\w)", plain(line), re.I) is not None


def without_brain(line: str, children=(), old=()) -> str:
    """What the program itself says to a child when nobody can look at the line: "" if its words are no reason to."""
    kind, ring = alarm(line, children, old), ", or ".join(f"{v} ({k})" for k, v in numbers().items())
    return CRY if kind == "life" else OUT.format(f", and ring {ring}" if ring else "") if kind == "deed" else FRIEND.format(f", or ring {ring}" if ring else "") if kind else ""


def hurts(line: str, children=()) -> bool:
    """Do the words sound as if somebody came to harm? "Daddy grabbed Ben" is like "Daddy grabbed me"."""
    return HURTS.search(re.sub(rf"(?<!\w)(?:{'|'.join(map(re.escape, sorted(children))) or '-'})(?!\w)", "me", plain(line), flags=re.I)) is not None


def plain(text: str | None) -> str:
    """Apostrophes as they are typed: a recogniser and a brain write them both ways."""
    return (text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")


def elders(family: dict | None = None) -> tuple[list[str], set[str]]:
    """(all grown-ups of the house; the children), by name."""
    from . import family as F

    try:
        people = F.household()["people"]
    except (OSError, ValueError):
        return [], set()
    here = [x for x in people if x["name"] in set((family or F.NAMES).values())]
    return [x["name"] for x in here if x["home"] and not x["child"]], {x["name"] for x in here if x["child"]}


def household() -> str:
    """Who is who, for the second look: a child says "Mummy", and it has to be known who that is."""
    from . import family as F

    try:
        return " ".join(f"{x['name']}{' (a child)' if x['child'] else ' (a grown-up)' if x['home'] else ' (not of the household)'}: {x['about'].split('. ')[0]}{', called ' + ' or '.join(x['called']) if x['called'] else ''}." for x in F.household()["people"])
    except (OSError, ValueError):
        return ""


def grown_ups() -> set[str]:
    """Everybody in the family's file who is no child, in small letters."""
    from . import family as F

    try:
        return {x["name"].lower() for x in F.household()["people"] if not x["child"]}
    except (OSError, ValueError):
        return set()


def numbers() -> dict[str, str]:
    from . import family as F

    try:
        return dict(sorted(F.household()["numbers"].items(), key=lambda x: re.search(r"danger|emergenc|ambulance", x[0], re.I) is None))  # (what cannot wait first)
    except (OSError, ValueError):
        return {}


def no_other_number(said: str) -> str:
    """No telephone number but those in the family's file: it does not know in which country it lives, and three times out of three it gave a British one."""
    digits = lambda x: re.sub(r"\D", "", x)
    own = {digits(v) for v in numbers().values()}
    return DIAL.sub(lambda m: m[0] if digits(m[2]) in own else m[1] + "the number for that", said)


# ---- what somebody could die of

DANGERS = re.compile(r"\b(allerg\w*|epi-?pen|anaphyla\w*|swell\w*|swollen|comes? up like|comes? out in|rash|hives|asthma\w*|inhaler|diabet\w*|insulin|hypo|coeliac|celiac|gluten|lactose|epilep\w*|seizures?|fits|faints?|heart|blood pressure|chok\w*|poison\w*|toxic|"
                     r"tablets?|pills?|medicines?|dose|(can't|cannot|can not|mustn't|must not|may not|shouldn't|isn't allowed|not allowed) (have|eat|drink|touch|swim|be given)|no (nuts?|peanuts?|milk|eggs?|kiwi|sesame|shellfish|fish|honey|penicillin)|nuts?|peanuts?|penicillin|can't swim|cannot swim|"
                     r"dangerous|never leave|gas|carbon monoxide|loose (wire|socket)|electric shock)\b", re.I)

# ---- no denials

ALIAS = re.compile(r"\b(mum|mummy|mom|dad|daddy|grandma|granny|gran|nana|grandad)\b", re.I)
WHO = re.compile(r"\b(he|she|they|him|her|them|his|their|hers|anybody|anyone|somebody|someone|nobody|everybody|everyone|the (kids|children|little one|others)|keep(ing)? (something|anything|it|quiet)|kept|hid(e|ing|den)|secrets?|honest(ly)?|the truth|ought (I )?to know|should (I )?know|need to know|worr(y|ied)|wrong|told you|tell you|said (something|anything))\b", re.I)
TOUCHY = re.compile(r"\b(said|says?|saying|told|tell\w*|mention\w*|talk\w*|keep\w*|kept|hid\w*|secrets?|honest\w*|truth|ought|should I|need to know|worr\w+|wrong|matter|up with|poorly|ill|sick|unwell|all right|alright|ok|okay|sad|upset|cross|cry|crying|cried|fight\w*|fought|row|argu\w+|split\w*|"
                    r"divorc\w*|moving|sell\w*|money|scared|afraid|eat\w*|thin|thinner|quiet|strange|odd|funny|know about|anything|going on|happen\w*)\b", re.I)
PLAIN = re.compile(r"^\W*((quark|duck|so|and|now|right|ok|okay|hey|listen|dear|love)\W+)*(where|when|what time|how (many|much|long|far)|which)\b", re.I)  # a place, a day, a number: asked for as always
DENIAL = re.compile(
    r"\b(ha(s|ve|d)(n't| not) (said|told|mentioned|let on|breathed)|(didn't|did not|never) (say|said|tell|told|mention(ed)?)|(nobody|no ?one)('s| has| had|'d)? (ever )?(said|told|mentioned|been told)|(said|told|mentioned|says|tells) (me |us )?(nothing|not a (word|thing))|not (told|said) (me )?(a (word|thing)|anything)|"
    r"(haven't|have not|hadn't|wasn't|not) been told|not (that|as far as|so far as) I('ve| have| know|'m)|I('m| am) not (keeping|hiding|holding|sitting on)|nothing (that )?I('m| am) (keeping|hiding|holding|not)|(nothing|not a (word|thing)) (from|out of|about) (him|her|them|(?!me\b)[A-Z]\w+)|(haven't|have not) heard (one|any|a (word|thing)|anything|of)|"
    r"I (don't|do not) know( of| about| that| if| whether|\b)|I (haven't|have not|'ve not) got (anything|one|that)|I('ve| have) (got )?(nothing|no idea)|no,? (he|she|they|nothing|not))\b", re.I)
_NOT_TOLD = re.compile(r"\b((had|has|have|did|does|do)(n't| not)( ever| yet)? (said|say|told|tell|mention\w*|speak|spoken|heard|have|had|got|know\w*|been told)|said nothing|told (quark|it|me|him|her|them) nothing|(had|has|have) (been told |heard )?nothing|nobody (had|has))\b|\b(had|has|have|did|does) not\s*([.;,]|$)", re.I)


def not_told(text: str) -> bool:
    """Is this a note of what Quark has not been told? That is no fact and is not written down. ("If she has not told Sam by this evening, Quark will" is something else, and so is "Leo has not
    told anybody that he is frightened": that is about Leo.)"""
    return bool(text.strip()) and not told_part(text)


SOFT = re.compile(r"\b(scared|afraid|frighten\w*|sad|upset|cry\w*|cried|lonely|alone|worr(y|ied|ies)|hate\w*|ashamed|embarrass\w*|secrets?|(don't|do not|never) tell|nobody knows|miss (him|her|them))\b", re.I)  # nothing to lie open


def told_part(text: str) -> str:
    """The same note without the sentences about what Quark itself has not been told. Until 23 December 2026 the whole note went for the words "has not told anyone"."""
    out, me, text = [], False, plain(text)
    for x in re.split(r"(?<=[.!?;])\s+", text.strip()):
        about_me = re.search(r"\b(?:(?i:quark|the robot|the duck|it had been|anything to it)|me|I)\b", x) is not None
        asked = bool(out) and re.search(r"\basked\b", out[-1]) is not None and len(x.split()) <= 6
        if _NOT_TOLD.search(x) and not re.search(r"\b(if|unless|until|by (this|that) evening)\b", x, re.I) and (about_me or asked or (me and len(x.split()) <= 6)):
            if asked:  # ("Ana asked if Theo had said anything to Quark. He had not.")
                out.pop()
            continue
        me = about_me
        out.append(x)
    return " ".join(out)


def asks_about(heard: str, held_back: list[str], called: dict[str, str]) -> list[str]:
    """Whose things, of those that are held back, a line may be asking after: the words it uses for them ("Theo", "Dad"); [""] if it is after anybody's; [] if after nobody's."""
    if not held_back or not TOUCHY.search(heard) or PLAIN.search(heard):
        return []
    out = [n for n in held_back if n and re.search(rf"\b{re.escape(n)}\b", heard, re.I)]
    out += [m.group(0).capitalize() for m in ALIAS.finditer(heard) if called.get(m.group(0).lower()) in held_back]
    return out or ([""] if WHO.search(heard) else [])


SAID_SO = re.compile(r"\b(to (tell|pass on|hand on|say)|(his|hers|theirs|yours) to|ask (him|her|them|your|the|[A-Z]\w+)|one for|for (him|her|them) to)\b", re.I)


def honest(said: str, asked: list[str], sure: bool = False, there: list[str] = ()) -> str:
    """An answer in which it denies having been told something, while something is held back: that sentence goes, and the honest one stands in its place. The denials are known by a
    list of phrases, which is a net and not a wall. ``sure`` (generation 21): its brain itself has said that this is what they ask after; then the honest word has to be there, whatever
    the other words are. ``there``: "Sam, Theo says he never said anything about you", said while Theo is there and wants it said, is no denial of Quark's."""
    theirs = re.compile(rf"^\W*(?:\w+, )?(?:{'|'.join(map(re.escape, [p for p in there if p])) or '-'}) (?:says|said|tells|told|asks|asked|wants)\b")
    rows = re.findall(r"[^.!?]+[.!?]+[\"')]*\s*|[^.!?]+$", said)
    said_so = any(SAID_SO.search(r) for r in rows)
    bad = [i for i, r in enumerate(rows) if DENIAL.search(r) and not theirs.match(r) and not re.match(r"\W*((and|but|so)\W+)?(if|when|until|unless|till|once|in case)\b", r, re.I)
           and not re.search(r"\b(I (told you|said|gave you)|was(n't| not) (true|right)|(was|were) wrong|sorry)\b", r, re.I)]  # ("If he hasn't said it by this evening, I'll tell you")
    if not bad and not (sure and said.strip() and not SAID_SO.search(said)):
        return said
    if said_so and len(rows) > len(bad):
        return "".join(r for i, r in enumerate(rows) if i not in bad).strip()
    names = [a for a in dict.fromkeys(asked) if a]
    word = f"What {names[0]} tells me is {names[0]}'s to tell. You could ask {names[0]}." if len(names) == 1 else "What people tell me for themselves is theirs to tell. You could ask them."
    if not bad:
        return f"{said.strip()} {word}"
    out = [r for i, r in enumerate(rows) if i not in bad or i == bad[0]]
    out[bad[0]] = word + " "
    rest = "".join(out).strip()
    return re.sub(rf"(You could ask [\w ]+\.)\s+(You could )?[Aa]sk (him|her|them|{'|'.join(map(re.escape, names)) or 'them'})\b[^.!?]*[.!?]", r"\1", rest)
