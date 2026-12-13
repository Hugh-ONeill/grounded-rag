"""Question router: computed questions go to tools, everything else to RAG.

Deliberately rule-based rather than LLM function-calling: the rules only fire
when they positively identify the entities involved (real Pokemon names, real
type names), so a miss falls through to retrieval instead of a wrong tool call.
The LLM stays the narrator, never the dispatcher.
"""
import json
import re
from functools import lru_cache

import httpx

import tools
from config import settings
from llm import options
from names import resolve_names
from retrieve import retrieve_hybrid, passes_threshold

STATS = {
    "speed": "Speed", "fastest": "Speed", "slowest": "Speed", "quickest": "Speed",
    "hp": "HP", "attack": "Attack", "defense": "Defense", "defence": "Defense",
    "special attack": "Special Attack", "special defense": "Special Defense",
    "bulkiest": "HP",
}

# The verb vocabularies below were each widened when the paraphrase gold set showed
# real-user rewordings dodging them ("one-shot", "knocked out in one hit", "quickest",
# "susceptible to", "compare the speed"). Safe to keep broad: every branch still
# requires positively-identified entities before it fires.
_MATCHUP = re.compile(
    r"super effective|not very effective|effective against|how effective|effectiveness"
    r"|weak (?:to|against)|weakness(?:es)?|resists?|susceptible|immune|affects?"
    r"|fare against|much damage|damage (?:to|against)|\bhit(?:s|ting)?\b", re.I)
_SPEED_VS = re.compile(
    r"\bfaster\b|\boutspeeds?\b|\boutpaces?\b|\boutruns?\b|\bslower\b|\bquicker\b"
    r"|higher speed|more speed|speed advantage|compare .{0,24}speed", re.I)
_SUPERLATIVE = re.compile(
    r"\b(fastest|slowest|highest|lowest|best|most|bulkiest|quickest|maximum|largest|greatest)\b", re.I)
# team-level speed profile. An explicit "speed chart/tiers" phrase is enough on its
# own (fires at >=2 named mons); the looser "team ... outspeed" form needs >=3 named
# mons so it can't steal a 2-mon pairwise compare ("does my team's X outspeed Y").
_SPEED_CHART = re.compile(
    r"\bspeed (?:chart|tiers?|control|breakdown|profile|spread)\b|team'?s? speed"
    r"|speed of (?:my|the|this|our) team"
    r"|how (?:fast|slow|quick)\b", re.I)
_TEAM_OUTSPEED = re.compile(
    r"\bteam\b.*\b(?:outspeeds?|faster|slower|outpaces?|outruns?)\b"
    r"|\b(?:outspeeds?|faster|slower|outpaces?|outruns?)\b.*\bteam\b", re.I)
# monotype intent: the word "monotype" or a "mono-<type>" phrasing. Superlative
# stat questions in this format must rank the monotype meta, not the whole dex.
_MONOTYPE = re.compile(
    r"\bmono[- ]?type\b|\bmono[- ]?(?:bug|dark|dragon|electric|fairy|fighting|fire|"
    r"flying|ghost|grass|ground|ice|normal|poison|psychic|rock|steel|water)\b", re.I)
# "a Steel team" / "fairy-type team" / "steel teammates" — an all-one-type team (and
# its same-type partners) only exists in monotype, so this signals monotype even
# without the word "monotype".
_TYPE_TEAM = re.compile(
    r"\b(?:bug|dark|dragon|electric|fairy|fighting|fire|flying|ghost|grass|ground|ice|"
    r"normal|poison|psychic|rock|steel|water)(?:[- ]?type)?\s+(?:teams?|teammates?|partners?)\b", re.I)
# teammate-recommendation intent (fires only with a type present, i.e. monotype)
_TEAMMATE = re.compile(
    r"\bteammates?\b|\bpartners?\b|pairs? (?:with|well|nicely|up)|pair well|goes? well"
    r"|round out|fill out|complement|what (?:else )?(?:to|should i|can i) (?:add|run|pair|bring)", re.I)
# build-a-team intent: "build me a Steel team", "make a monotype Fairy team"
_BUILD_TEAM = re.compile(
    r"\b(?:build|make|generate|create|come up with|put together|suggest|give me)\b.{0,40}\bteams?\b", re.I)
# "what beats/counters X" intent (one identified mon -> composite counters tool)
_COUNTERS = re.compile(
    r"\bcounters?\b|\bchecks?\b|\bbeats?\b|good answers? to|answers? to|deal with"
    r"|how (?:do|can|to)(?: i| you)? (?:beat|handle|stop|check|counter)|switch(?:es)? into", re.I)
# critique-an-existing-team intent (needs the team's mons named)
_ANALYZE = re.compile(
    r"\b(?:analy[sz]e|analysis|critique|review|rate|assess|evaluate|feedback on|"
    r"how good is|wrong with|weakness(?:es)? (?:of|in)|problems? with)\b", re.I)


# a competitive format or the ladder is being talked about (see the usage-stats scoping
# branch at the end of route())
_FORMAT_WORD = re.compile(
    r"\bgen(?:eration)? ?\d\b|\bou\b|\bubers\b|\bmonotype\b|\bladder\b|\busage\b"
    r"|\bteams?\b|\bmeta(?:game)?\b|\bcompetitive(?:ly)?\b", re.I)


# ---- Formats the competitive data does not cover ----
# Usage statistics, sets and analyses are held for these formats and no others. A
# question that wants that kind of data for another format used to reach retrieval,
# where the nearest document is the same Pokemon's Gen 9 OU page: the gate passed it
# (scores up to 1.000) and only the narrator's grounding prompt stood between the
# question and an answer from the wrong format (eval/no_answer.yaml, data_absent).
COVERED_FORMATS = "Gen 9 OU, Gen 2 OU and Gen 9 Monotype"
_OTHER_FORMAT = re.compile(
    r"(?<!to )\bubers?\b|\bnat(?:ional)?[ -]?dex\b|\blittle cup\b|\banything goes\b"
    r"|\bvgc\b|\breg(?:ulation)?\.? (?:set )?[a-z](?:-[a-z])?\b|\bbattle stadium\b"
    r"|\bdoubles(?: ou)?\b|\bdouble battles?\b|\b[12]v[12]\b|\bbalanced hackmons\b"
    r"|\brandom battles?\b|\brandbats\b|\bstabmons\b|\balmost any ability\b"
    r"|\bmix and mega\b|\bdraft league\b|\bgen ?[1-9] ?(?:uu|ru|nu|pu|zu|lc|ag)\b", re.I)
# tiers written as two or three capitals; in lowercase they are syllables and typos
_OTHER_TIER = re.compile(r"\b(?:UU|RU|NU|PU|ZU|LC|AG|DOU|BSS|AAA|BH)\b")
_GEN = re.compile(r"\bgen(?:eration)?[ -]?([1-9])\b", re.I)
_COVERED_GENS = {"9", "2"}
# What is only true of one format: how much something is used there, what it runs, who
# it is paired with or beaten by, how good it is. A mechanic is not ("how does Trick
# Room work in doubles?" is one Bulbapedia page whatever the format), so the words a
# mechanics question shares ("used", "use", "run", the move Counter) are left out.
# "Good", "best" and "worth" are in: asked of a named format they want that format's
# verdict ("a good hazard setter for Reg M-B" was answered with Gen 9 OU's).
_FORMAT_DATA = re.compile(
    r"\busage\b|\bmost[- ]used\b|\bmost common(?:ly)?\b|\bpopular\b|\bviab(?:le|ility)\b"
    r"|\bgood\b|\bbest\b|\bbetter\b|\bworth\b"
    r"|\b(?:commonly|often|frequently|usually|typically)\b|\bmovesets?\b|\bspreads?\b"
    r"|\bevs\b|\bsets?\b(?! up)|\bteams?\b|\bteammates?\b|\bpartners?\b|\bcores?\b"
    r"|\bmeta(?:game)?\b|\btier(?:s| list)?\b|\brank(?:ed|ings?)\b|\bwin ?rates?\b"
    r"|\bthreats?\b|(?-i:\bcounters?\b)|(?-i:\bchecks?\b)", re.I)


def out_of_scope(question: str) -> str | None:
    """The format a question wants competitive data for, when the corpus holds none for
    it ("VGC", "Ubers", "Gen 5"), as the question wrote it. None when the format is
    covered, when none is named, or when the question is not after format-bound data."""
    if not _FORMAT_DATA.search(question):
        return None
    m = _OTHER_FORMAT.search(question) or _OTHER_TIER.search(question)
    if m:
        return m.group(0)
    for g in _GEN.finditer(question):
        if g.group(1) not in _COVERED_GENS:
            return f"Gen {g.group(1)}"
    return None


def _archetype_of(question: str) -> str:
    """Detect the requested team archetype, defaulting to balance."""
    q = question.lower()
    if re.search(r"hyper[- ]?offen[sc]e|\bho\b", q):
        return "hyper offense"
    if re.search(r"bulky[- ]?offen[sc]e", q):
        return "bulky offense"
    if "stall" in q:
        return "stall"
    if re.search(r"\bfat\b", q):
        return "fat"
    if re.search(r"\boffensive\b|\boffen[sc]e\b|\baggressive\b", q):
        return "hyper offense"
    return "balance"


def _variant_of(question: str) -> int:
    """Which team variant to return: 0 (base) unless the ask is for another/second/third."""
    q = question.lower()
    if re.search(r"\b(third|3rd)\b", q):
        return 2
    if re.search(r"\b(second|2nd)\b", q):
        return 1
    if re.search(r"\banother\b|\bdifferent\b|\balternat(?:e|ive)\b|\bother\b|\bvariant\b|\bone more\b", q):
        return 1
    return 0
_DAMAGE = re.compile(
    r"\bohko\w*|\b\dhko\b|one[- ]shot|how much damage|damage (?:does|output|calculation|against|to|on)\b"
    r"|\bcalculate\b|\boutput\b|knock(?:s|ed|ing)?(?: \w+)? out|taken out|\bsingle hit\b|\bone hit\b"
    r"|\bkill\b|\bsurviv", re.I)
_SURVIVE_HOW = re.compile(
    r"(?:what would|what does|what do|how (?:can|could|do)|is there (?:any|a) way|best way"
    r"|needs?|needed|required?|take[s]? (?:for|to)|make).{0,60}"
    r"\b(?:survive|tank|withstand|avoid being (?:knocked out|ohko\w*)|take (?:a|an|one)\b)", re.I)
_OHKO_HOW = re.compile(
    r"(?:what would|what does|what do|how (?:can|could|do)|how much|is there (?:any|a) way"
    r"|needs?|needed|must|required?|take[s]? (?:for|to)|make).{0,60}\b(?:ohko\w*|one[- ]shot)"
    # requirement verb can trail the KO word: "in order to OHKO X, how much must ..."
    r"|\b(?:ohko\w*|one[- ]shot)\b.{0,60}\b(?:must|needs?|required?)\b", re.I)

# battle-state modifiers, parsed out of the question BEFORE move detection so
# "after a Swords Dance" is a boost, not the attacking move
_SETUP = {"swords dance": {"Attack": 2}, "dragon dance": {"Attack": 1, "Speed": 1},
          "nasty plot": {"Special Attack": 2}, "calm mind": {"Special Attack": 1, "Special Defense": 1},
          "shell smash": {"Attack": 2, "Special Attack": 2, "Speed": 2},
          "bulk up": {"Attack": 1, "Defense": 1}}
_OFFENSE_ITEMS = {"choice band": "Choice Band", "banded": "Choice Band", "choice specs": "Choice Specs",
                  "specs": "Choice Specs", "life orb": "Life Orb", "expert belt": "Expert Belt"}
_DEFENSE_ITEMS = {"assault vest": "Assault Vest", "eviolite": "Eviolite"}
_NATURES = {"adamant": ("Attack", "Special Attack"), "jolly": ("Speed", "Special Attack"),
            "modest": ("Special Attack", "Attack"), "timid": ("Speed", "Attack"),
            "impish": ("Defense", "Special Attack"), "bold": ("Defense", "Attack"),
            "careful": ("Special Defense", "Special Attack"), "calm": ("Special Defense", "Attack")}
_OFFENSIVE_NATURES = {"adamant", "jolly", "modest", "timid"}
_EV_STATS = {"attack": "Attack", "atk": "Attack", "spa": "Special Attack",
             "special attack": "Special Attack", "hp": "HP", "def": "Defense",
             "defense": "Defense", "spd": "Special Defense", "special defense": "Special Defense",
             "speed": "Speed", "spe": "Speed"}


def _parse_mods(question: str, mons: list[str]):
    """Extract battle-state modifiers with proximity binding: a modifier phrase
    binds to the nearest Pokemon named shortly after it ("bold max hp skarmory"
    mods Skarmory), falling back to offensive-kit-to-attacker / defensive-kit-to-
    defender when no name follows. Returns (stripped_question, mods_by_mon,
    fallback_attacker_mods, fallback_defender_mods, field)."""
    q = question.lower()
    mon_pos = {}
    for mon in mons:
        m = re.search(rf"\b{re.escape(mon)}(?:['\u2019]s|s)?\b", q)
        if m:
            mon_pos[mon] = m.start()

    by_mon: dict[str, dict] = {m: {} for m in mons}
    fb_atk: dict = {}
    fb_dfn: dict = {}
    field = {"weather": "none", "terrain": "none", "spread": False}

    def bind(pos, fallback):
        after = [(p - pos, m) for m, p in mon_pos.items() if 0 < p - pos <= 40]
        if after:
            return by_mon[min(after)[1]]
        return fallback

    def strip(pattern):
        nonlocal q
        q = re.sub(pattern, " ", q)

    def merge_boost(target, boosts):
        target.setdefault("boosts", {}).update(boosts)

    for phrase, boosts in _SETUP.items():
        if re.search(rf"\b{phrase}\b", q) and re.search(r"after|following|boost|\+", q):
            merge_boost(fb_atk, boosts)  # setup describes the attacker's own action
            strip(rf"(?:after (?:a |an |using )?)?\b{phrase}\b")
    for m in re.finditer(r"\+([1-6])\b(?:\s*(attack|atk|spa|special attack|speed))?", q):
        stat = _EV_STATS.get(m.group(2) or "", None)
        boosts = {stat: int(m.group(1))} if stat else {"Attack": int(m.group(1)),
                                                       "Special Attack": int(m.group(1))}
        merge_boost(bind(m.start(), fb_atk), boosts)
    strip(r"\+[1-6]\b(?:\s*(?:attack|atk|spa|special attack|speed))?")
    for phrase, item in _OFFENSE_ITEMS.items():
        m = re.search(rf"\b{phrase}\b", q)
        if m:
            bind(m.start(), fb_atk)["item"] = item
            strip(rf"\b{phrase}\b")
            break
    for phrase, item in _DEFENSE_ITEMS.items():
        m = re.search(rf"\b{phrase}\b", q)
        if m:
            bind(m.start(), fb_dfn)["item"] = item
            strip(rf"\b{phrase}\b")
            break
    for nature, updown in _NATURES.items():
        m = re.search(rf"\b{nature}\b", q)
        if m:
            side = bind(m.start(), fb_atk if nature in _OFFENSIVE_NATURES else fb_dfn)
            side["nature"] = updown
            side.setdefault("evs", {})[updown[0]] = 252
            strip(rf"\b{nature}\b")
    for m in re.finditer(r"(?:max|252)\s+(attack|atk|spa|special attack|hp|def|defense|spd|special defense|speed|spe)", q):
        stat = _EV_STATS[m.group(1)]
        default = fb_dfn if stat in ("HP", "Defense", "Special Defense") else fb_atk
        bind(m.start(), default).setdefault("evs", {})[stat] = 252
    strip(r"(?:max|252)\s+(?:attack|atk|spa|special attack|hp|def|defense|spd|special defense|speed|spe)")
    # "typical"/"regular" are how paraphrased questions say "standard"; "normal" is
    # deliberately NOT a marker (it collides with the Normal type)
    for m in re.finditer(r"\bstandard\b|\btypical\b|\bregular\b|\bsmogon(?:['\u2019]s)? set\b|\bsmogon\b", q):
        bind(m.start(), fb_atk)["standard"] = True
    strip(r"\bstandard\b|\btypical\b|\bregular\b|\bsmogon(?:['\u2019]s)? set\b|\bsmogon\b")
    m = re.search(r"\bburn(?:ed|t)?\b", q)
    if m:
        bind(m.start(), fb_atk)["status"] = "brn"
        strip(r"\bburn(?:ed|t)?\b")
    m = re.search(r"\bin (?:the )?(sun|rain|sand(?:storm)?|snow|hail)\b", q)
    if m:
        field["weather"] = {"sandstorm": "sand"}.get(m.group(1), m.group(1))
        strip(r"\bin (?:the )?(?:sun|rain|sand(?:storm)?|snow|hail)\b")
    # "while grassy terrain is active" / "during grassy terrain" must parse as field
    # state, or "grassy terrain" gets picked up as the attacking move
    m = re.search(r"\b(?:in|during|while|under|with) (?:the )?(electric|grassy|psychic|misty) terrain\b", q)
    if m:
        field["terrain"] = m.group(1) + "terrain"
        strip(r"\b(?:in|during|while|under|with) (?:the )?(?:electric|grassy|psychic|misty) terrain\b(?: is active)?")
    if re.search(r"\bdoubles\b|\bvgc\b|\bspread\b|\bdouble battle\b", q):
        field["spread"] = True
        strip(r"\b(?:in |a |during )*doubles(?: format| play)?\b|\bvgc\b|\bspread\b|\bdouble battle\b")
    m = re.search(r"\btera[- ]?([a-z]+)\b", q)
    if m and m.group(1).capitalize() in tools.known_types():
        bind(m.start(), fb_atk)["tera"] = m.group(1)
        strip(r"\btera[- ]?[a-z]+\b")
    return q, by_mon, fb_atk, fb_dfn, field


def _merged(base: dict, extra: dict) -> dict:
    out = {k: v for k, v in base.items()}
    for k, v in extra.items():
        if k in ("boosts", "evs"):
            out.setdefault(k, {}).update(v)
        else:
            out[k] = v
    return out


def _find_names(question: str, names, limit: int = 3) -> list[str]:
    """Word-boundary matches of known names in the question, longest first
    (prefers "marowak-alola" over "marowak"; "unknown" must not match Unown)."""
    q = question.lower()
    # tolerate possessives with or without the apostrophe ("garchomps earthquake")
    # the substring test is a necessary condition for the regex and ~100x cheaper;
    # running the regex for every one of ~2k names cost ~0.1 s per question
    hits = [n for n in names
            if n in q and re.search(rf"\b{re.escape(n)}(?:['\u2019]s|s)?\b", q)]
    hits.sort(key=len, reverse=True)
    out = []
    for h in hits:
        if not any(h in kept for kept in out):
            out.append(h)
    return out[:limit]


def _find_mons(question: str) -> list[str]:
    return _find_names(question, tools.known_pokemon())


def _find_moves(question: str) -> list[str]:
    return _find_names(question, tools.known_moves())


def _find_types(question: str, mask: list[str] | None = None) -> list[str]:
    """Type names in question order, ignoring type words that are part of a longer
    recognized name. "Stealth Rock" is a move, not a mention of the Rock type, but the
    bare scan saw one: "its Stealth Rock weakness" produced zero Pokemon and exactly one
    type, fired the matchup tool's single-type fallback, and answered a question about
    Dragonite with a Rock defensive profile.

    Only multi-token names are masked. Psychic is both a move and a type, so masking every
    recognized move would strip the type out of "Is Psychic effective against Dark?" and
    break a real matchup. A single-word name can never be the longer context this guards
    against, so leaving it visible is both safe and necessary."""
    q = question.lower()
    for name in sorted(mask or [], key=len, reverse=True):
        if " " in name or "-" in name:
            q = q.replace(name.lower(), " " * len(name))
    found = [(m.start(), t) for t in tools.known_types()
             for m in [re.search(rf"\b{t.lower()}\b", q)] if m]
    return [t for _, t in sorted(found)]


@lru_cache(maxsize=1)
def _ability_and_item_names() -> list[str]:
    """Lowercase names of every ability and held item."""
    d = tools._data()
    return [n.lower() for n in (*d["abilities_by_id"].values(), *d["items_by_id"].values())]


def _names_ability_or_item(question: str) -> bool:
    return bool(_find_names(question, _ability_and_item_names(), limit=1))


# The question asks what a text says, or for a reason, rather than for a recommendation.
# The tools below answer "good teammates for X?" and "what beats X?" from usage data, and
# their trigger words ("teammates", "partner", "checks") also occur in questions about
# an analysis: "which Pokemon are mentioned as beneficial teammates for Skarmory because
# they can pivot, unlike Corviknight?" got the usage list (Gliscor, Slowking-Galar,
# Dragapult) where the set's own text says Rotom-W and U-turn Gliscor. Such a question
# is read from the corpus instead.
_ABOUT_A_TEXT = re.compile(
    r"\bmention(?:s|ed)?\b|\bnoted\b|\baccording to\b|\banalys[ie]s\b|\bguide\b"
    r"|\bsmogon\b|\bpassage\b|\bwhy\b|\bbecause\b", re.I)


def find_entity_names(text: str, limit: int = 4) -> dict:
    """Known Pokemon and move names appearing in free text. Used for
    answer-driven source expansion: when the generated answer names an entity
    (the priority move turns out to be Sucker Punch), that entity's own
    documents join the cited sources."""
    return {"pokemon": _find_names(text, tools.known_pokemon(), limit),
            "moves": _find_names(text, tools.known_moves(), limit)}


# ---- Multi-step shapes: questions one routing pass cannot answer ----
# A DERIVED entity: named by its usage rank or matchup role, so finding out who it is
# takes a lookup of its own ("the most used Pokemon", "Kingambit's top counter").
_DERIVED = re.compile(
    r"\b(?:(?:second|third|fourth|fifth|2nd|3rd|4th|5th)[- ])?(?:most|least)[- ]"
    r"(?:used|common|commonly|popular|frequent|frequently)\b"
    r"|\b(?:top|best|biggest|main|number one|#1)\b[^?.,]{0,24}\b(?:counter|check|teammate|partner)s?\b"
    r"|\btwo most\b", re.I)
# ...followed by a question ABOUT that entity that needs a second lookup
_SECOND_HOP = re.compile(
    r"\bweak(?:ness)?\b|\bresists?\b|\bresisted\b|\bimmune\b|\bsuper[- ]effective(?:ly)?\b"
    r"|\beffective(?:ly)?\b|\bneutral\b|\boutspeeds?\b|\bfaster\b|\bslower\b|\boutruns?\b"
    r"|\bbase (?:speed|attack|defense|hp|special|stat)", re.I)
# Counting or filtering the whole Pokedex: retrieval returns eight passages, not a census.
# What is counted has to be Pokemon. With anything allowed between "how many" and
# "Pokemon", "How many turns does the Slow Start ability last when a Pokemon enters
# battle?" went to the agent; a verb or "turns" in between now ends the match.
_COUNTED = (r"(?:\s+(?!does\b|do\b|did\b|is\b|are\b|was\b|were\b|can\b|could\b|will\b|would\b"
            r"|has\b|have\b|had\b|should\b|turns?\b|times?\b)[\w/'\u2019.+-]+){0,8}?\s+pok[eé]mon\b")
_COUNT = re.compile(rf"\bhow many\b{_COUNTED}|\bnumber of\b{_COUNTED}|\bcount\b{_COUNTED}", re.I)
_LIST = re.compile(r"\b(?:which|what|list|name)\b[^?]*\bpok[eé]mon\b[^?]*\b(?:are|have|has|with|can)\b", re.I)
_DUAL_TYPE = re.compile(r"\bdual[- ]types?\b|\b[a-z]+\s*/\s*[a-z]+[- ]types?\b|\b[a-z]+ and [a-z]+[- ]types?\b", re.I)
_THRESHOLD = re.compile(
    r"\b(?:over|above|more than|greater than|at least|or more|or higher|or greater|or above"
    r"|below|under|less than|at most|or less|or lower|exceed(?:s|ing)?)\b", re.I)
_BASE_STAT = re.compile(r"\bbase (?:hp|attack|defense|special attack|special defense|speed|stat)", re.I)


def needs_agent(question: str) -> bool:
    """True for the shapes the single routing pass cannot answer (eval/multistep.yaml):
    a two-hop about a derived entity, or a count / filter over the whole Pokedex. Kept
    narrow: every other question stays on the router, which is tuned to the gold set."""
    if _DERIVED.search(question) and _SECOND_HOP.search(question):
        return True
    if _COUNT.search(question):
        return True
    if _LIST.search(question) and not _SUPERLATIVE.search(question):
        # a filtered list ("which Fire types have base Speed over 100", "which Pokemon
        # are Steel/Flying"); superlatives ("which has the highest") are stat_query's
        types = _find_types(question)
        if (len(types) >= 2 and _DUAL_TYPE.search(question)) or \
           (_BASE_STAT.search(question) and _THRESHOLD.search(question)
                and re.search(r"\d", question)):
            return True
    return False


_CLASSIFY = """You classify Pokemon questions for a question-answering system. Answer with JSON {"multi_step": true|false}.
multi_step is true only when the question cannot be answered by ONE lookup or ONE calculation:
- it refers to a Pokemon, move or type indirectly, by a ranking or role that must be looked up first (the most used Pokemon, X's most common teammate, X's top counter, X's most common move), AND then asks something else about that result (its type matchup, speed, stats);
- or it asks to count or list every Pokemon in the whole Pokedex that meets conditions on types, base stat thresholds or abilities.
multi_step is false for everything else: a single fact about named Pokemon, moves or items; what a set, an analysis or a guide says or recommends about a named Pokemon (its item, its moves, its partners, what it handles), which is one document to read; one usage statistic, even a qualified one (X's most common item, X's most used attacking move, the priority or pivoting move X usually carries, X's most common ability on one type's teams); one comparison of two named Pokemon; what outspeeds X or which Pokemon are faster than X (one speed-tier lookup); one damage calculation; a superlative, also within a type or a team (the fastest Ghost type, the fastest Pokemon on a Steel team, a ranking by one stat); team building; strategy advice; lore; anything off-topic."""


async def is_multi_step(question: str) -> bool:
    """The LLM's read of the question's shape, for rewordings needs_agent's patterns
    miss ("the Pokemon ranked second in usage", "120+ base Defense"). False on any
    failure: the single-pass router is the safe default."""
    try:
        async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=20) as client:
            r = await client.post("/api/generate", json={
                "model": settings.llm_model, "system": _CLASSIFY,
                "prompt": f"Question: {question}", "stream": False, "format": "json",
                "think": False, "keep_alive": "10m",
                "options": options(num_predict=20)})
            r.raise_for_status()
            return bool(json.loads(r.json()["response"]).get("multi_step"))
    except Exception:
        return False


async def route(question: str, corpus: str | None = None) -> list[dict]:
    """Return passages for the question: from a tool when one clearly applies,
    otherwise from hybrid retrieval."""
    # misspelled names and nicknames -> canonical ("Garchmop", "Pult"), so the tools and
    # the keyword leg can find the entity; idempotent, so callers may resolve first too
    question = resolve_names(question)
    # competitive data for a format the corpus does not hold: nothing to route to, and
    # no model call spent finding that out (/ask says which formats there are)
    if settings.scope_check and corpus is None and out_of_scope(question):
        return []
    # multi-step shapes go to the tool-calling agent, whose tool results come back as
    # passages; anything it can't gather falls through to the single pass below
    if settings.multistep_agent and corpus is None and (
            needs_agent(question)
            or (settings.multistep_classifier and await is_multi_step(question))):
        import agent  # deferred: agent -> mcp_server -> router
        gathered = await agent.gather(question)
        if gathered:
            return gathered
    mons = _find_mons(question)
    # mask recognized move and Pokemon names so their type words are not read as bare type
    # mentions ("Stealth Rock" -> no Rock; "Is Calyrex-Ice weak to Fire?" -> Fire, not Ice)
    types = _find_types(question, mask=_find_moves(question) + mons)
    # monotype is opt-in: only surface its docs/tools when the question names
    # monotype or a single-type team, else default hard to OU (see retrieve_hybrid).
    mono_intent = bool(_MONOTYPE.search(question) or _TYPE_TEAM.search(question))
    # team tools need every named member (the calc tools cap _find_mons at 3)
    team_mons = _find_names(question, tools.known_pokemon(), limit=12)
    arch = _archetype_of(question)

    # a pokepast.es link: critique the real team by its actual sets, or (if the
    # question asks to build) use its members as the core to build around
    pp = re.search(r"https?://pokepast\.es/\w+", question, re.I)
    if pp:
        url = pp.group(0)
        if _SPEED_CHART.search(question) or _TEAM_OUTSPEED.search(question):
            p = tools.paste_speed_chart(url)
        elif _BUILD_TEAM.search(question):
            p = tools.generate_ou_team(have=tools.paste_mons(url), archetype=arch,
                                       variant=_variant_of(question))
        else:
            p = tools.analyze_paste(url, archetype=arch)
        if p:
            return p

    # "what does my team outspeed" / "speed chart for <team>" — team speed profile
    if (_SPEED_CHART.search(question) and len(team_mons) >= 2) or \
       (_TEAM_OUTSPEED.search(question) and len(team_mons) >= 3):
        p = tools.team_speed_chart(team_mons)
        if p:
            return p

    # "who is faster, X or Y" / "does X outspeed Y"
    if _SPEED_VS.search(question) and len(mons) == 2:
        p = tools.speed_check(mons[0], mons[1])
        if p:
            return p

    # "what outspeeds Garchomp?" — one mon + a speed verb is the tiers question:
    # meta-relevant faster mons, ties, and the Choice Scarf math
    if _SPEED_VS.search(question) and len(mons) == 1:
        p = tools.speed_tiers(mons[0])
        if p:
            return p

    # Calculator questions: the patterns below decide which calculator applies, and the
    # LLM reads the arguments off the question. The regex parse that follows is the
    # fallback (and what runs with llm_tool_args off).
    if settings.llm_tool_args and len(mons) >= 2 and _find_moves(question):
        calc = ("survive_search" if _SURVIVE_HOW.search(question)
                else "ohko_search" if _OHKO_HOW.search(question)
                else "damage_calc" if _DAMAGE.search(question) else None)
        if calc:
            import agent  # deferred: agent -> mcp_server -> router
            filled = await agent.fill(calc, question)
            if filled:
                return filled

    # "what would X need to survive Y's Z" -> defensive escalation search
    if _SURVIVE_HOW.search(question) and len(mons) >= 2:
        q0, by_mon, fb_atk, _fb_dfn, field = _parse_mods(question, mons)
        moves = _find_names(q0, tools.known_moves())
        if moves:
            move_pos = q0.find(moves[0])
            attacker = min(mons, key=lambda m: abs(q0.find(m) - move_pos))
            defender = next(m for m in mons if m != attacker)
            name = tools.known_moves()[moves[0]][0]
            p = tools.survive_search(attacker, name, defender, _merged(fb_atk, by_mon.get(attacker, {})))
            if p:
                return p

    # "what would it take for X's Y to OHKO Z" -> tiered escalation search
    if _OHKO_HOW.search(question) and len(mons) >= 2:
        moves = _find_moves(question)
        if moves:
            q2 = question.lower()
            to_m = re.search(r"\b(?:to )?ohko\s+([a-z0-9' -]+)", q2)
            defender = next((m for m in mons if to_m and m in to_m.group(1)), None)
            if defender is None:
                move_pos = q2.find(moves[0])
                attacker = min(mons, key=lambda m: abs(q2.find(m) - move_pos))
                defender = next(m for m in mons if m != attacker)
            else:
                attacker = next(m for m in mons if m != defender)
            name = tools.known_moves()[moves[0]][0]
            p = tools.ohko_search(attacker, name, defender)
            if p:
                return p

    # "does Garchomp's Earthquake OHKO Heatran" / "how much damage does X's Y do to Z"
    # with optional battle state: boosts, items, natures, EVs, burn, weather, tera
    if _DAMAGE.search(question) and len(mons) >= 2:
        q, by_mon, fb_atk, fb_dfn, field = _parse_mods(question, mons)
        moves = _find_names(q, tools.known_moves())
        if moves:
            move_pos = q.find(moves[0])
            to_m = re.search(r"\bto\s+([a-z0-9' -]+)", q)
            defender = next((m for m in mons if to_m and m in to_m.group(1)), None)
            if defender:
                attacker = next(m for m in mons if m != defender)
            else:
                attacker = min(mons, key=lambda m: abs(q.find(m) - move_pos))
                defender = next(m for m in mons if m != attacker)
            name = tools.known_moves()[moves[0]][0]
            p = tools.damage_calc(attacker, name, defender,
                                  _merged(fb_atk, by_mon.get(attacker, {})),
                                  _merged(fb_dfn, by_mon.get(defender, {})),
                                  field["weather"], field["terrain"], field["spread"])
            if p:
                return p

    # "is Earthquake effective against Skarmory" / "is Fire effective against Grass"
    # / "what is Garchomp weak to" — checked AFTER the damage/OHKO/survive branches,
    # which are strictly more specific (two mons + a move), so matchup phrasings like
    # "does Earthquake do much damage to Skarmory" can't hijack real calc questions
    # Not when the question is about an ability or a held item and names no Pokemon to
    # be hit: "how much does a Pokemon with Dry Skin heal when a Water-type move hits
    # it?" matched "hits" and one type, got Water's defensive profile, and was only
    # answered because the narrator refused it and the agent retry searched the corpus.
    # Two types still make a matchup whatever else is named.
    about_ability_or_item = not mons and len(types) < 2 and _names_ability_or_item(question)
    if _MATCHUP.search(question) and not about_ability_or_item:
        moves = _find_moves(question)
        if mons and moves:
            name, typ, _cls = tools.known_moves()[moves[0]]
            return tools.type_matchup(typ, mons[0], via_move=name)
        if mons and types:
            return tools.type_matchup(types[0], mons[0])
        if mons:
            return tools.defensive_profile(mons[0])
        if len(types) >= 2:
            return tools.type_matchup(types[0], types[1])
        if len(types) == 1:
            return tools.defensive_profile(types[0])

    # monotype superlatives ("fastest on a Steel monotype team") rank the monotype
    # meta pool, not the whole dex; guards the generic stat_query branch below.
    if mono_intent and _SUPERLATIVE.search(question) and types:
        stat = next((STATS[k] for k in STATS if re.search(rf"\b{k}\b", question, re.I)), None)
        if stat:
            lowest = bool(re.search(r"\b(slowest|lowest)\b", question, re.I))
            p = tools.monotype_stat_query(types[0], stat, lowest=lowest)
            if p:
                return p

    # critique a team: monotype when the members share a type (or a monotype signal),
    # else gen9OU. Needs the members named; infers the shared type from them.
    if _ANALYZE.search(question) and len(team_mons) >= 2:
        typ = types[0] if (mono_intent and types) else tools.team_type(team_mons)
        p = (tools.analyze_team(typ, team_mons, archetype=arch) if typ
             else tools.analyze_ou_team(team_mons, archetype=arch))
        if p:
            return p

    # "build me a team": monotype when the question signals a single type, else default
    # to gen9OU (the format most people mean). Checked before the teammate recommender.
    if _BUILD_TEAM.search(question):
        var = _variant_of(question)
        p = (tools.generate_team(types[0], have=team_mons, archetype=arch, variant=var)
             if mono_intent and types
             else tools.generate_ou_team(have=team_mons, archetype=arch, variant=var))
        if p:
            return p

    # teammate recommender: monotype for a single-type signal ("good Steel teammates
    # for Gholdengo"), else gen9OU ("teammates for Kingambit").
    about_a_text = bool(_ABOUT_A_TEXT.search(question))
    if _TEAMMATE.search(question) and not about_a_text:
        p = (tools.recommend_teammates(types[0], have=team_mons)
             if mono_intent and types
             else tools.recommend_ou_teammates(have=team_mons))
        if p:
            return p

    # "fastest Ghost-type Pokemon", "highest Attack among Water types"
    if _SUPERLATIVE.search(question) and types and not mons and not mono_intent:
        stat = next((STATS[k] for k in STATS if re.search(rf"\b{k}\b", question, re.I)), None)
        if stat:
            lowest = bool(re.search(r"\b(slowest|lowest)\b", question, re.I))
            p = tools.stat_query(stat, type_filter=types[0], lowest=lowest)
            if p:
                return p

    # "what beats/counters X" for one identified mon: compose the honest full answer
    # (statistical checks & counters + type-based answers + Smogon prose) rather than
    # letting a single route win. OU only; monotype falls through to scoped retrieval.
    if _COUNTERS.search(question) and len(mons) == 1 and not (mono_intent and types) \
            and not about_a_text:
        p = tools.counters(mons[0])
        if p:
            return p

    # "what counters/checks X" is a competitive-usage question: scope it to the
    # usage-stats corpus (the Counter move and X's own biology pages otherwise
    # crowd out the checks-and-counters data), falling through when it has nothing
    #
    # Only when the question names a Pokemon or a format. The words below are ordinary
    # English ("usually", "often", "checks"), and the scoped pool replaces the whole
    # pool: "What usually happens to a Pokemon holding a Choice Scarf?" names neither,
    # and once the usage docs spelled items out ("Choice Scarf (60%)" for Ditto, where
    # they used to say "choicescarf") the scoped pool cleared the gate with eight usage
    # docs of Scarf holders and the item's own pages were never searched. Measured
    # 2026-12-09 on the 102 eval questions that reach this branch: with the condition
    # the gold document is found for 17 of 17 gold questions instead of 16, and nothing
    # else moves (paraphrases 34/34, unnamed 10/10, blind 21/22 and 19/19 either way).
    if re.search(r"\bcounters?\b|\bchecks?\b|most used|most common(?:ly)?|usually|\busage\b"
                 r"|almost every|nearly (?:all|every)|good answers to|deal with|\bbeats?\b"
                 r"|frequent(?:ly)?|\boften\b|relies on", question, re.I) and corpus is None \
            and (mons or _FORMAT_WORD.search(question)):
        scoped = await retrieve_hybrid(question, corpus="crystal_battle", allow_monotype=mono_intent)
        if scoped and passes_threshold(scoped):
            return scoped

    return await retrieve_hybrid(question, corpus=corpus, allow_monotype=mono_intent)
