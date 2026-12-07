"""Bulbapedia adapter — encyclopedic prose from the local wikitext cache.

Reads the cache written by bulbapedia_crawl.py (never fetches the network) and
yields one citable document per kept section. Bulbapedia content is
CC BY-NC-SA 2.5: every document carries its source URL in metadata for
attribution, and the cache itself is never committed or redistributed.
"""
import json
import re
from pathlib import Path
from config import settings

# sections that are noise for a battle-knowledge expert
BLOCKED_SECTIONS = {
    "in the anime", "in the manga", "in the tcg", "in the tfg", "in other languages",
    "gallery", "sprites", "trivia", "references", "external links", "learnset",
    "by leveling up", "by tm", "by tm/hm", "by tr", "by breeding", "by tutoring",
    "by a prior evolution", "game locations", "in side games", "side game data",
    "in other games", "in spin-off games", "names", "related articles", "appearances",
    "in the pokémon adventures manga", "game data", "in animation", "errors",
    "in the spin-off games", "in spin-off games", "merchandise", "in pokémon go",
    "in the mystery dungeon series", "in other media", "cries", "forms",
    "other appearances", "major appearances", "minor appearances",
}


# Inline link templates render as a word in the sentence; deleting them left holes in
# 2,031 of 13,827 chunks ("boosts the Pokémon's  by 50%": the Choice Scarf page never
# said Speed). Each group below is how Bulbapedia renders that family. Anything not
# listed (infoboxes, navigation, styling) is still dropped.
#   first argument is the text:  {{stat|Speed}} -> Speed
_T_FIRST = {"m", "p", "a", "t", "i", "type", "msp", "obp", "tt", "stat", "status", "adv", "an",
            "tc", "ga", "rf", "egg", "to", "ci", "gdis", "tcg", "ma", "pkmn2", "mas", "sk",
            "ka", "si", "evostone", "ball", "cont", "char", "pmd", "mov", "wi", "sync",
            "weather", "mangaarc", "ppm", "safari", "jo", "un", "poko"}
#   the last argument is the display text when one is given:  {{wp|Evergreen|evergreen tree}}
_T_LAST = {"wp", "cat", "form", "sbw", "dl", "pkmn", "bp", "smw", "fb", "ho", "vg", "fd", "go",
           "st", "sleep"}
#   a fixed word before the first argument:  {{gen|V}} -> Generation V
_T_PREFIX = {"g": "Pokémon ", "game": "Pokémon ", "gen": "Generation ", "rt": "Route ",
             "ap": "Ash's ", "v2": "Pokémon ", "me": "Mega "}
#   a fixed word after the first argument:  {{b|Chesto}} -> Chesto Berry
_T_SUFFIX = {"b": " Berry", "egg3": " Egg Group"}
#   no arguments, a fixed rendering
_T_CONST = {"ash": "Ash", "player": "player", "shiny": "Shiny", "trt": "Team Rocket",
            "tera": "Tera", "mtr": "Meowth", "pdollar": "$", "ashfr": "his friends",
            "lgpe": "Pokémon: Let's Go, Pikachu! and Let's Go, Eevee!",
            "b2w2": "Pokémon Black 2 and White 2", "aniseries": "Pokémon the Series",
            "abilities": "Abilities", "berries": "Berries", "gary": "Gary", "steven": "Steven",
            "ashcl": "his classmates"}


def _template(m: re.Match) -> str:
    """One innermost {{template|args}} as the text Bulbapedia shows for it, or "" for
    templates that are not part of the sentence."""
    name, *args = (a.strip() for a in m.group(1).split("|"))
    name = name.lower()
    args = [a for a in args if a and "=" not in a]   # positional only
    if name in _T_CONST:
        return _T_CONST[name]
    if not args:
        return ""
    if name in _T_FIRST:
        return args[0]
    if name in _T_LAST:
        return args[-1]
    if name in _T_PREFIX:
        return _T_PREFIX[name] + args[0]
    if name in _T_SUFFIX:
        return args[0] + _T_SUFFIX[name]
    if name == "2v2":                                 # {{2v2|FireRed|LeafGreen}}
        return "Pokémon " + " and ".join(args[:2])
    if name == "2t":                                  # {{2t|Grass|Ice}} -> Grass/Ice
        return "/".join(args[:2])
    if name == "tp":                                  # {{TP|Ash|Infernape}} -> Ash's Infernape
        return f"{args[0]}'s {args[1]}" if len(args) > 1 else args[0]
    if name == "game2":                               # {{game2|Gold|Silver|Crystal}}
        return "Pokémon " + ", ".join(args)
    return ""


def _clean(text: str) -> str:
    """Wikitext -> plain prose. Imperfect by design; good enough to embed."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref[^>/]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"\{\|.*?\|\}", "", text, flags=re.S)          # tables
    text = re.sub(r"\[\[(?:File|Image):[^\]]*\]\]", "", text)
    # innermost templates first, so nested ones resolve from the inside out
    for _ in range(4):
        text = re.sub(r"\{\{([^{}]*)\}\}", _template, text)
    text = re.sub(r"\[\[[^\]|]*\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    # drop lines that are only markup residue (----, ]], |cellpadding, lone *)
    text = "\n".join(l for l in text.split("\n")
                     if not re.fullmatch(r"[\s\[\]{}|*:;#=-]*", l))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sections(wikitext: str):
    """Yield (section_path, body) pairs, splitting on == headings ==."""
    parts = re.split(r"^(={2,4})\s*(.*?)\s*\1\s*$", wikitext, flags=re.M)
    # parts: [lead, marks, title, body, marks, title, body, ...]
    yield "Overview", parts[0]
    stack: list[str] = []
    for i in range(1, len(parts) - 2, 3):
        depth = len(parts[i]) - 2          # 0 for ==, 1 for ===, 2 for ====
        title = _clean(parts[i + 1])
        stack = stack[:depth] + [title]
        yield " / ".join(stack), parts[i + 2]


def load():
    d = Path(settings.bulbapedia_cache).expanduser()
    if not d.exists():
        raise FileNotFoundError(
            f"no Bulbapedia cache at {d}; run: python api/corpora/bulbapedia_crawl.py --pilot")
    for f in sorted(d.glob("*.json")):
        page = json.loads(f.read_text())
        if page.get("missing"):
            continue
        title = page["title"]
        url = "https://bulbapedia.bulbagarden.net/wiki/" + title.replace(" ", "_")
        for section, body in _sections(page["content"]):
            top = section.split(" / ")[0].lower()
            if top in BLOCKED_SECTIONS or section.lower() in BLOCKED_SECTIONS:
                continue
            prose = _clean(body)
            if len(prose) < 80:            # headers-only / empty sections
                continue
            label = title if section == "Overview" else f"{title} § {section}"
            yield {
                "source": f"bulbapedia#{label}",
                "title": label,
                "content": f"{label} (Bulbapedia):\n{prose}",
                "metadata": {"kind": "bulbapedia", "page": title, "section": section,
                             "url": url, "license": "CC BY-NC-SA 2.5"},
            }
