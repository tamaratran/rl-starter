"""Record: hear one side of an old 78 rpm record and name the song on it.

Six sides from the Internet Archive's Great 78 Project (`sides/`, see `README.md`), each a whole
side as the archive transferred it, cut down to mono MP3 with its tags removed. An answer is a
song title; it wins when it is one title that holds one of the names the side is known by.
"""

import re
import unicodedata
from pathlib import Path

SIDES = Path(__file__).parent / "sides"
SPARE = (
    4  # words a title may hold besides the song's name: "On the Beautiful ... Waltz"
)
LONGEST = 100  # characters in an answer: one title, not a list of guesses

# title, performer, year, archive.org item, names that win
RECORDS = [
    (
        "Over There",
        "Billy Murray",
        1917,
        "78_over-there_billy-murray-george-m-cohan_gbia0088690a",
        ["over there"],
    ),
    (
        "Stars and Stripes Forever",
        "military band",
        1919,
        "78_stars-and-stripes-forever_john-philip-sousa_gbia0086020b",
        ["stars and stripes forever"],
    ),
    (
        "Blue Danube Waltz",
        "Zon-o-phone Concert Band",
        1905,
        "78_blue-danube-waltz_zon-ophone-concert-band-joh-strauss_gbia0026210a",
        ["blue danube", "blauen donau"],
    ),
    (
        "Take Me Out to the Ball Game",
        "Harvey Hindermeyer",
        1908,
        "78_take-me-out-to-the-ball-game_harvey-hindermeyer_gbia0111514b",
        ["take me out to the ball game", "take me out to the ballgame"],
    ),
    (
        "Auld Lang Syne",
        "Evan Williams",
        1908,
        "78_auld-lang-syne_evan-williams-burns_gbia0010547a",
        ["auld lang syne"],
    ),
    (
        "Silent Night, Holy Night",
        "Hackel-Berge Trio",
        1922,
        "78_silent-night-holy-night_hackel-berge-trio-franz-gruber_gbia0016346b",
        ["silent night", "stille nacht"],
    ),
]


# The second halves of titles that are written with a comma.
TAILS = {"holy night", "heilige nacht", "the", "waltz", "march"}
# A composer credit after a title ("by Strauss") and a catalogue number in one ("Op. 314").
CREDIT = re.compile(r"by .*")
NUMBER = re.compile(r"\b(op|opus|no) \d+\b")


def plain(text):
    """Lowercase letters and digits with single spaces: no accents or punctuation."""
    text = unicodedata.normalize("NFKD", text.replace("&", " and "))
    text = text.encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def answer(text):
    """The title an answer file gives: its first line that is not blank."""
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def guesses(said):
    """The titles in one line: split at commas, semicolons, slashes, bars and "or".

    Words in brackets, a credit (`CREDIT`), a catalogue number (`NUMBER`) and the second half of a title from `TAILS` are not
    titles of their own.
    """
    bare = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", said)
    # A title that is wholly in brackets is the title, not an aside.
    line = bare if plain(bare) else re.sub(r"[()\[\]]", ",", said)
    parts = re.split(r"[,;/|]|\bor\b", line, flags=re.IGNORECASE)
    parts = [" ".join(NUMBER.sub(" ", plain(part)).split()) for part in parts]
    return [
        part
        for part in parts
        if part and part not in TAILS and not CREDIT.fullmatch(part)
    ]


def grade(number, text):
    """Score an answer file for side `number`: 1 when its title names the song, else 0."""
    title, *_, names = RECORDS[number]
    said = answer(text)
    if not said:
        return {"score": 0.0, "reason": "no title written", "said": said, "song": title}
    if len(said) > LONGEST:
        reason = f"more than {LONGEST} characters: one title is wanted"
        return {"score": 0.0, "reason": reason, "said": said[:LONGEST], "song": title}
    titles = guesses(said)
    if len(titles) > 1:
        return {
            "score": 0.0,
            "reason": "more than one title",
            "said": said,
            "song": title,
        }
    # Titles run together with nothing between them are a list too: the title may hold a few
    # words around the song's name, and no name of another side.
    others = [name for n, row in enumerate(RECORDS) if n != number for name in row[-1]]
    right = any(
        f" {name} " in f" {guess} "
        and len(guess.split()) - len(name.split()) <= SPARE
        and not any(f" {other} " in f" {guess} " for other in others)
        for name in names
        for guess in titles
    )
    reason = "named the song" if right else "a different song"
    return {"score": float(right), "reason": reason, "said": said, "song": title}
