import shutil
import subprocess

import pytest

from worlds import record
from worlds.record import agent


@pytest.mark.parametrize(
    ("number", "text", "score"),
    [
        (0, "Over There\n", 1),
        (0, '\n  "Over There" (George M. Cohan)\n', 1),
        (0, "Over the Rainbow", 0),
        (0, "Rover There", 0),
        (2, "An der schönen blauen Donau", 1),
        (2, "The Blue Danube", 1),
        (3, "Take Me Out to the Ballgame", 1),
        (5, "Stille Nacht, heilige Nacht", 1),
        (5, "Silent Night, Holy Night", 1),
        (5, "", 0),
        (1, "The Stars & Stripes Forever", 1),
        (1, "Stars and Stripes Forever, The", 1),
        (0, "Over There, by George M. Cohan", 1),
        (2, "The Blue Danube, Op. 314", 1),
        (2, "Blue Danube, waltz", 1),
        (2, "Opus One, Blue Danube", 0),
        (0, "Over There, No. 2: Silent Night", 0),
        (5, "Over There, No. 2: Silent Night", 0),
        (5, "Over There (Silent Night)", 0),
        (5, "[Silent Night]", 1),
        (5, "[Over There] [Silent Night]", 0),
        (5, "Over There Silent Night", 0),
        (0, "Over There Silent Night", 0),
        (4, "Dixie Yankee Doodle Swanee River Auld Lang Syne", 0),
        (2, "On the Beautiful Blue Danube Waltz", 1),
        (2, "On the Beautiful Blue Danube Waltz Op. 314", 1),
        (5, "Over There [Silent Night]", 0),
        (5, "(Over There, Silent Night)", 0),
        (2, "The Blue Danube, Op. 314: Waltz", 1),
        (0, "Over There / Silent Night / Auld Lang Syne", 0),
        (5, "Over There, Silent Night, Dixie", 0),
        (4, "Dixie or Auld Lang Syne", 0),
        (4, "Auld Lang Syne\nSilent Night", 1),
        (5, "Auld Lang Syne\nSilent Night", 0),
    ],
)
def test_a_title_wins_only_when_it_names_the_song(number, text, score):
    assert record.grade(number, text)["score"] == score


def test_a_list_of_every_title_does_not_win():
    guesses = (
        ", ".join(title for title, *_ in record.RECORDS) + ", Yankee Doodle, Dixie"
    )
    assert len(guesses) > record.LONGEST
    assert record.grade(0, guesses)["score"] == 0


def test_each_side_is_a_sound_file_that_does_not_name_its_song(monkeypatch):
    for number, (title, performer, *_) in enumerate(record.RECORDS):
        monkeypatch.setenv("AGENT_ROUND", str(number))
        ((name, data),) = agent.files().items()
        assert name == "record.mp3" and data[:2] in (b"\xff\xfb", b"\xff\xf3")
        assert b"ID3" not in data and b"TAG" not in data[-128:]
        for word in (title, performer, "archive.org"):
            assert word.encode() not in data
        assert title.lower() not in agent.PROMPT.lower()
        assert agent.grade(title)["score"] == 1


def test_the_sides_carry_no_tags():
    if not shutil.which("ffprobe"):
        pytest.skip("no ffprobe")
    for number in range(len(record.RECORDS)):
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format_tags",
                "-of",
                "json",
                str(record.SIDES / f"{number}.mp3"),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "title" not in out.lower() and "comment" not in out.lower()
