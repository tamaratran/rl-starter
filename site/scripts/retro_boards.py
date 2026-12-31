"""Add the board each Chess Retro answer reaches to site/src/data/envInputs.json.

correct.py does this each time it runs. To redo only the boards, from the repository root:

    python site/scripts/retro_boards.py

`board` is the piece placement (the first field of a FEN) after playing the answer's moves
from the starting position. An answer that is not a legal game gets no board.
"""
import json
from pathlib import Path

import chess

INPUTS = Path(__file__).resolve().parents[1] / "src/data/envInputs.json"


def reached(text):
    board = chess.Board()
    try:
        for move in text.split(" (")[0].split():
            board.push_uci(move)
    except ValueError:
        return None
    return board.board_fen() if board.move_stack else None


def add(inputs):
    retro = inputs["retro"]
    for answer in [retro["correct"], *retro["answers"].values()]:
        answer.pop("board", None)
        if board := reached(answer["text"]):
            answer["board"] = board


def main():
    inputs = json.loads(INPUTS.read_text())
    add(inputs)
    INPUTS.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
