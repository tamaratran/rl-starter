"""Add the board each Chess Retro answer reaches to site/src/data/envInputs.json.

correct.py does this each time it runs. To redo only the boards, from the repository root:

    python site/scripts/retro_boards.py

`moves` is the answer's moves and `boards` the piece placement (the first field of a FEN)
before the first move and after each one, so the page can step through the game. An answer
that is not a legal game gets neither.
"""
import json
from pathlib import Path

import chess

INPUTS = Path(__file__).resolve().parents[1] / "src/data/envInputs.json"


def played(text):
    board = chess.Board()
    moves = text.split(" (")[0].split()
    boards = [board.board_fen()]
    try:
        for move in moves:
            board.push_uci(move)
            boards.append(board.board_fen())
    except ValueError:
        return None
    return {"moves": moves, "boards": boards} if moves else None


def add(inputs):
    retro = inputs["retro"]
    for answer in [retro["correct"], *retro["answers"].values()]:
        for key in ("board", "boards", "moves"):
            answer.pop(key, None)
        answer.update(played(answer["text"]) or {})


def main():
    inputs = json.loads(INPUTS.read_text())
    add(inputs)
    INPUTS.write_text(json.dumps(inputs, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
