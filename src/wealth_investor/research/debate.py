"""Bull <-> Bear negotiation on a shared debate board (section 6.1).

Protocol: alternating turns (Bull first by default), at most `rounds` rounds,
early stop when both sides pass in a row. Each turn:
  1. attack  - rebut the strongest opponent argument we hold a counter for
               (its weight x rebuttal_factor; an argument is conceded only once,
               and a conceded argument cannot be used to attack).
               attack_target="strongest" restores the brief's original rule.
  2. propose - add up to `max_new_args_per_turn` strongest unused arguments
  3. pass    - nothing to rebut or add (an implicit concession)
Closing turn (closing_turn=True): whoever spoke first never gets to answer the
other side's final turn, so after the last round they get one extra turn that
may only rebut (no new arguments). It is skipped when the debate ended early.
Scores are the sums of the weights left on the board; the judge rates them.
Reference design: TradingAgents (TauricResearch, Apache-2.0).
"""

from __future__ import annotations

from typing import Callable

from wealth_investor.agents.decision_agent_ext.judge import rate
from wealth_investor.common.config import DEBATE
from wealth_investor.common.schemas import AnalysisResult, Argument, DebateResult, DebateTurn

from .arguments import bear_arguments, bull_arguments, can_rebut

# (speaker, move details, board, analysis) -> text, or None to keep the template
Wording = Callable[[str, dict, "DebateBoard", AnalysisResult], str | None]


class DebateBoard:
    """Every argument on the table, who made it, its strength, and the history."""

    def __init__(self, bull: list[Argument], bear: list[Argument]) -> None:
        self.available = {"Bull": bull, "Bear": bear}
        self.on_board: list[Argument] = []
        self.turns: list[DebateTurn] = []

    def total(self, side: str) -> float:
        return round(sum(a.weight for a in self.on_board if a.side == side), 6)

    def last_message(self) -> str | None:
        return self.turns[-1].text if self.turns else None

    def both_passed(self) -> bool:
        return len(self.turns) >= 2 and all(t.move == "pass" for t in self.turns[-2:])

    def unused(self, side: str) -> list[Argument]:
        placed = {a.id for a in self.on_board if a.side == side}
        return [a for a in self.available[side] if a.id not in placed]

    def strongest_of(self, side: str, among: list[Argument] | None = None) -> Argument | None:
        """Highest current weight; ties go to the higher original weight, then the earliest."""

        pool = self.on_board if among is None else among
        theirs = [(i, a) for i, a in enumerate(self.on_board) if a.side == side and a in pool]
        if not theirs:
            return None
        return max(theirs, key=lambda p: (p[1].weight, p[1].original_weight, -p[0]))[1]

    def conceded(self, side: str, argument_id: str) -> bool:
        """True if this argument is on the board and was already rebutted."""

        return any(a.side == side and a.id == argument_id and a.rebutted_by
                   for a in self.on_board)

    def weapons(self, side: str) -> list[Argument]:
        """Our arguments that may still be used to attack (not already rebutted)."""

        return [a for a in self.available[side] if not self.conceded(side, a.id)]


def _opponent(side: str) -> str:
    return "Bear" if side == "Bull" else "Bull"


def _take_turn(board: DebateBoard, speaker: str, settings: dict,
               may_propose: bool = True) -> dict:
    move: dict = {"rebutted": None, "rebutted_with": None, "new": []}

    # 1. Attack: rebut one opponent argument we hold a counter for. A rebutted
    #    argument is conceded once and cannot itself be used to attack.
    weapons = board.weapons(speaker)
    opponent = _opponent(speaker)

    def answerable(argument: Argument) -> bool:
        return argument.rebutted_by is None and any(can_rebut(w.id, argument.id) for w in weapons)

    if settings.get("attack_target", "any") == "strongest":
        target = board.strongest_of(opponent)
        target = target if target is not None and answerable(target) else None
    else:
        open_targets = [a for a in board.on_board if a.side == opponent and answerable(a)]
        target = board.strongest_of(opponent, open_targets)

    if target is not None:
        weapon = next(w for w in weapons if can_rebut(w.id, target.id))
        target.weight = round(target.weight * settings["rebuttal_factor"], 6)
        target.rebutted_by = weapon.id
        move["rebutted"], move["rebutted_with"] = target, weapon

    # 2. Propose the strongest arguments not yet used (not in a closing turn)
    limit = settings["max_new_args_per_turn"] if may_propose else 0
    for argument in board.unused(speaker)[:limit]:
        board.on_board.append(argument.model_copy())
        move["new"].append(argument)

    if move["rebutted"] and move["new"]:
        move["kind"] = "attack+propose"
    elif move["rebutted"]:
        move["kind"] = "attack"
    elif move["new"]:
        move["kind"] = "propose"
    else:
        move["kind"] = "pass"
    return move


def template_text(speaker: str, move: dict) -> str:
    parts = []
    if move["rebutted"] is not None:
        parts.append(f"Against \"{move['rebutted'].claim}\": "
                     f"{move['rebutted_with'].claim}")
    weapon = move["rebutted_with"].id if move["rebutted_with"] else None
    extra = [a.claim for a in move["new"] if a.id != weapon]
    if extra:
        parts.append(("Also: " if parts else "") + " ".join(extra))
    if not parts:
        return f"{speaker}: I have nothing new to add or rebut."
    return f"{speaker}: " + " ".join(parts)


def run_debate(result: AnalysisResult, settings: dict | None = None,
               wording: Wording | None = None) -> DebateResult:
    """Play the debate for one asset and let the judge rate the final board."""

    settings = {**DEBATE, **(settings or {})}
    board = DebateBoard(bull_arguments(result), bear_arguments(result))
    speaker = settings["first_speaker"]
    ended_by = "max_rounds"
    max_turns = 2 * settings["rounds"]

    def play(speaker: str, round_no: int, may_propose: bool = True) -> None:
        move = _take_turn(board, speaker, settings, may_propose)
        text = template_text(speaker, move)
        if not may_propose:
            text = text.replace(f"{speaker}: ", f"{speaker} (closing): ", 1)

        if wording is not None and move["kind"] != "pass":
            try:
                text = wording(speaker, move, board, result) or text
            except Exception:
                pass  # template text stays

        board.turns.append(DebateTurn(
            round=round_no,
            speaker=speaker,
            move=move["kind"],
            new_arguments=[a.id for a in move["new"]],
            rebutted=move["rebutted"].id if move["rebutted"] else None,
            rebutted_with=move["rebutted_with"].id if move["rebutted_with"] else None,
            text=text,
            bull_total=board.total("Bull"),
            bear_total=board.total("Bear"),
        ))

    for turn_index in range(max_turns):
        play(speaker, turn_index // 2 + 1)
        if settings["early_stop"] and board.both_passed():
            ended_by = "both_passed"
            break
        speaker = _opponent(speaker)

    # Closing turn: the first speaker may answer the other side's last points
    if settings.get("closing_turn", True) and ended_by == "max_rounds" and max_turns:
        play(settings["first_speaker"], settings["rounds"], may_propose=False)

    bull, bear = board.total("Bull"), board.total("Bear")
    return DebateResult(
        symbol=result.symbol,
        bull_score=bull,
        bear_score=bear,
        rating=rate(bull, bear),
        rounds_played=min((len(board.turns) + 1) // 2, settings["rounds"]),
        ended_by=ended_by,
        transcript=board.turns,
        board=board.on_board,
    )


def run_debates(results: list[AnalysisResult], settings: dict | None = None,
                wording: Wording | None = None) -> list[DebateResult]:
    return [run_debate(r, settings, wording) for r in results]
