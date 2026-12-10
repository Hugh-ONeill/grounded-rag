"""The last step of hybrid retrieval (api/retrieve.py): which passages make the final k.

Pure functions over passage dicts: no database, no GPU, no models.
Run:  .venv/bin/pytest tests/test_retrieve.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

from retrieve import _capped, _order_key, _pick  # noqa: E402


def _p(i: int, page: str = "") -> dict:
    return {"id": i, "source": page or f"doc#{i}"}


def _ids(passages: list[dict]) -> list[int]:
    return [p["id"] for p in passages]


def test_capped_keeps_two_per_page_and_backfills() -> None:
    order = [_p(1, "pokedex#A"), _p(2, "pokedex#A § Biology"), _p(3, "pokedex#A — set"),
             _p(4, "pokedex#B"), _p(5, "pokedex#C")]
    assert _ids(_capped(order, 3)) == [1, 2, 4]          # the third chunk of page A waits
    assert _ids(_capped(order, 5)) == [1, 2, 4, 5, 3]    # and fills in when the list is short


def test_no_reserved_slots_is_the_anchored_order() -> None:
    anchored = [_p(i) for i in range(1, 11)]
    plain = list(reversed(anchored))
    assert _ids(_pick(anchored, plain, 8, 0)) == [1, 2, 3, 4, 5, 6, 7, 8]


def test_reserved_slots_go_to_the_rerankers_best_left_out() -> None:
    # the Pawniard shape: eight title-anchored pages lead the anchored order, and the
    # cross-encoder's own first and fourth picks (9 and 10) are not among them
    anchored = [_p(i) for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)]
    plain = [_p(i) for i in (9, 1, 2, 10, 3, 4, 5, 6, 7, 8)]
    picked = _pick(anchored, plain, 8, 2)
    assert _ids(picked) == [1, 2, 3, 4, 5, 6, 9, 10]     # six anchored, then the two reserved
    assert len({p["id"] for p in picked}) == 8


def test_reserved_slots_fall_back_to_the_anchored_order() -> None:
    # nothing was pushed out: the reranker's best eight are the anchored best eight
    anchored = [_p(i) for i in range(1, 11)]
    assert _ids(_pick(anchored, anchored, 8, 2)) == [1, 2, 3, 4, 5, 6, 7, 8]


def test_short_pools_return_what_there_is() -> None:
    few = [_p(1), _p(2), _p(3)]
    assert _ids(_pick(few, few, 8, 2)) == [1, 2, 3]


def test_order_key_is_the_logit() -> None:
    assert _order_key({"rerank_logit": 2.5, "rerank_score": 0.92}) == 2.5
    assert _order_key({"rerank_logit": 2.5, "order_logit": -1.0}) == -1.0   # the order model wins
