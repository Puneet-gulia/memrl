"""Temporal answer rules, including both change-detection endpoints."""

from memrl_v2.schema import Query, Record, answers, is_correct


def _chain():
    horizon = 30
    records = [
        Record(1, "user", "language", "java", "stable", 0, 10, 0.2, None, "java"),
        Record(2, "user", "language", "python", "update", 10, 20, 0.3, 1, "python"),
        Record(3, "user", "language", "rust", "update", 20, horizon, 0.4, 2, "rust"),
    ]
    return records


def test_current_historical_and_latest_change():
    records = _chain()
    assert answers(Query(1, "current", "user", "language", 25), records) == {3}
    assert answers(Query(2, "current", "user", "language", 12), records) == {2}
    assert answers(Query(3, "historical", "user", "language", 25, 5), records) == {1}
    assert answers(Query(4, "change", "user", "language", 25), records) == {2, 3}
    assert answers(Query(5, "change", "user", "language", 15), records) == {1, 2}
    assert 1 not in answers(Query(4, "change", "user", "language", 25), records)


def test_change_success_requires_both_endpoints():
    records = _chain()
    query = Query(4, "change", "user", "language", 25)
    assert is_correct(query, [2, 3], records)
    assert is_correct(query, [3, 2, 9], records)
    assert not is_correct(query, [3], records)
    assert not is_correct(query, [2], records)
    assert not is_correct(query, [], records)
    current = Query(1, "current", "user", "language", 25)
    assert is_correct(current, [3], records)
    assert not is_correct(current, [2], records)
