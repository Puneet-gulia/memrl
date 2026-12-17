"""Utility labels follow the same temporal answer sets as the checker."""

from memrl_v2.schema import Query, Record
from memrl_v2.utility import utility_targets


def _catalog():
    horizon = 30
    records = [
        Record(1, "user", "language", "java", "stable", 0, 10, 0.2, None, "java"),
        Record(2, "user", "language", "python", "update", 10, 20, 0.3, 1, "python"),
        Record(3, "user", "language", "rust", "update", 20, horizon, 0.4, 2, "rust"),
    ]
    queries = [
        Query(1, "current", "user", "language", 25),
        Query(2, "historical", "user", "language", 25, 5),
        Query(3, "change", "user", "language", 25),
        Query(4, "change", "user", "language", 15),
        Query(5, "current", "user", "language", 12),
    ]
    return records, queries, horizon


def test_superseded_record_skips_later_current_queries():
    records, queries, horizon = _catalog()
    from memrl_v2.schema import answers

    old = records[0]
    uses, delay = utility_targets(old, queries, records, horizon)
    credited = [
        query.t_query
        for query in queries
        if query.t_query > old.t_from and old.record_id in answers(query, records)
    ]
    assert 12 not in credited
    assert 25 not in credited or any(
        query.kind != "current" and query.t_query == 25 for query in queries
    )
    assert 5 not in credited
    assert 15 in credited
    assert uses == 2.0
    assert delay == 15.0


def test_historical_query_credits_the_old_value():
    records, queries, horizon = _catalog()
    uses, _delay = utility_targets(records[0], queries, records, horizon)
    historical = [query for query in queries if query.kind == "historical"][0]
    from memrl_v2.schema import answers
    assert answers(historical, records) == {1}
    assert uses >= 1.0


def test_change_credits_both_endpoints_and_not_the_earlier_value():
    records, queries, horizon = _catalog()
    late = [query for query in queries if query.kind == "change" and query.t_query == 25][0]
    from memrl_v2.schema import answers
    credited = {
        record.record_id
        for record in records
        if record.record_id in answers(late, records)
    }
    assert credited == {2, 3}
    for record in records:
        uses, _delay = utility_targets(record, [late], records, horizon)
        if record.record_id in (2, 3):
            assert uses == 1.0
        else:
            assert uses == 0.0
