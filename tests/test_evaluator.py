from afterlife.evaluator import _mean, _per_memory


def test_per_memory_pools_turns_of_one_experience():
    rows = [{"experience_id": "a"}, {"experience_id": "a"}, {"experience_id": "b"}]
    scored = {"base": [(2.0, 1), (4.0, 3), (1.0, 2)], "updated": [(1.0, 1), (1.0, 3), None]}
    memories = {m["experience_id"]: m for m in _per_memory(rows, scored)}
    assert memories["a"]["turns"] == 2
    assert memories["a"]["loss"] == {"base": 3.5, "updated": 1.0}  # token-weighted
    assert memories["b"]["loss"] == {"base": 1.0, "updated": None}


def test_per_memory_ignores_rows_past_the_scored_limit():
    rows = [{"experience_id": "a"}, {"experience_id": "b"}]
    assert [m["experience_id"] for m in _per_memory(rows, {"base": [(1.0, 1)]})] == ["a"]


def test_mean_of_nothing_is_none():
    assert _mean([None]) is None and _mean([]) is None


def test_thinking_switch_detection():
    from afterlife.evaluator import has_thinking_switch

    class Thinking:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=True):
            return "<asst>" + ("" if enable_thinking else "<think></think>")

    class Plain:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **_):
            return "<asst>"

    assert has_thinking_switch(Thinking()) and not has_thinking_switch(Plain())


def test_sample_recall_rows_spreads_across_distinct_experiences():
    from afterlife.evaluator import _sample_recall_rows

    rows = [
        {"experience_id": "e0", "turn": 1},
        {"experience_id": "e0", "turn": 3},
        *({"experience_id": f"e{i}", "turn": 1} for i in range(1, 10)),
    ]
    sampled = _sample_recall_rows(rows, 5)
    assert [r["experience_id"] for r in sampled] == ["e0", "e2", "e4", "e6", "e8"]


def test_recall_hidden_by_thinking_counts_unfinished_thinking_only():
    from afterlife.evaluator import _recall_hidden_by_thinking

    answers = [
        {"updated": {"answer": ""}, "updated/no_thinking": {"answer": "42"}},
        {"updated": {"answer": "42"}, "updated/no_thinking": {"answer": "42"}},
        {"updated": {"answer": ""}, "updated/no_thinking": {"answer": ""}},
    ]
    assert _recall_hidden_by_thinking(answers) == 1
