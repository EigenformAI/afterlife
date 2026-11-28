import pytest
from conftest import experience

from afterlife.recipes import (
    RecipeError, parse_param, passes_per_example, resolve_recipe, steps_per_pass, train_sft_kwargs,
)
from afterlife.store import Store


def test_passes_depend_on_selection_size():
    assert steps_per_pass(24) == 3 and steps_per_pass(500) == 63 and steps_per_pass(1) == 1
    assert passes_per_example(40, 24) == 13.33  # the GPU smoke test's SFT run
    assert passes_per_example(100, 500) == 1.59


def test_epochs_set_the_steps(home):
    config = Store(home).config()
    recipe = resolve_recipe(config, "sft", {"epochs": 2.0}, train_rows=24)
    assert recipe["params"]["max_steps"] == 6 and recipe["passes_per_example"] == 2.0
    assert train_sft_kwargs(config, recipe)["max_steps"] == 6


def test_epochs_over_the_operator_cap_say_what_would_fit(home):
    with pytest.raises(RecipeError, match=r"at most 4\.76 epochs"):
        resolve_recipe(Store(home).config(), "sft", {"epochs": 10.0}, train_rows=500)  # cap 300 / 63


def test_epochs_and_max_steps_conflict(home):
    with pytest.raises(RecipeError, match="not both"):
        resolve_recipe(Store(home).config(), "sft", {"epochs": 1.0, "max_steps": 10}, train_rows=8)


def test_num_train_epochs_is_not_tunable():
    with pytest.raises(RecipeError, match="not tunable"):
        parse_param("num_train_epochs=3")


def test_request_and_preview_report_passes(home, cli, write_json):
    cli("nominate", "--file", write_json([experience(f"e{i}", session=f"s{i}") for i in range(16)]))
    _, out = cli("preview")
    assert out["passes_per_example_at_default_steps"]["asft"] == 3.0  # default epochs=3.0
    _, out = cli("train", "--request", "--method", "asft", "--set", "epochs=3")
    assert out["recipe"]["params"]["max_steps"] == 12 and out["recipe"]["passes_per_example"] == 3.0
    assert out["recipe"]["params"]["gradient_accumulation_steps"] == 2
    assert out["recipe"]["params"]["warmup_steps"] == 1


def test_tiny_selection_scales_grad_accum_and_warmup(home):
    config = Store(home).config()
    recipe = resolve_recipe(config, "sft", {}, train_rows=4)
    kwargs = train_sft_kwargs(config, recipe)
    assert recipe["params"]["max_steps"] == 6  # 4 rows / (bs=2 * ga=1) = 2 steps/pass * 3 epochs
    assert kwargs["gradient_accumulation_steps"] == 1
    assert kwargs["warmup_steps"] == 1

    # Explicit max_steps override works even when config defaults to epochs
    fixed = resolve_recipe(config, "sft", {"max_steps": 40}, train_rows=24)
    assert fixed["params"]["max_steps"] == 40 and fixed["params"]["warmup_steps"] == 4


def test_rehearsal_scales_steps_without_hiding_memory_row_count(home, cli, write_json):
    cfg = home / "config.toml"
    cfg.write_text(
        cfg.read_text()
        .replace('rehearsal_dataset = ""', 'rehearsal_dataset = "wikitext"')
        .replace("rehearsal_rows_per_epoch = 0", "rehearsal_rows_per_epoch = 16")
    )
    cli("nominate", "--file", write_json([experience(f"e{i}", session=f"s{i}") for i in range(8)]))
    _, prev = cli("preview")
    assert prev["counts"]["train_rows"] == 8
    assert prev["rehearsal_rows_per_epoch"] == 16
    assert prev["passes_per_example_at_default_steps"]["asft"] == 3.0

    _, req = cli("train", "--request", "--method", "asft")
    assert req["recipe"]["train_rows"] == 8
    assert req["recipe"]["rehearsal_rows"] == 16
    assert req["recipe"]["params"]["max_steps"] == 9  # 8+16=24 rows -> 3 steps/pass * 3 epochs


def test_rehearsal_fraction_computes_ratio_of_total(home):
    from afterlife.recipes import rehearsal_rows_per_pass

    cfg = home / "config.toml"
    cfg.write_text(cfg.read_text().replace('rehearsal_dataset = ""', 'rehearsal_dataset = "wikitext"'))
    config = Store(home).config()
    reh = rehearsal_rows_per_pass(config, train_rows=85)
    assert reh == 15  # 15 / (85 + 15) = 0.15
    recipe = resolve_recipe(config, "sft", {}, train_rows=85, rehearsal_rows=reh)
    assert recipe["rehearsal_rows"] == 15
    assert train_sft_kwargs(config, recipe)["rehearsal_rows_per_epoch"] == 15


def test_asft_without_kl_runs_as_fused_dft(tmp_path):
    from afterlife.config import load_config, render_default_config
    from afterlife.recipes import resolve_recipe, train_sft_kwargs

    cfg = tmp_path / "config.toml"
    cfg.write_text(render_default_config())
    config = load_config(cfg)
    kwargs = train_sft_kwargs(config, resolve_recipe(config, "asft", {"asft_kl_weight": 0.0}))
    assert kwargs["inner_loss"] == "dft" and kwargs["dft_impl"] == "fused" and "asft_mode" not in kwargs
    assert train_sft_kwargs(config, resolve_recipe(config, "asft", {}))["inner_loss"] == "asft"


def test_operator_limits_are_refusals_not_input_errors(tmp_path):
    import pytest

    from afterlife.config import load_config, render_default_config
    from afterlife.recipes import RecipeError, resolve_recipe

    cfg = tmp_path / "config.toml"
    cfg.write_text(render_default_config())
    config = load_config(cfg)
    with pytest.raises(RecipeError) as exc:
        resolve_recipe(config, "sft", {"max_steps": 10_000})
    assert exc.value.refused
    with pytest.raises(RecipeError) as exc:
        resolve_recipe(config, "sft", {"learning_rate": 5.0})
    assert not exc.value.refused
