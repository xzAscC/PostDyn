from scripts import select_olmo_eval_checkpoints as sel


def test_stage1_reads_steps_of_both_naming_schemes_and_nothing_else() -> None:
    branches = ["main", "stage1-step0-tokens0B", "stage1-step1000", "stage1-step2000-tokens9B",
                "stage2-ingredient1-step1000-tokens5B", "stage1-step3000-tokens13B-old"]
    assert sel.stage1(branches) == {0: "stage1-step0-tokens0B", 1000: "stage1-step1000",
                                    2000: "stage1-step2000-tokens9B"}


def test_pick_takes_count_round_steps_with_the_last_and_without_step_0() -> None:
    steps = [0, 150, 600, *range(1000, 900001, 1000), 928646]
    chosen = sel.pick(steps, 4194304, count=30, early=20, early_tokens=300e9)
    assert len(chosen) == len(set(chosen)) == 30
    assert chosen == sorted(chosen)
    assert chosen[0] == 1000 and chosen[-1] == 928646
    assert all(s % 1000 == 0 for s in chosen[:-1])
    early = [s for s in chosen if s * 4194304 <= 300e9 * 1.05]
    assert 19 <= len(early) <= 21      # the first part of the targets ends at 300B tokens


def test_pick_spreads_where_the_hub_is_sparser_than_the_targets() -> None:
    steps = list(range(1000, 600001, 1000))      # 8B tokens apart: coarser than the first log targets from 8B
    chosen = sel.pick(steps, 8388608, count=30, early=20, early_tokens=300e9)
    assert chosen[:6] == [1000, 2000, 3000, 4000, 5000, 6000]
    assert len(chosen) == len(set(chosen)) == 30 and chosen[-1] == 600000


def test_coarse_first_orders_every_point_once_ends_first() -> None:
    order = sel.coarse_first(30)
    assert sorted(order) == list(range(30))
    assert order[:4] == [0, 29, 16, 8]
