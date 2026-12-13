from algorithms.common.final_c import FINAL_C_EPISODES, FINAL_C_FIRST, FINAL_C_LAST, final_c_seeds


def test_final_c_partition_is_frozen() -> None:
    assert (FINAL_C_FIRST, FINAL_C_LAST, FINAL_C_EPISODES) == (900000, 900999, 1000)
    seeds = final_c_seeds()
    assert seeds[0] == 900000
    assert seeds[-1] == 900999
    assert len(seeds) == 1000
