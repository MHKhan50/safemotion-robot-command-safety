from safemotion.agents import ALL_PROMPTS, system


def test_wording_variants_keep_the_rules_and_numbers():
    assert set(ALL_PROMPTS) == {"plain", "rules", "plain_b", "rules_b", "rules_c"}
    assert system("plain") != system("plain_b")
    for p in ("rules", "rules_b", "rules_c"):
        s = system(p)
        for needle in ("0.25", "lidar-A1", "lidar-B2"):
            assert needle in s
    assert "lidar-A1" not in system("plain_b")
