from src.perahu_clip.config import CLASSES, PROMPTS, STAGE_DESCRIPTIONS


def test_classes_order_fixed():
    assert CLASSES == ["katinting", "bagan", "koli-koli"]


def test_prompts_stages_present():
    assert set(PROMPTS.keys()) == {1, 2, 3}
    assert set(STAGE_DESCRIPTIONS.keys()) == {1, 2, 3}


def test_stage1_one_prompt_per_class():
    for cls in CLASSES:
        assert isinstance(PROMPTS[1][cls], list)
        assert len(PROMPTS[1][cls]) == 1


def test_stage2_one_prompt_per_class():
    for cls in CLASSES:
        assert isinstance(PROMPTS[2][cls], list)
        assert len(PROMPTS[2][cls]) == 1


def test_stage3_six_prompts_per_class():
    for cls in CLASSES:
        assert isinstance(PROMPTS[3][cls], list)
        assert len(PROMPTS[3][cls]) == 6


def test_prompt_classes_match_exactly():
    for stage in (1, 2, 3):
        assert list(PROMPTS[stage].keys()) == CLASSES or set(PROMPTS[stage].keys()) == set(CLASSES)
        # ensure no extra/missing
        assert set(PROMPTS[stage].keys()) == set(CLASSES)


def test_prompts_non_empty_strings():
    for stage in (1, 2, 3):
        for cls in CLASSES:
            for p in PROMPTS[stage][cls]:
                assert isinstance(p, str)
                assert p.strip() == p
                assert len(p) > 0
