"""The `filter` step: pen marks and mostly-empty tiles, after tiling."""

import numpy as np
import pytest
from PIL import Image

from stamp.preprocessing.pipeline.config import FiltersConfig, StepName
from stamp.preprocessing.pipeline.plan import layout_for, prepare_run
from stamp.preprocessing.slides.filters import PenRule, pen_kind
from stamp.preprocessing.steps.filtering import classify

from .test_pipeline import read_folder, run


def solid(rgb: tuple[int, int, int], size: int = 32) -> Image.Image:
    return Image.new("RGB", (size, size), rgb)


def test_pen_rule_names_the_ink_and_leaves_tissue_alone():
    rule = PenRule()
    assert pen_kind(solid((200, 100, 150)), rule) is None  # pink tissue
    assert pen_kind(solid((250, 250, 250)), rule) is None  # glass
    assert pen_kind(solid((10, 10, 10)), rule) == "black pen"
    assert pen_kind(solid((30, 40, 200)), rule) == "blue pen"
    assert pen_kind(solid((200, 20, 10)), rule) == "red pen"


def test_a_small_patch_of_strong_ink_is_enough_only_at_a_strong_level():
    tile = solid((200, 100, 150), 64)
    tile.paste((20, 30, 230), (0, 0, 16, 16))  # 6% of the tile is strong blue
    assert pen_kind(tile, PenRule()) == "blue pen"
    mild_only = PenRule(blue_levels=((1.8, 0.25),), cool_levels=())
    assert pen_kind(tile, mild_only) is None


def test_classify_applies_pen_before_low_tissue():
    filters = FiltersConfig(pen={}, min_tissue=0.5)
    assert classify(solid((10, 10, 10)), filters) == "black pen"
    assert classify(solid((250, 250, 250)), filters) == "low tissue"
    assert classify(solid((200, 100, 150)), filters) is None
    assert classify(solid((10, 10, 10)), FiltersConfig()) is None  # all off


def test_filters_are_off_by_default_and_add_no_step(make_configs):
    pre, cfg = make_configs()
    assert not cfg.filters.enabled and cfg.filters.tag is None
    assert StepName.FILTER not in cfg.default_steps()


def test_filters_add_a_step_after_tiling_in_both_orders(make_configs):
    for order in ("sample_then_extract", "extract_then_sample"):
        _, cfg = make_configs(order=order, filters={"pen": {}})
        steps = cfg.default_steps()
        assert steps[:2] == [StepName.TILE, StepName.FILTER]


def test_filters_cannot_be_used_with_imported_features(make_configs, tmp_path):
    with pytest.raises(ValueError, match="tile images"):
        make_configs(
            order="extract_then_sample",
            slide_feat_dir=tmp_path,
            filters={"min_tissue": 0.5},
        )


def test_filter_settings_name_everything_after_the_filter_step(make_configs):
    pre, plain = make_configs("x")
    _, pen = make_configs("x", filters={"pen": {}})
    _, strict = make_configs("x", filters={"pen": {}, "min_tissue": 0.9})
    plain_l, pen_l, strict_l = (layout_for(pre, c) for c in (plain, pen, strict))

    def folder(layout, step):
        return layout.stage(step).folder

    # tiling is shared with unfiltered runs; what follows the filter is not
    assert folder(pen_l, StepName.TILE) == folder(plain_l, StepName.TILE)
    assert folder(pen_l, StepName.COMBINE) != folder(plain_l, StepName.COMBINE)
    assert folder(pen_l, StepName.FILTER) != folder(strict_l, StepName.FILTER)
    assert folder(pen_l, StepName.FILTER).parent.name == "filtered_positions"
    assert pen_l.tile_overviews == plain_l.tile_overviews


def test_a_filter_removes_tiles_and_everything_after_sees_only_the_rest(
    make_configs, fake_models
):
    # Tiles on the tissue's rim are part glass; a bar of 30% removes the emptiest.
    pre, plain = run(make_configs, fake_models, "plain", sampling={"enabled": False})
    pre_f, filtered = run(
        make_configs,
        fake_models,
        "filtered",
        sampling={"enabled": False},
        filters={"min_tissue": 0.3},
    )
    plain_l, filtered_l = layout_for(pre, plain), layout_for(pre_f, filtered)

    before = read_folder(plain_l.stage(StepName.TILE).folder)
    after = read_folder(filtered_l.stage(StepName.FILTER).folder)
    assert set(before) == set(after)
    for slide_id, bag in after.items():
        assert 0 < len(bag) <= len(before[slide_id]), slide_id
        (info,) = bag.slides
        assert info.n_tiles == len(bag)
        assert info.filtered.get("low tissue", 0) == len(before[slide_id]) - len(bag)
        # the kept tiles are a subset of the tiler's, still in raster order
        kept = {tuple(c) for c in bag.coords_slide.tolist()}
        assert kept <= {tuple(c) for c in before[slide_id].coords_slide.tolist()}
        assert np.array_equal(bag.tile_idx, np.arange(len(bag)))

    assert any(len(after[s]) < len(before[s]) for s in after), "something was removed"

    # the features come from the filtered tiles only
    full = read_folder(filtered_l.training_bags)
    assert sum(len(b) for b in full.values()) == sum(len(b) for b in after.values())


def test_a_pen_rule_that_matches_nothing_keeps_every_tile(make_configs, fake_models):
    pre, cfg = run(
        make_configs,
        fake_models,
        "pen",
        sampling={"enabled": False},
        filters={"pen": {}},
    )
    layout = layout_for(pre, cfg)
    tiled = read_folder(layout.stage(StepName.TILE).folder)
    kept = read_folder(layout.stage(StepName.FILTER).folder)
    assert {k: len(v) for k, v in tiled.items()} == {k: len(v) for k, v in kept.items()}
    assert all(not bag.slides[0].filtered for bag in kept.values())


def test_a_run_folder_rejects_other_filter_settings(make_configs, fake_models):
    pre, cfg = make_configs("rf", run="r", filters={"pen": {}})
    prepare_run(pre, cfg)
    prepare_run(pre, cfg)  # same settings: fine
    pre, other = make_configs("rf", run="r", filters={"min_tissue": 0.5})
    with pytest.raises(ValueError, match="filters"):
        prepare_run(pre, other)
    # a folder made before filters existed has no `filters` entry: it means "off"
    pre, none = make_configs("rf2", run="r")
    prepare_run(pre, none)
    cfg_file = layout_for(pre, none).run_dir / "config.yaml"
    text = cfg_file.read_text().replace("  filters:", "  _dropped:")
    cfg_file.write_text(text)
    prepare_run(pre, none)


def test_pen_dilation_removes_a_ring_of_tiles_around_pen_tiles_only():
    from stamp.preprocessing.steps.filtering import PEN_DILATION, _dilate_pen

    # a 5x5 grid of 100 um tiles; the middle one has ink, the top-left is glass
    coords = np.array([[x * 100.0, y * 100.0] for y in range(5) for x in range(5)])
    reasons: list[str | None] = [None] * 25
    reasons[12] = "blue pen"
    reasons[0] = "low tissue"

    one = _dilate_pen(reasons, coords, reach_um=100.0)
    assert [i for i, r in enumerate(one) if r == PEN_DILATION] == [
        6, 7, 8, 11, 13, 16, 17, 18
    ]
    assert one[12] == "blue pen" and one[0] == "low tissue"

    three = _dilate_pen(reasons, coords, reach_um=300.0)
    assert sum(r == PEN_DILATION for r in three) == 23  # all but ink + glass
    assert _dilate_pen([None] * 25, coords, reach_um=100.0) == [None] * 25


def test_pen_dilation_needs_pen_and_keeps_existing_tags_and_identities():
    import pytest

    from stamp.preprocessing.pipeline.plan import _filters_identity

    with pytest.raises(ValueError, match="pen_dilation"):
        FiltersConfig(pen_dilation=1)
    plain = FiltersConfig(pen={})
    assert FiltersConfig(pen={}, pen_dilation=0).tag == plain.tag
    assert FiltersConfig(pen={}, pen_dilation=1).tag != plain.tag
    assert FiltersConfig(pen={}, pen_dilation=1).tag != FiltersConfig(
        pen={}, pen_dilation=3
    ).tag
    assert "pen_dilation" not in _filters_identity(plain.model_dump(mode="json"))


def test_pen_grow_follows_a_stroke_into_its_pale_end_but_not_isolated_tint():
    from stamp.preprocessing.slides.filters import PenGrowRule, weak_pen_kinds
    from stamp.preprocessing.steps.filtering import grow_pen

    rule, grow = PenRule(), PenGrowRule()
    pale_blue = solid((185, 205, 235))  # too weak for the strict rule
    assert pen_kind(pale_blue, rule) is None
    assert weak_pen_kinds(pale_blue, rule, grow)  # pale teal ink
    assert not weak_pen_kinds(solid((200, 100, 150)), rule, grow)  # pink tissue

    # a row of tiles: strong ink, two pale tiles, a gap, one pale tile far away
    coords = np.array([[i * 256.0, 0.0] for i in range(6)] + [[2000.0, 0.0]])
    reasons = ["blue pen", None, None, None, None, None, None]
    weak = [frozenset(), {"blue pen"}, {"blue pen"}, frozenset(), {"blue pen"},
            frozenset(), {"blue pen"}]  # fmt: skip
    grown = grow_pen(reasons, weak, coords, 256.0)
    assert grown == ["blue pen"] * 3 + [None] * 4


def test_dark_blue_seed_needs_navy_pixels_and_leaves_tissue_alone():
    from stamp.preprocessing.slides.filters import PenGrowRule, dark_blue_seed

    rule, grow = PenRule(), PenGrowRule()
    assert dark_blue_seed(solid((60, 70, 120)), rule, grow)  # navy edge ink
    assert not dark_blue_seed(solid((70, 50, 110)), rule, grow)  # dark nuclei
    assert not dark_blue_seed(solid((200, 100, 150)), rule, grow)  # pink tissue
    assert not dark_blue_seed(solid((60, 70, 120)), rule, PenGrowRule(dark_blue_fraction=None))


def test_navy_over_red_is_a_seed_and_dark_purple_is_not():
    from stamp.preprocessing.slides.filters import PenGrowRule, dark_blue_seed

    rule, grow = PenRule(), PenGrowRule(dark_blue_fraction=None)
    assert dark_blue_seed(solid((26, 32, 133)), rule, grow)  # navy ink over red
    assert not dark_blue_seed(solid((34, 20, 59)), rule, grow)  # dense dark tissue


def test_blue_shift_is_relative_to_the_slides_own_tissue():
    from stamp.preprocessing.slides.filters import PenGrowRule, blue_shift_tiles

    grow = PenGrowRule()
    pink = np.full((56, 56, 3), (200, 120, 160), np.uint8)
    inked = np.full((56, 56, 3), (150, 150, 200), np.uint8)
    assert blue_shift_tiles([pink] * 5 + [inked], grow).tolist() == [False] * 5 + [True]
    purple = np.full((56, 56, 3), (150, 110, 190), np.uint8)  # a purple slide
    assert not blue_shift_tiles([purple] * 6, grow).any()


def test_dark_purple_tissue_is_not_blue_pen_when_green_is_required():
    rule = PenRule(cool_levels=())  # only the blue ratio levels are under test
    nuclei = solid((30, 15, 80))  # blue far above red, almost no green
    assert pen_kind(nuclei, rule) == "blue pen"  # the old behaviour
    assert pen_kind(nuclei, rule, blue_min_green=0.8) is None
    ink = solid((26, 32, 133))
    assert pen_kind(ink, rule, blue_min_green=0.8) == "blue pen"
    filters = FiltersConfig(pen={"cool_levels": []}, pen_grow={})
    assert classify(nuclei, filters) is None
    assert classify(nuclei, FiltersConfig(pen={"cool_levels": []})) == "blue pen"
