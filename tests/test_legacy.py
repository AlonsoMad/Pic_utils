"""Behavior tests for the quarantined legacy monolith (:mod:`pic_utils.legacy`).

The matplotlib plots were removed on purpose; the data behavior and the
return values are the contract being asserted here.
"""

from __future__ import annotations

import itertools

import cv2 as cv
import fixtures
import numpy as np
import pytest
from PIL import Image

from pic_utils import legacy


def _solid(size: int, color: tuple[int, ...], channels: int) -> np.ndarray:
    """A ``size x size`` image filled with one color."""
    return np.full((size, size, channels), color, dtype=np.uint8)


# --- find_channel_percentiles -------------------------------------------------


def test_find_channel_percentiles_rgb_reports_each_channel(rgb_gradient):
    result = legacy.find_channel_percentiles(rgb_gradient, 50)
    assert set(result) == {0, 1, 2}
    # the gradient ramps 0..255 in 8 steps; the median lands on the 4th value
    assert result[0] == 109
    assert result[1] == 109
    assert result[2] == 127
    assert all(isinstance(value, int) for value in result.values())


def test_find_channel_percentiles_tracks_percentile(rgb_gradient):
    low = legacy.find_channel_percentiles(rgb_gradient, 0)
    high = legacy.find_channel_percentiles(rgb_gradient, 100)
    assert low[0] == 0
    assert high[0] == 255


def test_find_channel_percentiles_gray_image_uses_one_channel(mask_gradient, checkerboard):
    ramp = np.ascontiguousarray(mask_gradient)
    assert legacy.find_channel_percentiles(ramp, 50) == {0: 109}
    # checkerboard: half the pixels are 0, so the median stays at 0
    assert legacy.find_channel_percentiles(checkerboard, 50) == {0: 0}


# --- visualize_permutations ---------------------------------------------------


def _identity(channel):
    return channel


def test_visualize_permutations_rejects_wrong_channel_count(checkerboard, rgba_gradient):
    with pytest.raises(ValueError, match="3 canales"):
        legacy.visualize_permutations(checkerboard, [_identity], None)
    with pytest.raises(ValueError, match="3 canales"):
        legacy.visualize_permutations(rgba_gradient, [_identity], None)


def test_visualize_permutations_enumerates_and_applies_per_channel():
    image = np.zeros((4, 4, 3), np.uint8)
    image[..., 0] = 255  # BGR: only the blue channel is set
    results = legacy.visualize_permutations(image, [_identity, cv.bitwise_not], {})

    assert len(results) == 8
    assert {r["permutation"] for r in results} == set(
        itertools.product([_identity, cv.bitwise_not], repeat=3)
    )
    by_perm = {r["permutation"]: r["image"] for r in results}
    for gray in by_perm.values():
        assert gray.shape == (4, 4)

    assert by_perm[(_identity, _identity, _identity)][0, 0] == 29  # gray of pure blue
    # perm[0] transforms the B channel: inverting it zeroes the gray value
    assert by_perm[(cv.bitwise_not, _identity, _identity)][0, 0] == 0
    # perm[2] transforms the R channel: inverting it adds the red weight
    assert by_perm[(_identity, _identity, cv.bitwise_not)][0, 0] == 105
    # inverting every channel turns pure blue into pure red
    assert by_perm[(cv.bitwise_not, cv.bitwise_not, cv.bitwise_not)][0, 0] == 226


# --- overlay_images -----------------------------------------------------------


def test_overlay_images_places_overlay_in_front():
    background = _solid(8, (255, 0, 0), 3)
    overlay = _solid(4, (0, 0, 255, 255), 4)
    out = legacy.overlay_images(background, overlay)

    assert out.shape == (8, 8, 4)
    expected = np.zeros((8, 8, 4), np.uint8)
    expected[..., 0] = 255
    expected[..., 3] = 255
    expected[:4, :4] = (0, 0, 255, 255)
    np.testing.assert_array_equal(out, expected)


def test_overlay_images_accepts_pil_inputs():
    background = Image.fromarray(_solid(8, (255, 0, 0), 3))
    overlay = Image.fromarray(_solid(4, (0, 0, 255, 255), 4))
    out = legacy.overlay_images(background, overlay)
    assert out.shape == (8, 8, 4)
    assert tuple(out[0, 0]) == (0, 0, 255, 255)
    assert tuple(out[7, 7]) == (255, 0, 0, 255)


def test_overlay_images_keys_white_background_pixels(mask_gradient):
    gray = np.ascontiguousarray(mask_gradient)
    overlay = _solid(1, (10, 20, 30, 255), 4)

    keyed = legacy.overlay_images(gray, overlay)
    assert tuple(keyed[0, 0]) == (10, 20, 30, 255)  # overlay wins at the paste origin
    assert (keyed[:, 7, 3] == 0).all()  # the white column became transparent
    assert keyed[1, 1, 3] == 255  # value 36 is not white

    unkeyed = legacy.overlay_images(gray, overlay, white_to_transparent=False)
    assert (unkeyed[:, 7, 3] == 255).all()


def test_overlay_images_accepts_rgba_background(rgba_gradient):
    overlay = _solid(4, (9, 8, 7, 255), 4)
    out = legacy.overlay_images(rgba_gradient, overlay)
    assert out.shape == (8, 8, 4)
    assert (out[:4, :4, :3] == (9, 8, 7)).all()
    assert tuple(out[7, 7]) == (255, 255, 255, 0)  # white corner keyed out


def test_overlay_images_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="2D"):
        legacy.overlay_images(np.zeros((8, 8, 2), np.uint8), _solid(4, (0, 0, 255, 255), 4))
    with pytest.raises(TypeError, match="background_img"):
        legacy.overlay_images("not-an-image", _solid(4, (0, 0, 255, 255), 4))
    with pytest.raises(TypeError, match="overlay_img"):
        legacy.overlay_images(_solid(8, (0, 0, 0), 3), 3.5)


def test_overlay_images_resize_overlay_fits_the_requested_band():
    background = _solid(8, (255, 0, 0), 3)
    overlay = _solid(4, (0, 255, 0, 255), 4)
    out = legacy.overlay_images(background, overlay, y_start=2, y_end=6, resize_overlay=True)
    # the overlay was resized to (width=8, height=y_end-y_start=4) and pasted at y=2
    assert (out[2:6, :, :3] == (0, 255, 0)).all()
    assert (out[:2, :, :3] == (255, 0, 0)).all()
    assert (out[6:, :, :3] == (255, 0, 0)).all()


def test_overlay_images_shifts_place_the_overlay():
    background = _solid(8, (255, 0, 0), 3)
    overlay = _solid(2, (0, 0, 255, 255), 4)
    out = legacy.overlay_images(background, overlay, x_shift=2, y_shift=1, y_start=3)
    # paste origin: (x_shift, y_start + y_shift) = (2, 4)
    assert (out[4:6, 2:4, :3] == (0, 0, 255)).all()
    assert tuple(out[3, 2, :3]) == (255, 0, 0)  # row above the paste origin
    assert tuple(out[4, 1, :3]) == (255, 0, 0)  # column left of the paste origin


def test_overlay_images_z_order_background_hides_semitransparent_overlay():
    background = _solid(4, (255, 0, 0, 255), 4)
    overlay = _solid(4, (0, 0, 255, 128), 4)

    behind = legacy.overlay_images(background, overlay, z_order="background")
    # the opaque background is composited on top of the pasted overlay
    assert (behind == (255, 0, 0, 255)).all()

    front = legacy.overlay_images(background, overlay)
    assert tuple(front[0, 0]) == (127, 0, 128, 191)  # 50/50 blend with alpha 128


# --- double_exposure ----------------------------------------------------------


def test_double_exposure_blend_endpoints():
    black = np.zeros((4, 4, 3), np.uint8)
    white = np.full((4, 4, 3), 255, np.uint8)

    np.testing.assert_array_equal(legacy.double_exposure(black, white, 0.0), black)
    np.testing.assert_array_equal(legacy.double_exposure(black, white, 1.0), white)

    mid = legacy.double_exposure(black, white, 0.5)
    assert mid.shape == (4, 4, 3) and mid.dtype == np.uint8
    np.testing.assert_array_equal(mid, np.full((4, 4, 3), 127, np.uint8))

    quarter = legacy.double_exposure(black, white, 0.25)
    np.testing.assert_array_equal(quarter, np.full((4, 4, 3), 63, np.uint8))


def test_double_exposure_resizes_gray_and_pil_inputs():
    small_gray = np.zeros((4, 4), np.uint8)
    big_white = Image.fromarray(np.full((8, 8), 255, np.uint8))
    out = legacy.double_exposure(small_gray, big_white, 0.5)
    # the gray input was promoted to 3 channels and the PIL input resized to match
    assert out.shape == (4, 4, 3)
    np.testing.assert_array_equal(out, np.full((4, 4, 3), 127, np.uint8))

    pil_gray = Image.fromarray(small_gray)
    same_size = np.full((4, 4), 255, np.uint8)
    out2 = legacy.double_exposure(pil_gray, same_size, 1.0, resize_to_match=False)
    np.testing.assert_array_equal(out2, np.full((4, 4, 3), 255, np.uint8))


# --- conditional_overlay ------------------------------------------------------


def test_conditional_overlay_rejects_invalid_inputs():
    rgb = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(TypeError, match="base_img"):
        legacy.conditional_overlay("not-an-image", rgb)
    with pytest.raises(TypeError, match="overlay_img"):
        legacy.conditional_overlay(rgb, 42)


def test_conditional_overlay_brightness_threshold():
    base = np.zeros((2, 2, 3), np.uint8)
    base[0, 0] = (10, 10, 10)  # dark pixel
    base[0, 1] = (250, 250, 250)  # bright pixel
    overlay = _solid(2, (0, 255, 0, 255), 4)

    out = legacy.conditional_overlay(base, overlay, brightness_threshold=100)
    np.testing.assert_array_equal(out[0, 0], (0, 255, 0, 255))  # dark: overlay applied
    np.testing.assert_array_equal(out[0, 1], (250, 250, 250, 255))  # bright: untouched


def test_conditional_overlay_color_ranges_strict_vs_loose():
    base = np.zeros((2, 2, 3), np.uint8)
    base[0, 0] = (200, 50, 50)  # only red is in range
    base[0, 1] = (50, 200, 50)  # only green is in range
    overlay = _solid(2, (0, 0, 255, 255), 4)
    ranges = {"r_range": (150, 255), "g_range": (150, 255)}

    strict = legacy.conditional_overlay(base, overlay, color_mode="strict", **ranges)
    # strict: no pixel has both channels in range -> nothing is applied
    np.testing.assert_array_equal(strict[..., :3], base)

    loose = legacy.conditional_overlay(base, overlay, color_mode="loose", **ranges)
    # loose: each pixel satisfies at least one range -> both are painted
    np.testing.assert_array_equal(loose[0, 0, :3], (0, 0, 255))
    np.testing.assert_array_equal(loose[0, 1, :3], (0, 0, 255))

    only_red = legacy.conditional_overlay(base, overlay, r_range=(150, 255))
    np.testing.assert_array_equal(only_red[0, 0, :3], (0, 0, 255))
    np.testing.assert_array_equal(only_red[0, 1, :3], (50, 200, 50))


def test_conditional_overlay_combines_threshold_and_range():
    base = np.zeros((2, 2, 3), np.uint8)
    base[0, 0] = (200, 50, 50)  # dark and red
    base[1, 1] = (200, 50, 50)  # same color, still dark
    overlay = _solid(2, (0, 255, 0, 255), 4)
    out = legacy.conditional_overlay(base, overlay, brightness_threshold=101, r_range=(150, 255))
    # both dark red pixels pass the threshold and the red range
    np.testing.assert_array_equal(out[0, 0, :3], (0, 255, 0))
    np.testing.assert_array_equal(out[1, 1, :3], (0, 255, 0))
    # untouched pixels keep the base color
    np.testing.assert_array_equal(out[0, 1, :3], (0, 0, 0))


def test_conditional_overlay_blue_range_masks_by_b_channel():
    base = np.zeros((2, 2, 3), np.uint8)
    base[0, 0] = (50, 50, 200)  # blue pixel
    base[0, 1] = (200, 50, 50)  # red pixel
    overlay = _solid(2, (0, 255, 0, 255), 4)

    out = legacy.conditional_overlay(base, overlay, b_range=(150, 255))
    np.testing.assert_array_equal(out[0, 0, :3], (0, 255, 0))  # blue is in range
    np.testing.assert_array_equal(out[0, 1, :3], (200, 50, 50))  # red is not


def test_conditional_overlay_blends_with_overlay_alpha():
    base = _solid(2, (100, 0, 0), 3)
    overlay = _solid(2, (0, 200, 0, 128), 4)
    out = legacy.conditional_overlay(base, overlay)
    # alpha 128: (1 - 128/255) * base + (128/255) * overlay, truncated to uint8
    np.testing.assert_array_equal(out[0, 0], (49, 100, 0, 255))


def test_conditional_overlay_accepts_pil_and_gray_base():
    base_pil = Image.fromarray(_solid(2, (10, 10, 10), 3))
    overlay_pil = Image.fromarray(_solid(2, (0, 255, 0, 255), 4))
    out = legacy.conditional_overlay(base_pil, overlay_pil, brightness_threshold=100)
    assert (out[..., :3] == (0, 255, 0)).all()

    gray = np.array([[0, 255], [0, 0]], np.uint8)  # 2D base
    out2 = legacy.conditional_overlay(gray, overlay_pil, brightness_threshold=100)
    np.testing.assert_array_equal(out2[0, 0, :3], (0, 255, 0))  # value 0 is dark
    np.testing.assert_array_equal(out2[0, 1, :3], (255, 255, 255))  # 255 is bright


# --- segment_and_color --------------------------------------------------------


@pytest.fixture
def gradient_png(tmp_path):
    """A lossless PNG of a 16x16 RGB gradient plus the original array."""
    rgb = fixtures.rgb_gradient(16)
    path = tmp_path / "gradient.png"
    assert cv.imwrite(str(path), cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
    return path, rgb


def test_segment_and_color_composes_every_cluster_back(gradient_png):
    path, rgb = gradient_png
    composed, masks, subimages = legacy.segment_and_color(
        str(path),
        n_colors=3,
        use_superpixels=True,
        n_superpixels=16,
        random_state=0,
        show_result=True,
    )

    assert composed.shape == (16, 16, 3)
    assert len(masks) == 3 and len(subimages) == 3

    coverage = np.zeros((16, 16), np.uint32)
    for mask in masks:
        assert mask.shape == (16, 16) and mask.dtype == np.uint8
        assert set(np.unique(mask)) <= {0, 1}
        coverage += mask
    np.testing.assert_array_equal(coverage, np.ones((16, 16), np.uint32))  # partition

    for mask, subimage in zip(masks, subimages, strict=True):
        assert subimage.shape == (16, 16, 3)
        inside = mask == 1
        np.testing.assert_array_equal(subimage[inside], rgb[inside])
        assert (subimage[~inside] == 0).all()

    # all clusters selected and no recoloring: composition restores the original
    np.testing.assert_array_equal(composed, rgb)


def test_segment_and_color_resize_and_no_superpixels(gradient_png):
    path, _ = gradient_png
    composed, masks, subimages = legacy.segment_and_color(
        str(path),
        n_colors=2,
        resize=True,
        target_res=8,
        use_superpixels=False,
        random_state=0,
    )
    assert composed.shape == (8, 8, 3)  # shorter side resized to target_res
    assert masks[0].shape == (8, 8) and masks[1].shape == (8, 8)
    assert all(subimage.shape == (8, 8, 3) for subimage in subimages)


def test_segment_and_color_selected_clusters_compose_a_subset(gradient_png):
    path, rgb = gradient_png
    composed, masks, _ = legacy.segment_and_color(
        str(path),
        n_colors=4,
        use_superpixels=False,
        random_state=0,
        selected_clusters=[1],
        show_result=False,
    )
    assert (masks[1] == 0).any() and (masks[1] == 1).any()  # a real subset
    inside = masks[1] == 1
    np.testing.assert_array_equal(composed[inside], rgb[inside])
    assert (composed[~inside] == 0).all()  # unselected clusters stay black


def test_segment_and_color_modular_effect_is_deterministic(gradient_png):
    path, _ = gradient_png
    kwargs = dict(n_colors=3, use_superpixels=False, random_state=0, selected_clusters=[0, 2])
    plain, _, _ = legacy.segment_and_color(str(path), **kwargs)

    np.random.seed(11)
    first, masks, _ = legacy.segment_and_color(str(path), apply_modular_effect=True, **kwargs)
    np.random.seed(11)
    second, _, _ = legacy.segment_and_color(str(path), apply_modular_effect=True, **kwargs)
    np.testing.assert_array_equal(first, second)  # seeded -> reproducible

    selection = (masks[0] == 1) | (masks[2] == 1)
    assert (first[~selection] == 0).all()  # only selected clusters are composed
    assert not np.array_equal(first[selection], plain[selection])  # recolored


def test_segment_and_color_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"missing\.png"):
        legacy.segment_and_color(str(tmp_path / "missing.png"), n_colors=2, use_superpixels=False)
