"""Vision kernels in Rust give bit-identical results to the Python loops they replace."""
import random
import sys
from array import array

import pytest

from genesis import rs, vision
from genesis.environments import pixel_world


@pytest.fixture
def mod():
    rs.set_backend(None)
    rs._reset_for_tests()
    m = rs.module()
    if m is None:
        pytest.skip(f"Rust kernels not built: {rs.backend_info()['failure']}")
    return m


def _python(fn, *args):
    rs.set_backend("python")
    try:
        return fn(*args)
    finally:
        rs.set_backend(None)


def test_interpreter_sum_is_reproduced(mod):
    rng = random.Random(1)
    for _ in range(2000):
        p = rng.randint(1, 12)
        x = array("d", [rng.choice([rng.random(), rng.uniform(-1e8, 1e8), 1e16, -1e16, 1.0]) for _ in range(p)])
        proto = [rng.choice([rng.random(), 0.0, 1e-9, 3.3e7]) for _ in range(p)]
        want = sum((x[j] - proto[j]) ** 2 for j in range(p))
        got = mod.patch_errors(x.tobytes(), p, [0], proto, sys.version_info >= (3, 12))[0]
        assert got == want or (got != got and want != want)


def test_codes_errors_and_patches_match_python(mod):
    rng = random.Random(5)
    world = pixel_world.PixelCausalWorld(3)
    image = world.look({p: rng.randint(0, 2) for p in world.props}) if hasattr(world, "props") else None
    if image is None or "pixels" not in image:
        pytest.skip("pixel world API changed")
    rect = (0, 0, pixel_world.PANEL, pixel_world.PANEL)
    got_p = vision.panel_patches(image, rect)
    want_p = _python(vision.panel_patches, image, rect)
    assert got_p[1] == want_p[1] and got_p[0] == want_p[0]
    for kind in ("kmeans", "neural"):
        panels = [vision.panel_patches(world.look({p: rng.randint(0, 2) for p in world.props}), rect)
                  for _ in range(3)]
        reader = vision.VisualReader.fit(panels, kind, random.Random(2))
        x, n = panels[0]
        assert reader.code.codes(x, n) == _python(reader.code.codes, x, n)
        g, h = reader.glance(x, n), _python(reader.glance, x, n)
        assert (g.codes, g.hist, g.errors) == (h.codes, h.hist, h.errors)


def test_rendered_pixels_match_python(mod):
    for seed in range(4):
        a = pixel_world.PixelCausalWorld(seed)
        b = pixel_world.PixelCausalWorld(seed)
        state = {p: (i % 3) for i, p in enumerate(a.props)}
        got = a._image(state, random.Random(seed))
        want = _python(b._image, state, random.Random(seed))
        assert got == want


def test_quantisation_rounds_half_to_even(mod):
    vals = [k / 255.0 for k in range(-3, 260)] + [(k + 0.5) / 255.0 for k in range(-3, 260)] + [0.5 / 255, 2.5 / 255]
    side = 1
    for v in vals:
        want = bytes([max(0, min(255, int(round(v * 255))))])
        assert mod.compose_panels([[v]], side) == want
    with pytest.raises(ValueError):
        mod.compose_panels([[float("nan")]], 1)


def test_rendering_continues_the_python_stream(mod):
    """Same pixels and same stream afterwards: draws after the image are the same in both paths."""
    rng = random.Random(9)
    for seed in range(6):
        noise = rng.choice([0.0, 0.08, 0.3])
        a, b = pixel_world.PixelCausalWorld(seed, pixel_noise=noise), pixel_world.PixelCausalWorld(seed, pixel_noise=noise)
        ra, rb = random.Random(f"r{seed}"), random.Random(f"r{seed}")
        if seed % 2:  # start with a cached second Gaussian
            ra.gauss(0, 1)
            rb.gauss(0, 1)
        for _ in range(3):
            state = {p: rng.randint(-6, 6) for p in a.props}
            got = a._image(state, ra)
            want = _python(b._image, state, rb)
            assert got == want
            assert ra.getstate() == rb.getstate()
        assert [ra.random() for _ in range(5)] == [rb.random() for _ in range(5)]


def test_subclassed_or_odd_streams_use_python(mod):
    class Mine(random.Random):
        pass

    a, b = pixel_world.PixelCausalWorld(1), pixel_world.PixelCausalWorld(1)
    state = {p: 1 for p in a.props}
    assert a._image(state, Mine(4)) == _python(b._image, state, Mine(4))
