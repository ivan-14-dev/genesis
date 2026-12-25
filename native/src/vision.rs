//! Pixel loops of `genesis/vision.py` and `genesis/environments/pixel_world.py`.
//!
//! Each function reproduces the Python arithmetic operation for operation, so results are bit-identical:
//! squared differences are summed the way the running interpreter's `sum()` sums floats (compensated since
//! CPython 3.12, plain before), the code chosen is the first minimum as `row.index(min(row))` finds it, and
//! pixels are quantised with round-half-to-even like `round()`.

/// CPython's float `sum()`: Neumaier's compensated summation (3.12+) or plain left-to-right addition.
pub fn py_sum(values: impl Iterator<Item = f64>, compensated: bool) -> f64 {
    let mut f = 0.0f64;
    if !compensated {
        for x in values {
            f += x;
        }
        return f;
    }
    let mut c = 0.0f64;
    for x in values {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

extern "C" {
    fn pow(x: f64, y: f64) -> f64;
}

/// `(a - b) ** 2` as Python computes it: `float.__pow__` calls the C library's `pow(x, 2.0)`, which is not
/// always `x * x` to the last bit. The exponent goes through `black_box` so the compiler cannot rewrite the
/// call as a multiplication.
fn sq(a: f64, b: f64) -> f64 {
    // SAFETY: pow is the C library's pure function on two doubles.
    unsafe { pow(a - b, std::hint::black_box(2.0)) }
}

/// `[row.index(min(row)) for each row]` with `row[c] = norms[c] - 2.0 * dots[i * codes + c]`.
pub fn argmin_rows(norms: &[f64], dots: &[f64], n: usize, par: Option<&rayon::ThreadPool>) -> Vec<usize> {
    let codes = norms.len();
    let one = |i: usize| {
        let mut best = 0usize;
        let mut cur = norms[0] - 2.0 * dots[i * codes];
        for c in 1..codes {
            let v = norms[c] - 2.0 * dots[i * codes + c];
            if v < cur {
                cur = v;
                best = c;
            }
        }
        best
    };
    match par {
        Some(pool) => {
            use rayon::prelude::*;
            pool.install(|| (0..n).into_par_iter().map(one).collect())
        }
        None => (0..n).map(one).collect(),
    }
}

/// `[sum((patches[i*p+j] - proto[codes[i]][j]) ** 2 for j in range(p)) for i]`.
pub fn patch_errors(
    patches: &[f64],
    p: usize,
    codes: &[usize],
    protos: &[f64],
    compensated: bool,
    par: Option<&rayon::ThreadPool>,
) -> Vec<f64> {
    let one = |(i, &c): (usize, &usize)| {
        let x = &patches[i * p..(i + 1) * p];
        let q = &protos[c * p..(c + 1) * p];
        py_sum(x.iter().zip(q).map(|(a, b)| sq(*a, *b)), compensated)
    };
    match par {
        Some(pool) => {
            use rayon::prelude::*;
            pool.install(|| codes.par_iter().enumerate().map(one).collect())
        }
        None => codes.iter().enumerate().map(one).collect(),
    }
}

/// `vision.panel_patches`: all stride-1 `k`x`k` patches of one panel, intensities `b / 255.0`, row-major.
pub fn panel_patches(px: &[u8], width: usize, x0: usize, y0: usize, w: usize, h: usize, k: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity((h + 1 - k) * (w + 1 - k) * k * k);
    for y in 0..=(h - k) {
        for x in 0..=(w - k) {
            for r in 0..k {
                let start = (y0 + y + r) * width + x0 + x;
                out.extend(px[start..start + k].iter().map(|&b| b as f64 / 255.0));
            }
        }
    }
    out
}

/// `max(0, min(255, int(round(v * 255))))`; None for a non-finite value (Python raises).
pub fn quantize(v: f64) -> Option<u8> {
    let r = (v * 255.0).round_ties_even();
    if !r.is_finite() {
        return None;
    }
    Some(r.clamp(0.0, 255.0) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compensated_sum_differs_from_plain_where_python_does() {
        let v = [1e16, 1.0, -1e16];
        assert_eq!(py_sum(v.iter().copied(), false), 0.0);
        assert_eq!(py_sum(v.iter().copied(), true), 1.0); // sum([1e16, 1.0, -1e16]) == 1.0 on CPython 3.12+
    }

    #[test]
    fn first_minimum_and_rounding() {
        assert_eq!(argmin_rows(&[1.0, 0.0, 0.0], &[0.0, 0.0, 0.0], 1, None), vec![1]);
        assert_eq!(quantize(-0.3), Some(0));
        assert_eq!(quantize(2.0), Some(255));
        assert_eq!(quantize(f64::NAN), None);
    }
}
