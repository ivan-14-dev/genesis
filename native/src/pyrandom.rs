//! CPython's `random.Random` (Mersenne Twister MT19937), reproduced draw for draw.
//!
//! The state is exchanged with Python through `Random.getstate()` / `setstate()` (624 words, the position and
//! the cached second Gaussian), so a stream continued here and one continued in Python are the same stream.
//! Only the methods `pixel_world.render_panel` uses are implemented, with CPython's algorithms: `random()`
//! (53-bit `genrand_res53`), `getrandbits(k <= 32)`, `_randbelow`, `randint`, `sample(range(n), k)`,
//! `uniform` and `gauss`.

extern "C" {
    fn cos(x: f64) -> f64;
    fn sin(x: f64) -> f64;
    fn log(x: f64) -> f64;
}

const N: usize = 624;
const M: usize = 397;
const TWOPI: f64 = 2.0 * std::f64::consts::PI;

pub struct PyRandom {
    pub mt: [u32; N],
    pub index: usize,
    pub gauss_next: Option<f64>,
}

impl PyRandom {
    fn next_u32(&mut self) -> u32 {
        const MAG01: [u32; 2] = [0, 0x9908_b0df];
        if self.index >= N {
            for kk in 0..N {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[(kk + 1) % N] & 0x7fff_ffff);
                self.mt[kk] = self.mt[(kk + M) % N] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    pub fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }

    fn getrandbits(&mut self, k: u32) -> u64 {
        if k == 0 {
            return 0;
        }
        debug_assert!(k <= 32);
        (self.next_u32() >> (32 - k)) as u64
    }

    /// `_randbelow_with_getrandbits(n)`, n >= 1.
    pub fn randbelow(&mut self, n: u64) -> u64 {
        let k = 64 - n.leading_zeros();
        let mut r = self.getrandbits(k);
        while r >= n {
            r = self.getrandbits(k);
        }
        r
    }

    pub fn randint(&mut self, a: i64, b: i64) -> i64 {
        a + self.randbelow((b - a + 1) as u64) as i64
    }

    /// `sample(range(n), k)`.
    pub fn sample_range(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut setsize = 21usize;
        if k > 5 {
            // 4 ** ceil(log(k * 3, 4)); 3k is never a power of 4, so the ceiling is not on a rounding edge.
            let e = unsafe { log((k * 3) as f64) / log(4.0) }.ceil() as u32;
            setsize += 4usize.pow(e);
        }
        let mut result = Vec::with_capacity(k);
        if n <= setsize {
            let mut pool: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = self.randbelow((n - i) as u64) as usize;
                result.push(pool[j]);
                pool[j] = pool[n - i - 1];
            }
        } else {
            let mut selected = std::collections::HashSet::new();
            for _ in 0..k {
                let mut j = self.randbelow(n as u64) as usize;
                while selected.contains(&j) {
                    j = self.randbelow(n as u64) as usize;
                }
                selected.insert(j);
                result.push(j);
            }
        }
        result
    }

    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    pub fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let z = match self.gauss_next.take() {
            Some(z) => z,
            None => {
                let x2pi = self.random() * TWOPI;
                // SAFETY: C library functions on doubles, as math.log/cos/sin call them.
                let g2rad = (-2.0 * unsafe { log(1.0 - self.random()) }).sqrt();
                let z = unsafe { cos(x2pi) } * g2rad;
                self.gauss_next = Some(unsafe { sin(x2pi) } * g2rad);
                z
            }
        };
        mu + z * sigma
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded(seed: u32) -> PyRandom {
        // init_genrand (CPython seeds through init_by_array; this only checks the generator itself)
        let mut mt = [0u32; N];
        mt[0] = seed;
        for i in 1..N {
            mt[i] = 1_812_433_253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        PyRandom { mt, index: N, gauss_next: None }
    }

    #[test]
    fn reference_output_of_mt19937() {
        // First outputs of init_genrand(5489), the reference MT19937 sequence.
        let mut r = seeded(5489);
        assert_eq!(r.next_u32(), 3_499_211_612);
        assert_eq!(r.next_u32(), 581_869_302);
    }
}
