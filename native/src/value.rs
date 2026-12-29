//! Integer values with the two semantics of `genesis/expressions.py` and `genesis/innate.py`.
//!
//! A value is an `i128` when it fits and a `BigInt` otherwise (never a `BigInt` that fits in `i128`), so the
//! common case never allocates. `exact` follows `expressions._exact` (results capped at `EXACT_BITS` bits);
//! the bounded semantics follow `innate.ARITHMETIC_PRIMITIVES` (|result| <= `VALUE_LIMIT`, except `mod`).

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{Signed, ToPrimitive};

pub const EXACT_BITS: u64 = 4096;
pub const VALUE_LIMIT: i128 = 1_000_000_000_000_000_000;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Val {
    S(i128),
    B(BigInt),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Mod,
}

impl Val {
    pub fn from_big(b: BigInt) -> Val {
        match b.to_i128() {
            Some(s) => Val::S(s),
            None => Val::B(b),
        }
    }

    pub fn to_big(&self) -> BigInt {
        match self {
            Val::S(s) => BigInt::from(*s),
            Val::B(b) => b.clone(),
        }
    }

    /// Python's `int.bit_length()`: bits of the magnitude, 0 for 0.
    pub fn bits(&self) -> u64 {
        match self {
            Val::S(s) => 128 - s.unsigned_abs().leading_zeros() as u64,
            Val::B(b) => b.bits(),
        }
    }

    fn is_positive(&self) -> bool {
        match self {
            Val::S(s) => *s > 0,
            Val::B(b) => b.is_positive(),
        }
    }

    fn in_limit(&self) -> bool {
        match self {
            Val::S(s) => (-VALUE_LIMIT..=VALUE_LIMIT).contains(s),
            Val::B(_) => false,
        }
    }
}

fn raw(op: Op, a: &Val, b: &Val) -> Val {
    if let (Val::S(x), Val::S(y)) = (a, b) {
        let r = match op {
            Op::Add => x.checked_add(*y),
            Op::Sub => x.checked_sub(*y),
            Op::Mul => x.checked_mul(*y),
            Op::Mod => Some(x.rem_euclid(*y)), // y > 0 here: Python's % has the divisor's sign
        };
        if let Some(v) = r {
            return Val::S(v);
        }
    }
    let (x, y) = (a.to_big(), b.to_big());
    Val::from_big(match op {
        Op::Add => x + y,
        Op::Sub => x - y,
        Op::Mul => x * y,
        Op::Mod => x.mod_floor(&y),
    })
}

/// `a - b` with no bound (Python's int subtraction).
pub fn raw_sub(a: &Val, b: &Val) -> Val {
    raw(Op::Sub, a, b)
}

/// `expressions._exact`.
pub fn exact(op: Op, a: &Val, b: &Val) -> Option<Val> {
    match op {
        Op::Mod => {
            if b.is_positive() {
                Some(raw(op, a, b))
            } else {
                None
            }
        }
        Op::Mul if a.bits() + b.bits() > EXACT_BITS + 1 => None,
        _ => {
            let v = raw(op, a, b);
            if v.bits() <= EXACT_BITS {
                Some(v)
            } else {
                None
            }
        }
    }
}

/// `innate.ARITHMETIC_PRIMITIVES[op].fn`.
pub fn bounded(op: Op, a: &Val, b: &Val) -> Option<Val> {
    match op {
        Op::Mod => {
            if b.is_positive() {
                Some(raw(op, a, b))
            } else {
                None
            }
        }
        _ => {
            if let (Val::S(x), Val::S(y)) = (a, b) {
                let r = match op {
                    Op::Add => x.checked_add(*y),
                    Op::Sub => x.checked_sub(*y),
                    _ => x.checked_mul(*y),
                };
                // An i128 overflow is far outside the limit.
                return r.filter(|v| (-VALUE_LIMIT..=VALUE_LIMIT).contains(v)).map(Val::S);
            }
            let v = raw(op, a, b);
            if v.in_limit() {
                Some(v)
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: i128) -> Val {
        Val::S(v)
    }

    #[test]
    fn python_modulo_and_bits() {
        assert_eq!(exact(Op::Mod, &s(-7), &s(3)), Some(s(2)));
        assert_eq!(exact(Op::Mod, &s(7), &s(0)), None);
        assert_eq!(exact(Op::Mod, &s(7), &s(-3)), None);
        assert_eq!(s(0).bits(), 0);
        assert_eq!(s(-8).bits(), 4);
        assert_eq!(s(i128::MIN).bits(), 128);
    }

    #[test]
    fn overflow_goes_to_bigint_and_back() {
        let big = exact(Op::Mul, &s(i128::MAX), &s(4)).unwrap();
        assert!(matches!(big, Val::B(_)));
        let back = exact(Op::Sub, &big, &exact(Op::Mul, &s(i128::MAX), &s(3)).unwrap()).unwrap();
        assert_eq!(back, s(i128::MAX));
    }

    #[test]
    fn exact_cap_and_bounded_limit() {
        let mut v = s(2);
        for _ in 0..12 {
            v = exact(Op::Mul, &v, &v).unwrap_or(s(0));
        }
        assert_eq!(v, s(0)); // 2^4096 has 4097 bits: refused, like _exact
        assert_eq!(bounded(Op::Add, &s(VALUE_LIMIT), &s(1)), None);
        assert_eq!(bounded(Op::Add, &s(VALUE_LIMIT), &s(0)), Some(s(VALUE_LIMIT)));
        assert_eq!(bounded(Op::Mul, &s(i128::MAX), &s(2)), None);
        let huge = Val::from_big(BigInt::from(10).pow(40));
        assert_eq!(bounded(Op::Mod, &huge, &s(7)), Some(s(4))); // 10^40 = 3^40 = 3^4 = 4 (mod 7)
    }
}
