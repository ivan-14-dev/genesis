//! Instances of a procedural-memory shape (the loop of `RuleLearner._library_search` that the C kernel in
//! `genesis/_search.c` does not cover: conditionals, and values beyond its range).
//!
//! A shape such as `if_eq(V,C,add(V,C),V)` has variable slots and constant slots numbered left to right, as
//! `expressions.fill_shape` fills them. Instances are enumerated in `itertools.product` order (variables
//! outer, constants inner) and evaluated with the bounded semantics of `Expr.evaluate`.

use std::collections::HashMap;

use crate::value::{bounded, raw_sub, Op, Val};

#[derive(Clone, Debug)]
pub enum SNode {
    V(usize),
    C(usize),
    Bin(Op, usize, usize),
    /// `c` is the constant slot of the condition, or None when the condition's second argument is not a
    /// constant (Python compares with a non-integer `.value`, which is never equal).
    IfEq(usize, Option<usize>, usize, usize),
}

#[derive(Clone, Debug, Default)]
pub struct Shape {
    pub nodes: Vec<SNode>,
    pub n_vars: usize,
    pub n_consts: usize,
    /// `fill_shape` returns None for every instance when the root is an `if_eq` whose condition is not
    /// `var == const`.
    pub invalid_root: bool,
}

pub struct Hit {
    pub vars: Vec<usize>,
    pub consts: Vec<usize>,
    pub bias: Option<Val>,
    pub bad: i64,
}

impl Shape {
    fn eval(&self, i: usize, row: &[Option<Val>], vs: &[usize], cs: &[Val]) -> Option<Val> {
        match &self.nodes[i] {
            SNode::V(k) => row[vs[*k]].clone(),
            SNode::C(k) => Some(cs[*k].clone()),
            SNode::IfEq(q, c, a, b) => {
                let qv = self.eval(*q, row, vs, cs)?;
                match c {
                    Some(k) if cs[*k] == qv => self.eval(*a, row, vs, cs),
                    _ => self.eval(*b, row, vs, cs),
                }
            }
            SNode::Bin(op, a, b) => {
                let x = self.eval(*a, row, vs, cs)?;
                let y = self.eval(*b, row, vs, cs)?;
                bounded(*op, &x, &y)
            }
        }
    }

    fn root(&self) -> usize {
        self.nodes.len() - 1
    }

    /// `rows[j][v]` = value of variable `v` on row j. Returns the instances with at most `tol` mismatches, in
    /// product order, and the number of instances evaluated as `_library_search` counts them. With `par`, the
    /// variable tuples are spread over threads; results are concatenated in product order, so they do not
    /// depend on the number of threads.
    #[allow(clippy::too_many_arguments)]
    pub fn instances(
        &self,
        rows: &[Vec<Option<Val>>],
        ys: &[Option<Val>],
        n_var_choices: usize,
        consts: &[Val],
        tol: i64,
        fit_bias: bool,
        par: Option<&rayon::ThreadPool>,
    ) -> (Vec<Hit>, u64) {
        if (self.n_consts > 0 && consts.is_empty()) || (self.n_vars > 0 && n_var_choices == 0) {
            return (Vec::new(), 0);
        }
        let mut tuples = Vec::new();
        let mut vs = vec![0usize; self.n_vars];
        loop {
            tuples.push(vs.clone());
            if !advance(&mut vs, n_var_choices) {
                break;
            }
        }
        let one = |vs: &Vec<usize>| self.instances_for(vs, rows, ys, consts, tol, fit_bias);
        let parts: Vec<(Vec<Hit>, u64)> = match par {
            Some(pool) => {
                use rayon::prelude::*;
                pool.install(|| tuples.par_iter().map(one).collect())
            }
            None => tuples.iter().map(one).collect(),
        };
        let mut hits = Vec::new();
        let mut evaluated = 0u64;
        for (h, e) in parts {
            hits.extend(h);
            evaluated += e;
        }
        (hits, evaluated)
    }

    /// The constants loop for one tuple of variables.
    fn instances_for(
        &self,
        vs: &[usize],
        rows: &[Vec<Option<Val>>],
        ys: &[Option<Val>],
        consts: &[Val],
        tol: i64,
        fit_bias: bool,
    ) -> (Vec<Hit>, u64) {
        let mut hits = Vec::new();
        let mut evaluated = 0u64;
        let mut ci = vec![0usize; self.n_consts];
        let mut cvals: Vec<Val> = Vec::with_capacity(self.n_consts);
        let root = self.root();
        let mut sig: Vec<Val> = Vec::with_capacity(rows.len());
        loop {
            cvals.clear();
            cvals.extend(ci.iter().map(|&k| consts[k].clone()));
            if fit_bias {
                if !self.invalid_root {
                    sig.clear();
                    let mut ok = true;
                    for row in rows {
                        match self.eval(root, row, vs, &cvals) {
                            Some(v) => sig.push(v),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        evaluated += 1;
                        if let Some(r) = majority_residual(ys, &sig) {
                            let mut bad = 0i64;
                            for (v, y) in sig.iter().zip(ys) {
                                if bounded(Op::Add, v, &r) != *y {
                                    bad += 1;
                                    if bad > tol {
                                        break;
                                    }
                                }
                            }
                            if bad <= tol {
                                hits.push(Hit { vars: vs.to_vec(), consts: ci.clone(), bias: Some(r), bad });
                            }
                        }
                    }
                }
            } else {
                evaluated += 1;
                if !self.invalid_root {
                    let mut bad = 0i64;
                    for (row, y) in rows.iter().zip(ys) {
                        if self.eval(root, row, vs, &cvals) != *y {
                            bad += 1;
                            if bad > tol {
                                break;
                            }
                        }
                    }
                    if bad <= tol {
                        hits.push(Hit { vars: vs.to_vec(), consts: ci.clone(), bias: None, bad });
                    }
                }
            }
            if !advance(&mut ci, consts.len()) {
                break;
            }
        }
        (hits, evaluated)
    }
}

/// Next tuple of `itertools.product(range(base), repeat=len)` (last position fastest); false when done.
fn advance(t: &mut [usize], base: usize) -> bool {
    for i in (0..t.len()).rev() {
        t[i] += 1;
        if t[i] < base {
            return true;
        }
        t[i] = 0;
    }
    false
}

/// `Counter(y - v for y, v in zip(ys, sig)).most_common(1)[0][0]`: the most frequent residual, the first one
/// met on a tie. A missing `y` cannot be subtracted (Python raises): None, and the caller skips.
fn majority_residual(ys: &[Option<Val>], sig: &[Val]) -> Option<Val> {
    let mut counts: HashMap<Val, (usize, usize)> = HashMap::new();
    for (i, (y, v)) in ys.iter().zip(sig).enumerate() {
        let r = raw_sub(y.as_ref()?, v);
        counts.entry(r).or_insert((0, i)).0 += 1;
    }
    counts.into_iter().max_by(|a, b| a.1 .0.cmp(&b.1 .0).then(b.1 .1.cmp(&a.1 .1))).map(|(r, _)| r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_order() {
        let mut t = vec![0, 0];
        let mut seen = vec![t.clone()];
        while advance(&mut t, 3) {
            seen.push(t.clone());
        }
        assert_eq!(seen.len(), 9);
        assert_eq!(seen[1], vec![0, 1]);
        assert_eq!(seen[3], vec![1, 0]);
        let mut e: Vec<usize> = vec![];
        assert!(!advance(&mut e, 3)); // repeat=0: a single empty tuple
    }

    #[test]
    fn majority_takes_the_first_on_ties() {
        let ys: Vec<Option<Val>> = [5, 7, 9, 9].iter().map(|&v| Some(Val::S(v))).collect();
        let sig: Vec<Val> = [4, 6, 7, 7].iter().map(|&v| Val::S(v)).collect();
        // residuals 1, 1, 2, 2: tie, the first met wins
        assert_eq!(majority_residual(&ys, &sig), Some(Val::S(1)));
    }
}
