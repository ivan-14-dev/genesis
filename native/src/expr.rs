//! Compiled form of `genesis.expressions.Expr` and its evaluation.
//!
//! An expression is flattened once into nodes in post-order (children before parents, root last); variables
//! are numbered in order of first appearance and bound to a row's columns at call time by name.

use crate::value::{bounded, exact, Op, Val};

#[derive(Clone, Debug)]
pub enum Node {
    Var(usize),
    Const(Option<Val>),
    Bin(Op, usize, usize),
    /// `if q == c then a else b`; `c` is `None` when the condition's second argument is not a constant, which
    /// Python compares as `qv == None`, i.e. never equal.
    IfEq(usize, Option<Val>, usize, usize),
}

#[derive(Clone, Debug, Default)]
pub struct Prog {
    pub nodes: Vec<Node>,
    pub vars: Vec<String>,
}

impl Prog {
    pub fn var_index(&mut self, name: &str) -> usize {
        match self.vars.iter().position(|v| v == name) {
            Some(i) => i,
            None => {
                self.vars.push(name.to_owned());
                self.vars.len() - 1
            }
        }
    }

    /// Value of the root on one row; `cols[k]` is the row column of variable `k` (None: absent from the row).
    pub fn eval(&self, row: &[Option<Val>], cols: &[Option<usize>], exact_mode: bool) -> Option<Val> {
        self.eval_at(self.nodes.len() - 1, row, cols, exact_mode)
    }

    fn eval_at(&self, i: usize, row: &[Option<Val>], cols: &[Option<usize>], ex: bool) -> Option<Val> {
        match &self.nodes[i] {
            Node::Var(k) => cols[*k].and_then(|c| row[c].clone()),
            Node::Const(c) => c.clone(),
            Node::IfEq(q, c, a, b) => {
                let qv = self.eval_at(*q, row, cols, ex)?;
                match c {
                    Some(cv) if *cv == qv => self.eval_at(*a, row, cols, ex),
                    _ => self.eval_at(*b, row, cols, ex),
                }
            }
            Node::Bin(op, a, b) => {
                let x = self.eval_at(*a, row, cols, ex)?;
                let y = self.eval_at(*b, row, cols, ex)?;
                if ex {
                    exact(*op, &x, &y)
                } else {
                    bounded(*op, &x, &y)
                }
            }
        }
    }

    /// Columns of this program's variables in a row laid out as `names`.
    pub fn columns(&self, names: &[String]) -> Vec<Option<usize>> {
        self.vars.iter().map(|v| names.iter().position(|n| n == v)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditional_and_missing_variable() {
        // if x == 2 then x * 3 else (y + 1)
        let mut p = Prog::default();
        let x = p.var_index("x");
        let y = p.var_index("y");
        p.nodes = vec![
            Node::Var(x),
            Node::Var(x),
            Node::Const(Some(Val::S(3))),
            Node::Bin(Op::Mul, 1, 2),
            Node::Var(y),
            Node::Const(Some(Val::S(1))),
            Node::Bin(Op::Add, 4, 5),
            Node::IfEq(0, Some(Val::S(2)), 3, 6),
        ];
        let names = vec!["y".to_string(), "x".to_string()];
        let cols = p.columns(&names);
        assert_eq!(p.eval(&[Some(Val::S(9)), Some(Val::S(2))], &cols, true), Some(Val::S(6)));
        assert_eq!(p.eval(&[Some(Val::S(9)), Some(Val::S(5))], &cols, true), Some(Val::S(10)));
        assert_eq!(p.eval(&[None, Some(Val::S(5))], &cols, true), None);
        let only_y = p.columns(&["y".to_string()]);
        assert_eq!(p.eval(&[Some(Val::S(1))], &only_y, true), None);
    }
}
