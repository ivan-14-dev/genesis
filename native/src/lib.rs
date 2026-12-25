//! `genesis._rs`: optional Rust kernels for GENESIS.
//!
//! Every function here has a pure-Python reference in the `genesis` package, which stays the specification:
//! `genesis.rs` self-tests this module against it before use and falls back to Python on any failure.

mod expr;
mod value;

use std::sync::Arc;

use num_bigint::BigInt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use expr::{Node, Prog};
use value::{Op, Val};

/// An `Expr` compiled once; kept on the expression so later calls skip the conversion.
#[pyclass(frozen, module = "genesis._rs")]
struct Program {
    prog: Arc<Prog>,
}

#[pymethods]
impl Program {
    /// Number of compiled nodes (an `if_eq` constant is folded into its node).
    fn __len__(&self) -> usize {
        self.prog.nodes.len()
    }
}

fn to_val(ob: &Bound<'_, PyAny>) -> PyResult<Option<Val>> {
    if ob.is_none() {
        return Ok(None);
    }
    if let Ok(s) = ob.extract::<i128>() {
        return Ok(Some(Val::S(s)));
    }
    Ok(Some(Val::from_big(ob.extract::<BigInt>()?)))
}

fn to_py(py: Python<'_>, v: Option<Val>) -> PyObject {
    match v {
        None => py.None(),
        Some(Val::S(s)) => s.into_pyobject(py).map(|o| o.into_any().unbind()).unwrap_or_else(|_| py.None()),
        Some(Val::B(b)) => b.into_pyobject(py).map(|o| o.into_any().unbind()).unwrap_or_else(|_| py.None()),
    }
}

fn op_of(name: &str) -> Option<Op> {
    match name {
        "add" => Some(Op::Add),
        "sub" => Some(Op::Sub),
        "mul" => Some(Op::Mul),
        "mod" => Some(Op::Mod),
        _ => None,
    }
}

fn walk(e: &Bound<'_, PyAny>, p: &mut Prog, depth: usize) -> PyResult<usize> {
    if depth > 10_000 {
        return Err(PyValueError::new_err("expression too deep"));
    }
    let op_ob = e.getattr("op")?;
    let op = op_ob.downcast::<PyString>()?.to_str()?;
    let node = match op {
        "var" => {
            let name: String = e.getattr("value")?.extract()?;
            Node::Var(p.var_index(&name))
        }
        "const" => Node::Const(to_val(&e.getattr("value")?)?),
        "if_eq" => {
            let args: Vec<Bound<'_, PyAny>> = e.getattr("args")?.extract()?;
            if args.len() != 4 {
                return Err(PyValueError::new_err("if_eq takes 4 arguments"));
            }
            let q = walk(&args[0], p, depth + 1)?;
            // Python reads `c.value` directly (no evaluation); a non-constant c has value None.
            let c = to_val(&args[1].getattr("value")?)?;
            let a = walk(&args[2], p, depth + 1)?;
            let b = walk(&args[3], p, depth + 1)?;
            Node::IfEq(q, c, a, b)
        }
        other => {
            let op = op_of(other).ok_or_else(|| PyValueError::new_err(format!("unknown operator {other:?}")))?;
            let args: Vec<Bound<'_, PyAny>> = e.getattr("args")?.extract()?;
            if args.len() != 2 {
                return Err(PyValueError::new_err("binary operator takes 2 arguments"));
            }
            let a = walk(&args[0], p, depth + 1)?;
            let b = walk(&args[1], p, depth + 1)?;
            Node::Bin(op, a, b)
        }
    };
    p.nodes.push(node);
    Ok(p.nodes.len() - 1)
}

/// Compile a `genesis.expressions.Expr`.
#[pyfunction]
fn compile(expr: &Bound<'_, PyAny>) -> PyResult<Program> {
    let mut p = Prog::default();
    walk(expr, &mut p, 0)?;
    Ok(Program { prog: Arc::new(p) })
}

fn rows_of(rows: &[Vec<Bound<'_, PyAny>>], width: usize) -> PyResult<Vec<Vec<Option<Val>>>> {
    rows.iter()
        .map(|r| {
            if r.len() != width {
                return Err(PyValueError::new_err("every row needs one value per name"));
            }
            r.iter().map(to_val).collect()
        })
        .collect()
}

/// For each program, the number of rows whose value differs from `ys` (a `None` value differs), stopping past
/// `limits[i]` like `expressions.count_mismatches`. `rows[j][k]` is the value of `names[k]` (None: absent).
#[pyfunction]
#[pyo3(signature = (programs, names, rows, ys, exact, limits))]
fn mismatches(
    programs: Vec<PyRef<'_, Program>>,
    names: Vec<String>,
    rows: Vec<Vec<Bound<'_, PyAny>>>,
    ys: Vec<Bound<'_, PyAny>>,
    exact: bool,
    limits: Vec<Option<i64>>,
) -> PyResult<Vec<i64>> {
    if ys.len() != rows.len() || limits.len() != programs.len() {
        return Err(PyValueError::new_err("rows/ys or programs/limits differ in length"));
    }
    let rows = rows_of(&rows, names.len())?;
    let ys: Vec<Option<Val>> = ys.iter().map(to_val).collect::<PyResult<_>>()?;
    Ok(programs
        .iter()
        .zip(limits)
        .map(|(p, limit)| {
            let cols = p.prog.columns(&names);
            let mut bad = 0i64;
            for (row, y) in rows.iter().zip(&ys) {
                if p.prog.eval(row, &cols, exact) != *y {
                    bad += 1;
                    if limit.is_some_and(|l| bad > l) {
                        break;
                    }
                }
            }
            bad
        })
        .collect())
}

/// Value of each program on one row (`row[k]` = value of `names[k]`), as Python ints or None.
#[pyfunction]
fn evaluate(
    py: Python<'_>,
    programs: Vec<PyRef<'_, Program>>,
    names: Vec<String>,
    row: Vec<Bound<'_, PyAny>>,
    exact: bool,
) -> PyResult<Vec<PyObject>> {
    if row.len() != names.len() {
        return Err(PyValueError::new_err("the row needs one value per name"));
    }
    let row: Vec<Option<Val>> = row.iter().map(to_val).collect::<PyResult<_>>()?;
    Ok(programs
        .iter()
        .map(|p| to_py(py, p.prog.eval(&row, &p.prog.columns(&names), exact)))
        .collect())
}

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Program>()?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    m.add_function(wrap_pyfunction!(mismatches, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    m.add("ABI", 1)?;
    Ok(())
}
