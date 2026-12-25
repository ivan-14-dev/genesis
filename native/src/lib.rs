//! `genesis._rs`: optional Rust kernels for GENESIS.
//!
//! Every function here has a pure-Python reference in the `genesis` package, which stays the specification:
//! `genesis.rs` self-tests this module against it before use and falls back to Python on any failure.

mod expr;
mod pyrandom;
mod shape;
mod value;
mod vision;

use std::sync::Arc;

use num_bigint::BigInt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString, PyTuple};

use expr::{Node, Prog};
use shape::{SNode, Shape};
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

fn shape_walk(t: &Bound<'_, PyAny>, s: &mut Shape, depth: usize) -> PyResult<usize> {
    if depth > 1_000 {
        return Err(PyValueError::new_err("shape too deep"));
    }
    if let Ok(leaf) = t.downcast::<PyString>() {
        let node = match leaf.to_str()? {
            "V" => {
                s.n_vars += 1;
                SNode::V(s.n_vars - 1)
            }
            "C" => {
                s.n_consts += 1;
                SNode::C(s.n_consts - 1)
            }
            other => return Err(PyValueError::new_err(format!("bad shape leaf {other:?}"))),
        };
        s.nodes.push(node);
        return Ok(s.nodes.len() - 1);
    }
    let pair = t.downcast::<PyTuple>()?;
    if pair.len() != 2 {
        return Err(PyValueError::new_err("shape node must be (op, args)"));
    }
    let op: String = pair.get_item(0)?.extract()?;
    let args: Vec<Bound<'_, PyAny>> = pair.get_item(1)?.extract()?;
    let node = if op == "if_eq" {
        if args.len() != 4 {
            return Err(PyValueError::new_err("if_eq takes 4 arguments"));
        }
        let q = shape_walk(&args[0], s, depth + 1)?;
        let c_node = shape_walk(&args[1], s, depth + 1)?;
        let c = match s.nodes[c_node] {
            SNode::C(k) => Some(k),
            _ => None,
        };
        let a = shape_walk(&args[2], s, depth + 1)?;
        let b = shape_walk(&args[3], s, depth + 1)?;
        SNode::IfEq(q, c, a, b)
    } else {
        let op = op_of(&op).ok_or_else(|| PyValueError::new_err(format!("unknown operator {op:?}")))?;
        if args.len() != 2 {
            return Err(PyValueError::new_err("binary operator takes 2 arguments"));
        }
        let a = shape_walk(&args[0], s, depth + 1)?;
        let b = shape_walk(&args[1], s, depth + 1)?;
        SNode::Bin(op, a, b)
    };
    s.nodes.push(node);
    Ok(s.nodes.len() - 1)
}

/// Instances of a parsed shape (`expressions.parse_shape`) that explain all but `tol` rows, for the loop of
/// `RuleLearner._library_search`: `rows[j][k]` is the value of the k-th variable choice on row j, `consts` the
/// sorted constants. Returns `([(var_indices, const_indices, bias or None, n_bad)], evaluated)`.
#[pyfunction]
#[pyo3(signature = (tree, n_var_choices, rows, ys, consts, tol, fit_bias))]
fn shape_instances(
    py: Python<'_>,
    tree: &Bound<'_, PyAny>,
    n_var_choices: usize,
    rows: Vec<Vec<Bound<'_, PyAny>>>,
    ys: Vec<Bound<'_, PyAny>>,
    consts: Vec<Bound<'_, PyAny>>,
    tol: i64,
    fit_bias: bool,
) -> PyResult<(Vec<(Vec<usize>, Vec<usize>, PyObject, i64)>, u64)> {
    let mut s = Shape::default();
    shape_walk(tree, &mut s, 0)?;
    if let Some(SNode::IfEq(..)) = s.nodes.last() {
        let first_children_ok = match tree.downcast::<PyTuple>()?.get_item(1)?.extract::<Vec<Bound<'_, PyAny>>>() {
            Ok(a) => {
                a.len() == 4
                    && a[0].extract::<String>().is_ok_and(|v| v == "V")
                    && a[1].extract::<String>().is_ok_and(|v| v == "C")
            }
            Err(_) => false,
        };
        s.invalid_root = !first_children_ok;
    }
    if ys.len() != rows.len() {
        return Err(PyValueError::new_err("rows and ys differ in length"));
    }
    let rows = rows_of(&rows, n_var_choices)?;
    let ys: Vec<Option<Val>> = ys.iter().map(to_val).collect::<PyResult<_>>()?;
    if fit_bias && ys.iter().any(|y| y.is_none()) {
        return Err(PyValueError::new_err("a missing observation cannot be fitted"));
    }
    let consts: Vec<Val> = consts
        .iter()
        .map(|c| to_val(c)?.ok_or_else(|| PyValueError::new_err("constants must be integers")))
        .collect::<PyResult<_>>()?;
    let (hits, evaluated) = s.instances(&rows, &ys, n_var_choices, &consts, tol, fit_bias);
    Ok((hits.into_iter().map(|h| (h.vars, h.consts, to_py(py, h.bias), h.bad)).collect(), evaluated))
}

fn f64s(b: &[u8]) -> PyResult<Vec<f64>> {
    if b.len() % 8 != 0 {
        return Err(PyValueError::new_err("buffer is not a whole number of doubles"));
    }
    Ok(b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect())
}

fn f64_bytes<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_ne_bytes());
    }
    PyBytes::new(py, &out)
}

/// Nearest code of each row: `dots` = `array('d')` bytes of the `[n, len(norms)]` products.
#[pyfunction]
fn nearest_codes(norms: Vec<f64>, dots: &[u8], n: usize) -> PyResult<Vec<usize>> {
    let dots = f64s(dots)?;
    if norms.is_empty() || dots.len() != n * norms.len() {
        return Err(PyValueError::new_err("dots must hold n x len(norms) values"));
    }
    Ok(vision::argmin_rows(&norms, &dots, n))
}

/// Squared distance of each patch to its code's prototype (`patches`: `array('d')` bytes, `p` per patch).
#[pyfunction]
fn patch_errors(patches: &[u8], p: usize, codes: Vec<usize>, prototypes: Vec<f64>, compensated: bool) -> PyResult<Vec<f64>> {
    let x = f64s(patches)?;
    if p == 0 || x.len() < codes.len() * p || codes.iter().any(|&c| (c + 1) * p > prototypes.len()) {
        return Err(PyValueError::new_err("patches, codes and prototypes do not fit"));
    }
    Ok(vision::patch_errors(&x, p, &codes, &prototypes, compensated))
}

/// `vision.panel_patches` as `array('d')` bytes plus the patch count.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn panel_patches<'py>(
    py: Python<'py>,
    pixels: &[u8],
    width: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    k: usize,
) -> PyResult<(Bound<'py, PyBytes>, usize)> {
    if k == 0 || w < k || h < k || x0 + w > width || (y0 + h) * width > pixels.len() {
        return Err(PyValueError::new_err("rectangle outside the image"));
    }
    let out = vision::panel_patches(pixels, width, x0, y0, w, h, k);
    Ok((f64_bytes(py, &out), (h + 1 - k) * (w + 1 - k)))
}

/// Grey-8 image of panels drawn side by side (each `side` x `side`, row-major intensities).
#[pyfunction]
fn compose_panels<'py>(py: Python<'py>, panels: Vec<Vec<f64>>, side: usize) -> PyResult<Bound<'py, PyBytes>> {
    let width = side * panels.len();
    let mut out = vec![0u8; width * side];
    for (k, panel) in panels.iter().enumerate() {
        if panel.len() != side * side {
            return Err(PyValueError::new_err("panel size"));
        }
        for y in 0..side {
            for x in 0..side {
                out[y * width + k * side + x] = vision::quantize(panel[y * side + x])
                    .ok_or_else(|| PyValueError::new_err("non-finite intensity"))?;
            }
        }
    }
    Ok(PyBytes::new(py, &out))
}

/// The panels of one `PixelCausalWorld` image, rendered on a `random.Random` stream given by its state
/// (`getstate()[1]` and `getstate()[2]`) and quantised like `_image`. Returns the grey-8 pixels, the new
/// state words and the cached Gaussian, for `setstate`.
#[pyfunction]
#[pyo3(signature = (values, state, gauss_next, noise, slots, slot, panel, max_distractors, plus, cross, ring))]
#[allow(clippy::too_many_arguments)]
fn render_image<'py>(
    py: Python<'py>,
    values: Vec<i64>,
    state: Vec<u64>,
    gauss_next: Option<f64>,
    noise: f64,
    slots: usize,
    slot: usize,
    panel: usize,
    max_distractors: i64,
    plus: Vec<(usize, usize)>,
    cross: Vec<(usize, usize)>,
    ring: Vec<(usize, usize)>,
) -> PyResult<(Bound<'py, PyBytes>, Vec<u64>, Option<f64>)> {
    if state.len() != 625 || state[624] > 624 || state[..624].iter().any(|&w| w > u32::MAX as u64) {
        return Err(PyValueError::new_err("not a Mersenne Twister state"));
    }
    let glyph_max = plus.iter().chain(&cross).chain(&ring).map(|&(a, b)| a.max(b)).max().unwrap_or(0);
    // A glyph starts at most 2 pixels into its slot; the last slot's glyph must stay inside the panel.
    if slots == 0 || max_distractors < 0 || (slots - 1) * slot + 2 + glyph_max >= panel {
        return Err(PyValueError::new_err("glyph layout does not fit the panel"));
    }
    let mut mt = [0u32; 624];
    for (m, w) in mt.iter_mut().zip(&state) {
        *m = *w as u32;
    }
    let mut rng = pyrandom::PyRandom { mt, index: state[624] as usize, gauss_next };
    let layout = vision::Layout { slots, slot, panel, max_distractors, plus, cross, ring };
    let mut panels = Vec::with_capacity(values.len());
    for &v in &values {
        panels.push(
            vision::render_panel(v, &mut rng, noise, &layout)
                .ok_or_else(|| PyValueError::new_err("too many glyphs for the panel"))?,
        );
    }
    let width = panel * panels.len();
    let mut out = vec![0u8; width * panel];
    for (k, img) in panels.iter().enumerate() {
        for y in 0..panel {
            for x in 0..panel {
                out[y * width + k * panel + x] =
                    vision::quantize(img[y * panel + x]).ok_or_else(|| PyValueError::new_err("non-finite intensity"))?;
            }
        }
    }
    let mut words: Vec<u64> = rng.mt.iter().map(|&w| w as u64).collect();
    words.push(rng.index as u64);
    Ok((PyBytes::new(py, &out), words, rng.gauss_next))
}

/// Value of one program on each row (`rows[j][k]` = value of `names[k]`), as Python ints or None.
#[pyfunction]
fn evaluate_rows(
    py: Python<'_>,
    program: PyRef<'_, Program>,
    names: Vec<String>,
    rows: Vec<Vec<Bound<'_, PyAny>>>,
    exact: bool,
) -> PyResult<Vec<PyObject>> {
    let rows = rows_of(&rows, names.len())?;
    let cols = program.prog.columns(&names);
    Ok(rows.iter().map(|r| to_py(py, program.prog.eval(r, &cols, exact))).collect())
}

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Program>()?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    m.add_function(wrap_pyfunction!(mismatches, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_rows, m)?)?;
    m.add_function(wrap_pyfunction!(shape_instances, m)?)?;
    m.add_function(wrap_pyfunction!(nearest_codes, m)?)?;
    m.add_function(wrap_pyfunction!(patch_errors, m)?)?;
    m.add_function(wrap_pyfunction!(panel_patches, m)?)?;
    m.add_function(wrap_pyfunction!(compose_panels, m)?)?;
    m.add_function(wrap_pyfunction!(render_image, m)?)?;
    m.add("ABI", 5)?;
    Ok(())
}
