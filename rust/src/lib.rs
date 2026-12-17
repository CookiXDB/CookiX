//! Rust hot-path core: the geodesic traversal inner loop.
//!
//! Phase 15 of the roadmap. The Python engine's Dijkstra is already
//! settle-once with early exit — the algorithmic work is done — so this is a
//! constant-factor play: the same algorithm without per-node interpreter
//! overhead, `heapq` tuple boxing, or a `ReasoningStep` object allocated per
//! edge considered.
//!
//! **This must produce identical rankings to the Python implementation.** Not
//! "close" — identical, including tie order, or the parity battery fails and the
//! extension is not worth having. Two details make that true rather than
//! approximate:
//!
//! * The graph arrives as pre-resolved adjacency (indices, not strings), so the
//!   caller controls iteration order and Rust cannot reorder edges.
//! * Ties are broken by node index. That only matches Python — whose heap holds
//!   `(cost, node_id, ...)` and therefore compares id *strings* — if the caller
//!   assigns indices in lexicographic id order. The bridge in `rustcore.py` does
//!   exactly that; it is not an incidental detail, and getting it wrong silently
//!   reorders equal-cost results rather than failing loudly.
//! * Costs are compared bit-for-bit as `f64`, so no epsilon creeps in to reorder
//!   equal-cost paths.
//!
//! The scope is deliberately the inner loop and nothing else. Topological and
//! sheaf re-ranking stay in Python: they are numpy-bound, so moving them buys
//! nothing and would double the surface that has to stay in parity.

use pyo3::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// A heap entry ordered by (cost asc, node asc) — the Python tuple order.
#[derive(Debug)]
struct Entry {
    cost: f64,
    node: usize,
    /// Index into the caller's step arena, or usize::MAX for the anchor.
    parent: usize,
    hop: usize,
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}
impl Eq for Entry {}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; invert so the smallest cost pops first, which
        // is what heapq does. Compare cost first, then node, exactly as a Python
        // (cost, node) tuple would.
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.node.cmp(&self.node))
    }
}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Dijkstra with settle-once and early exit, over pre-resolved adjacency.
///
/// `adjacency[i]` is the out-edges of node `i` as `(target, weight, relation_id)`.
/// Returns, for each settled node: `(node, cost, hop, parent_entry)` where
/// `parent_entry` indexes the returned path-step list, so Python can rebuild the
/// `ReasoningStep` chain without Rust knowing what one is.
#[pyfunction]
#[pyo3(signature = (adjacency, anchor, max_hops, target=None, relation_chain=None))]
fn geodesic(
    adjacency: Vec<Vec<(usize, f64, usize)>>,
    anchor: usize,
    max_hops: usize,
    target: Option<usize>,
    relation_chain: Option<Vec<usize>>,
) -> PyResult<(Vec<(usize, f64, usize, usize)>, Vec<(usize, usize, usize)>)> {
    Ok(run_geodesic(&adjacency, anchor, max_hops, target, relation_chain))
}

/// The traversal itself. One implementation, two entry points, so the free
/// function and the resident `Graph` can never drift apart.
fn run_geodesic(
    adjacency: &[Vec<(usize, f64, usize)>],
    anchor: usize,
    max_hops: usize,
    target: Option<usize>,
    relation_chain: Option<Vec<usize>>,
) -> (Vec<(usize, f64, usize, usize)>, Vec<(usize, usize, usize)>) {
    let n = adjacency.len();
    let mut settled = vec![false; n];
    let mut best_cost = vec![f64::INFINITY; n];
    // Arena of (source, relation_id, target) steps; entries reference it by index.
    let mut steps: Vec<(usize, usize, usize)> = Vec::new();
    let mut out: Vec<(usize, f64, usize, usize)> = Vec::new();

    let mut heap = BinaryHeap::new();
    heap.push(Entry { cost: 0.0, node: anchor, parent: usize::MAX, hop: 0 });
    best_cost[anchor] = 0.0;

    while let Some(Entry { cost, node, parent, hop }) = heap.pop() {
        // Settle-once: the first pop of a node is already its minimum-cost path,
        // so stale re-pops are skipped rather than re-expanded.
        if settled[node] && node != anchor {
            continue;
        }
        if hop > 0 && node != anchor {
            settled[node] = true;
            out.push((node, cost, hop, parent));
            // Early exit: the first settle of the target is optimal.
            if Some(node) == target {
                break;
            }
        }
        if hop >= max_hops {
            continue;
        }
        let allowed = relation_chain
            .as_ref()
            .and_then(|chain| chain.get(hop).copied());

        for &(next, weight, relation) in &adjacency[node] {
            if let Some(want) = allowed {
                if relation != want {
                    continue;
                }
            }
            if settled[next] {
                continue;
            }
            let new_cost = cost + weight;
            // Strictly-better check, matching the Python guard: an equal cost does
            // not displace an existing candidate, which is what keeps tie order
            // identical between the two implementations.
            if best_cost[next] <= new_cost {
                continue;
            }
            best_cost[next] = new_cost;
            steps.push((node, relation, next));
            heap.push(Entry {
                cost: new_cost,
                node: next,
                parent: steps.len() - 1,
                hop: hop + 1,
            });
        }
    }
    (out, steps)
}

/// A graph held **in Rust**, traversed without re-crossing the FFI boundary.
///
/// This exists because the free `geodesic` function above is a trap at scale:
/// PyO3 converts its `Vec<Vec<(usize, f64, usize)>>` argument from Python on
/// every call, so the per-query cost is proportional to the whole graph while the
/// traversal itself only touches the frontier. Measured, that made the "fast"
/// path 1.5x *slower* than pure Python at 30k nodes — the conversion dwarfed the
/// work. Converting once and keeping the adjacency resident is the only shape in
/// which moving this loop to Rust can pay.
#[pyclass]
struct Graph {
    adjacency: Vec<Vec<(usize, f64, usize)>>,
}

#[pymethods]
impl Graph {
    #[new]
    fn new(adjacency: Vec<Vec<(usize, f64, usize)>>) -> Self {
        Graph { adjacency }
    }

    fn node_count(&self) -> usize {
        self.adjacency.len()
    }

    /// Traverse the resident graph. Same algorithm and tie-breaking as `geodesic`.
    #[pyo3(signature = (anchor, max_hops, target=None, relation_chain=None))]
    fn geodesic(
        &self,
        anchor: usize,
        max_hops: usize,
        target: Option<usize>,
        relation_chain: Option<Vec<usize>>,
    ) -> PyResult<(Vec<(usize, f64, usize, usize)>, Vec<(usize, usize, usize)>)> {
        Ok(run_geodesic(&self.adjacency, anchor, max_hops, target, relation_chain))
    }
}

#[pymodule]
fn cookix_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geodesic, m)?)?;
    m.add_class::<Graph>()?;
    m.add("__doc__", "Rust hot-path core for CookiX geodesic traversal")?;
    Ok(())
}
