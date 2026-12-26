# Algorithms and performance

## Where the responsibilities lie

The engine operates on events and rates. Reusable components supply
graph topology, lattice geometry, hopping rules or reaction stoichiometry.
An application chooses physical parameters, initial conditions, measurement
windows and a reference experiment. A useful test of reuse is whether the
same component still makes sense after replacing the physical system.

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/step-loop.svg
```

```{raw} html
<figcaption>One kinetic Monte Carlo step. u and v are independent uniform draws;
if no event can fire (R = 0) the trajectory is absorbed. Grid observers sample the
occupied state up to the new clock before the transition is applied. Schematic.</figcaption></figure>
```

## Choosing a catalog

| Catalog | Work per step | Good starting point |
|---|---|---|
| `DirectCatalog` | Enumerate and prefix-sum $M$ events in $O(M)$, binary-search in $O(\log M)$ | Small systems or global rate changes |
| `SumTreeCatalog` | Descend in $O(\log M)$ and refresh $k$ leaves in $O(k\log M)$ | Many stable slots with local changes |

These costs exclude model-specific rate evaluation and the work of
finding affected slots. Build the tree once, with one leaf per slot.
Each internal node stores the sum of its children. Descend left if the
target lies below the left sum. Otherwise subtract that sum and descend
right. After a change, recompute affected ancestors from their children.
Test [incremental updates](../custom-models/index.md) against a fresh catalog.

```{raw} html
<figure class="ok-figure">
```

```{raw} html
:file: ../_generated/sum-tree.svg
```

```{raw} html
<figcaption>Selection in a sum tree over eight rates with R = 20 and v = 0.55, so
the target is T = vR = 11. The highlighted path ends at the same leaf a linear scan
of cumulative rates finds (i = 5). Worked example; the numbers are computed by
site/figures/diagrams.py.</figcaption></figure>
```

## Precision and reproducibility

In binary64, adding 1 to $2^{54}$ rounds back to $2^{54}$. In sequential
prefix sums, event order can therefore erase a small interval. A tree may group
rare events before combining them with a large sibling, but placement
still matters. Two correct implementations need not produce identical
paths when rounding changes a boundary. The compensated clock retains
low-order time increments separately. It cannot recover a lost event.

## Measure before optimizing

```bash
cargo run --release --locked --example catalog_scaling
cargo run --release --locked --example application_benchmark
```

The first isolates selection costs. The second includes model work.
Record compiler, hardware, thread count and event density. Sweep the
number of replicas and Rayon threads at fixed total work. A single
trajectory has sequential dependencies, while independent replicas
can run concurrently. Compare steps per second **and** simulated time
per wall-clock second when the total escape rate changes.
