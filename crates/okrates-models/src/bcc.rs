//! Periodic body-centred cubic lattice topology in half-lattice (`a/2`) integer coordinates.

use std::error::Error;
use std::fmt;

/// Nearest-neighbour displacements in `a/2` units, ordered so `DISPLACEMENTS[7 - d] == -DISPLACEMENTS[d]`.
pub const DISPLACEMENTS: [[i64; 3]; 8] = [
    [-1, -1, -1],
    [-1, -1, 1],
    [-1, 1, -1],
    [-1, 1, 1],
    [1, -1, -1],
    [1, -1, 1],
    [1, 1, -1],
    [1, 1, 1],
];

/// Second-nearest-neighbour displacements in `a/2` units.
pub const SECOND_DISPLACEMENTS: [[i64; 3]; 6] = [
    [-2, 0, 0],
    [2, 0, 0],
    [0, -2, 0],
    [0, 2, 0],
    [0, 0, -2],
    [0, 0, 2],
];

/// Periodic BCC lattice with precomputed 1NN (`8`) and 2NN (`6`) neighbour tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BccLattice {
    cells: [usize; 3],
    neighbors: Vec<[usize; 8]>,
    second_neighbors: Vec<[usize; 6]>,
}

impl BccLattice {
    pub(crate) fn checked_site_count(cells: [usize; 3]) -> Result<usize, LatticeError> {
        if cells.iter().any(|&dimension| dimension < 2) {
            return Err(LatticeError::TooSmall { cells });
        }
        let max_axis = (i64::MAX as usize) / 2;
        2_usize
            .checked_mul(cells[0])
            .and_then(|n| n.checked_mul(cells[1]))
            .and_then(|n| n.checked_mul(cells[2]))
            .filter(|&n| u32::try_from(n).is_ok() && cells.iter().all(|&d| d <= max_axis))
            .ok_or(LatticeError::TooLarge { cells })
    }

    /// Requires at least 2 conventional cells per axis and `2 * lx * ly * lz <= u32::MAX`.
    pub fn new(cells: [usize; 3]) -> Result<Self, LatticeError> {
        let site_count = Self::checked_site_count(cells)?;

        let mut neighbors = Vec::new();
        let mut second_neighbors = Vec::new();
        if neighbors.try_reserve_exact(site_count).is_err()
            || second_neighbors.try_reserve_exact(site_count).is_err()
        {
            return Err(LatticeError::TooLarge { cells });
        }

        let mut lattice = Self {
            cells,
            neighbors,
            second_neighbors,
        };
        for site in 0..site_count {
            let position = lattice.position(site);
            let neighbors = std::array::from_fn(|direction| {
                let target = std::array::from_fn(|axis| {
                    (position[axis] + DISPLACEMENTS[direction][axis])
                        .rem_euclid(2 * cells[axis] as i64)
                });
                lattice
                    .site_at(target)
                    .expect("BCC neighbour positions share parity")
            });
            lattice.neighbors.push(neighbors);
            let second = std::array::from_fn(|direction| {
                let target = std::array::from_fn(|axis| {
                    position[axis] + SECOND_DISPLACEMENTS[direction][axis]
                });
                lattice
                    .site_at(target)
                    .expect("second-neighbour positions share parity")
            });
            lattice.second_neighbors.push(second);
        }
        Ok(lattice)
    }

    pub fn cells(&self) -> [usize; 3] {
        self.cells
    }

    pub fn site_count(&self) -> usize {
        2 * self.cells[0] * self.cells[1] * self.cells[2]
    }

    /// # Panics
    ///
    /// Panics if `site >= self.site_count()` or `direction >= 8`.
    pub fn neighbor(&self, site: usize, direction: usize) -> usize {
        self.neighbors[site][direction]
    }

    /// # Panics
    ///
    /// Panics if `site >= self.site_count()`.
    pub fn neighbors(&self, site: usize) -> &[usize; 8] {
        &self.neighbors[site]
    }

    /// With `cells[axis] == 2`, the `-2` and `+2` second neighbours on that axis coincide.
    ///
    /// # Panics
    ///
    /// Panics if `site >= self.site_count()`.
    pub fn second_neighbors(&self, site: usize) -> &[usize; 6] {
        &self.second_neighbors[site]
    }

    /// Site coordinates in `a/2` units.
    pub fn position(&self, site: usize) -> [i64; 3] {
        let [lx, ly, lz] = self.cells;
        let cells_per_sublattice = lx * ly * lz;
        let sublattice = site / cells_per_sublattice;
        let within_sublattice = site % cells_per_sublattice;
        let i = within_sublattice / (ly * lz);
        let j = (within_sublattice / lz) % ly;
        let k = within_sublattice % lz;
        [
            (2 * i + sublattice) as i64,
            (2 * j + sublattice) as i64,
            (2 * k + sublattice) as i64,
        ]
    }

    /// Wraps `position` (`a/2` units) into the periodic box; returns `None` if coordinates do not share parity.
    pub fn site_at(&self, position: [i64; 3]) -> Option<usize> {
        let wrapped: [i64; 3] =
            std::array::from_fn(|axis| position[axis].rem_euclid(2 * self.cells[axis] as i64));
        let sublattice = wrapped[0].rem_euclid(2);
        if wrapped[1].rem_euclid(2) != sublattice || wrapped[2].rem_euclid(2) != sublattice {
            return None;
        }

        let i = ((wrapped[0] - sublattice) / 2) as usize;
        let j = ((wrapped[1] - sublattice) / 2) as usize;
        let k = ((wrapped[2] - sublattice) / 2) as usize;
        let [lx, ly, lz] = self.cells;
        Some(((sublattice as usize * lx + i) * ly + j) * lz + k)
    }
}

/// Supercell dimension bounds failure when constructing a [`BccLattice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatticeError {
    TooSmall { cells: [usize; 3] },
    TooLarge { cells: [usize; 3] },
}

impl fmt::Display for LatticeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooSmall { cells } => {
                write!(
                    f,
                    "BCC cell dimensions must all be at least 2, got {cells:?}"
                )
            }
            Self::TooLarge { cells } => {
                write!(
                    f,
                    "BCC cell dimensions exceed addressable capacity: {cells:?}"
                )
            }
        }
    }
}

impl Error for LatticeError {}

#[cfg(test)]
mod tests {
    use super::{BccLattice, DISPLACEMENTS, LatticeError};

    #[test]
    fn rejects_small_or_overflowing_cells() {
        for cells in [[1, 2, 2], [2, 1, 2], [2, 2, 1], [2, 2, 0]] {
            assert_eq!(
                BccLattice::new(cells).unwrap_err(),
                LatticeError::TooSmall { cells }
            );
        }
        for cells in [[usize::MAX, 2, 2], [1 << 30, 1 << 30, 2]] {
            assert_eq!(
                BccLattice::new(cells).unwrap_err(),
                LatticeError::TooLarge { cells }
            );
        }
    }

    #[test]
    fn rejects_site_counts_exceeding_u32_before_allocating() {
        assert_eq!(
            BccLattice::checked_site_count([2, 3, 357_913_941]),
            Ok(4_294_967_292)
        );
        let oversized = [[65536, 16384, 2], [65536, 65536, 6], [2, 3, 357_913_942]];
        for cells in oversized {
            assert_eq!(
                BccLattice::checked_site_count(cells),
                Err(LatticeError::TooLarge { cells })
            );
        }
        for cells in oversized {
            assert_eq!(
                BccLattice::new(cells).unwrap_err(),
                LatticeError::TooLarge { cells }
            );
        }
    }

    #[test]
    fn site_count() {
        for (cells, expected) in [([2, 2, 2], 16), ([3, 3, 3], 54), ([2, 3, 4], 48)] {
            assert_eq!(BccLattice::new(cells).unwrap().site_count(), expected);
        }
    }

    #[test]
    fn topology_invariants() {
        for cells in [[2, 2, 2], [2, 3, 4], [5, 5, 5]] {
            let lattice = BccLattice::new(cells).unwrap();
            let mut in_degree = vec![0; lattice.site_count()];

            for site in 0..lattice.site_count() {
                let position = lattice.position(site);
                let neighbors = lattice.neighbors(site);
                for direction in 0..8 {
                    let neighbor = neighbors[direction];
                    assert_ne!(neighbor, site);
                    assert!(!neighbors[..direction].contains(&neighbor));
                    in_degree[neighbor] += 1;

                    let expected_position = std::array::from_fn(|axis| {
                        (position[axis] + DISPLACEMENTS[direction][axis])
                            .rem_euclid(2 * cells[axis] as i64)
                    });
                    assert_eq!(lattice.position(neighbor), expected_position);

                    let opposite = 7 - direction;
                    assert_eq!(lattice.neighbor(neighbor, opposite), site);
                }
            }

            assert!(in_degree.iter().all(|&count| count == 8));
        }
    }

    #[test]
    fn explicit_wrap() {
        let lattice = BccLattice::new([2, 3, 4]).unwrap();
        let start = lattice.site_at([0, 0, 0]).unwrap();
        let wrapped = lattice.site_at([3, 5, 7]).unwrap();

        assert_eq!(lattice.neighbor(start, 0), wrapped);
        assert_eq!(lattice.neighbor(wrapped, 7), start);
    }

    #[test]
    fn position_roundtrip() {
        let lattice = BccLattice::new([2, 3, 4]).unwrap();
        for site in 0..lattice.site_count() {
            assert_eq!(lattice.site_at(lattice.position(site)), Some(site));
        }
        assert_eq!(lattice.site_at([0, 0, 1]), None);
        assert_eq!(lattice.site_at([-2, 6, 9]), lattice.site_at([2, 0, 1]));
    }
}
