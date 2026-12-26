//! Validates the Fe–Cr single-vacancy model: detailed balance, barrier bounds,
//! conservation and equilibrium occupation.

// Pinned seeds and expected values were recorded with deprecated seed-only helpers
// (`random_state`, `random_sites`, `run_replicas`); keeping them keeps those results reproducible.
#![allow(deprecated)]

use std::collections::HashMap;

use okrates_core::ensemble::run_replicas;
use okrates_core::{KmcRng, Model, Simulation, Step};
use okrates_models::bcc::BccLattice;
use okrates_models::fecr::{Energetics, FeCrError, FeCrJump, FeCrModel, PairEnergetics, Species};

const ATTEMPT_FREQUENCY: f64 = 1e13;
const TEMPERATURE_K: f64 = 800.0;
const BASE: u64 = 80_000_000;
const INIT_OFFSET: u64 = 10_000_000;
const R: u64 = 10_000;
const ALPHA: f64 = 1e-6;

fn model(cells: [usize; 3]) -> FeCrModel<PairEnergetics> {
    FeCrModel::new(
        BccLattice::new(cells).unwrap(),
        PairEnergetics::illustrative(),
        ATTEMPT_FREQUENCY,
        TEMPERATURE_K,
    )
    .unwrap()
}

#[test]
fn detailed_balance_is_exact() {
    let model = model([3, 3, 3]);
    let kt = model.kt();
    for c in 0..20 {
        let state = model.random_state(11, 3000 + c).unwrap();
        for d in 0..8 {
            let e0 = model
                .energetics()
                .total_energy(model.lattice(), state.occupancy());
            let kf = model.rate(&state, d);
            let bf = model.barrier(&state, d);
            let target = model.lattice().neighbor(state.vacancy(), d);
            let local = model.energetics().exchange_delta(
                model.lattice(),
                state.occupancy(),
                state.vacancy(),
                target,
            );
            let mut after = state.clone();
            model.apply(&mut after, &FeCrJump { direction: d }).unwrap();
            let e1 = model
                .energetics()
                .total_energy(model.lattice(), after.occupancy());
            let kr = model.rate(&after, 7 - d);
            assert!(
                (local - (e1 - e0)).abs() <= 1e-9,
                "local {local} vs {}",
                e1 - e0
            );
            assert!(
                ((kf / kr).ln() + (e1 - e0) / kt).abs() <= 1e-9,
                "detailed balance violated at c={c} d={d}"
            );
            assert!(bf >= 0.0);
        }
    }
}

fn with_kra(atom: Species, kra: f64) -> PairEnergetics {
    let base = PairEnergetics::illustrative();
    let (fe, cr) = (base.kra(Species::Fe), base.kra(Species::Cr));
    match atom {
        Species::Fe => PairEnergetics::new(*base.pair(), kra, cr).unwrap(),
        _ => PairEnergetics::new(*base.pair(), fe, kra).unwrap(),
    }
}

fn build(energetics: PairEnergetics) -> Result<FeCrModel<PairEnergetics>, FeCrError> {
    FeCrModel::new(
        BccLattice::new([3, 3, 3]).unwrap(),
        energetics,
        ATTEMPT_FREQUENCY,
        TEMPERATURE_K,
    )
}

#[test]
fn barrier_bound_boundary() {
    for atom in [Species::Fe, Species::Cr] {
        let bound = PairEnergetics::illustrative().delta_bound(atom);
        assert!(build(with_kra(atom, bound / 2.0 + 1e-9)).is_ok());
        assert!(matches!(
            build(with_kra(atom, bound / 2.0 - 1e-9)),
            Err(FeCrError::NegativeBarrier { atom: a, .. }) if a == atom
        ));
    }
}

#[test]
fn barrier_bound_is_attained() {
    for atom in [Species::Fe, Species::Cr] {
        let base = PairEnergetics::illustrative();
        let bound = base.delta_bound(atom);
        let kra = bound / 2.0 + 1e-6;
        let model = build(with_kra(atom, kra)).unwrap();
        let pair = base.pair();
        let d =
            |s: Species| pair[atom.index()][s.index()] - pair[Species::Vacancy.index()][s.index()];
        let (s_max, s_min) = if d(Species::Fe) >= d(Species::Cr) {
            (Species::Fe, Species::Cr)
        } else {
            (Species::Cr, Species::Fe)
        };
        let lattice = model.lattice();
        let j = lattice.neighbor(0, 0);
        let mut occupancy = vec![Species::Fe; lattice.site_count()];
        // The minimum ΔE = 7·d(s_min) − 7·d(s_max) = −bound: weakest X-bonds
        // gained around the vacancy site, strongest lost around the atom site.
        for &k in lattice.neighbors(0) {
            occupancy[k] = s_min;
        }
        for &k in lattice.neighbors(j) {
            occupancy[k] = s_max;
        }
        occupancy[0] = Species::Vacancy;
        occupancy[j] = atom;
        let state = model.state(occupancy).unwrap();
        let barrier = model.barrier(&state, 0);
        assert!(
            (barrier - (kra - bound / 2.0)).abs() <= 1e-12,
            "{atom:?}: barrier {barrier}, expected {}",
            kra - bound / 2.0
        );
        assert!(barrier >= 0.0);
    }
}

#[test]
fn composition_is_conserved() {
    let model = model([3, 3, 3]);
    let state = model.random_state(11, 9).unwrap();
    let initial = state.counts();
    let mut sim = Simulation::new(model, state, 9);
    for _ in 0..5000 {
        assert!(matches!(sim.step().unwrap(), Step::Fired { .. }));
        assert_eq!(sim.state().counts(), initial);
        assert_eq!(sim.model().check_invariants(sim.state()), Ok(()));
    }
}

#[test]
fn chi2_quantile_matches_textbook() {
    for (df, alpha, expected) in [
        (1, 0.05, 3.841458820694124),
        (3, 0.05, 7.814727903251178),
        (3, 1e-6, 30.6648497062136),
    ] {
        let got = okrates_core::testing::chi2_upper_quantile(df, alpha);
        assert!(
            (got - expected).abs() <= 1e-6,
            "df {df}: {got} vs {expected}"
        );
    }
}

#[test]
fn tabulated_energetics_detailed_balance_and_missing_env_error() {
    use okrates_core::SimError;
    use okrates_models::tabulated::TabulatedEnergetics;
    use okrates_schema::{BarrierRecord, BarrierSet};

    let records = vec![
        BarrierRecord {
            id: "fe_asym".to_string(),
            migrating_species: "Fe".to_string(),
            env_key: "cr_atom=0,cr_vac=1".to_string(),
            forward_barrier_ev: 0.62,
            reverse_barrier_ev: 0.68,
            delta_energy_ev: -0.06,
            attempt_frequency_hz: 1.0e13,
            reverse_attempt_frequency_hz: None,
            barrier_std_ev: Some(0.01),
            temp_range_k: Some([300.0, 1200.0]),
            provenance: None,
        },
        BarrierRecord {
            id: "fe_default".to_string(),
            migrating_species: "Fe".to_string(),
            env_key: "*".to_string(),
            forward_barrier_ev: 0.65,
            reverse_barrier_ev: 0.65,
            delta_energy_ev: 0.0,
            attempt_frequency_hz: 1.0e13,
            reverse_attempt_frequency_hz: None,
            barrier_std_ev: None,
            temp_range_k: Some([300.0, 1200.0]),
            provenance: None,
        },
        BarrierRecord {
            id: "cr_default".to_string(),
            migrating_species: "Cr".to_string(),
            env_key: "*".to_string(),
            forward_barrier_ev: 0.58,
            reverse_barrier_ev: 0.58,
            delta_energy_ev: 0.0,
            attempt_frequency_hz: 1.2e13,
            reverse_attempt_frequency_hz: None,
            barrier_std_ev: None,
            temp_range_k: Some([300.0, 1200.0]),
            provenance: None,
        },
    ];
    let set = BarrierSet::new("test_fecr", 1e-9, records).unwrap();
    let energetics = TabulatedEnergetics::new(set).unwrap();
    let m = FeCrModel::new(
        BccLattice::new([3, 3, 3]).unwrap(),
        energetics,
        ATTEMPT_FREQUENCY,
        TEMPERATURE_K,
    )
    .unwrap();
    let kt = m.kt();
    let state = m.random_state(5, 77).unwrap();
    let nb0 = m.lattice().neighbor(state.vacancy(), 0);
    assert!(
        m.energetics()
            .total_energy(m.lattice(), state.occupancy())
            .is_nan()
    );
    assert!(
        m.energetics()
            .exchange_delta(m.lattice(), state.occupancy(), state.vacancy(), nb0)
            .is_nan()
    );
    assert!(
        m.energetics()
            .swap_delta(m.lattice(), state.occupancy(), 0, 1)
            .is_nan()
    );
    assert!(
        m.energetics()
            .swap_delta(m.lattice(), &[Species::Vacancy], 0, 1)
            .is_nan()
    );
    for d in 0..8 {
        let kf = m.rate(&state, d);
        let target = m.lattice().neighbor(state.vacancy(), d);
        let de = m.energetics().transition_delta_ev(
            m.lattice(),
            state.occupancy(),
            state.vacancy(),
            target,
        );
        let mut after = state.clone();
        m.apply(&mut after, &FeCrJump { direction: d }).unwrap();
        let kr = m.rate(&after, 7 - d);
        assert!(((kf / kr).ln() + de / kt).abs() <= 1e-12);
    }

    // Missing Cr record surfaces SimError::InvalidRate without panicking.
    let fe_only = BarrierSet::new(
        "fe_only",
        1e-9,
        vec![BarrierRecord {
            id: "fe_default".to_string(),
            migrating_species: "Fe".to_string(),
            env_key: "*".to_string(),
            forward_barrier_ev: 0.65,
            reverse_barrier_ev: 0.65,
            delta_energy_ev: 0.0,
            attempt_frequency_hz: 1.0e13,
            reverse_attempt_frequency_hz: None,
            barrier_std_ev: None,
            temp_range_k: None,
            provenance: None,
        }],
    )
    .unwrap();
    let incomplete = FeCrModel::new(
        BccLattice::new([2, 2, 2]).unwrap(),
        TabulatedEnergetics::new(fe_only).unwrap(),
        ATTEMPT_FREQUENCY,
        TEMPERATURE_K,
    )
    .unwrap();
    let mut occ = vec![Species::Cr; 16];
    occ[0] = Species::Vacancy;
    let init = incomplete.state(occ).unwrap();
    let mut sim = Simulation::new(incomplete, init.clone(), 1);
    assert!(matches!(sim.step(), Err(SimError::InvalidRate { .. })));
    assert_eq!(sim.state(), &init);
}

/// Runs `replicas` replicas started from the Boltzmann distribution and applies
/// a chi-square test to the occupation of energy groups at time `t_s`.
fn equilibrium_chi2(base_seed: u64, replicas: u64) {
    let model = model([2, 2, 2]);
    let kt = model.kt();
    let n = model.lattice().site_count();
    assert_eq!(n, 16);

    let mut states: Vec<Vec<Species>> = Vec::new();
    let mut index: HashMap<Vec<Species>, usize> = HashMap::new();
    for v in 0..n {
        let others: Vec<usize> = (0..n).filter(|&s| s != v).collect();
        for x in 0..others.len() {
            for y in x + 1..others.len() {
                let mut occupancy = vec![Species::Fe; n];
                occupancy[v] = Species::Vacancy;
                occupancy[others[x]] = Species::Cr;
                occupancy[others[y]] = Species::Cr;
                index.insert(occupancy.clone(), states.len());
                states.push(occupancy);
            }
        }
    }
    assert_eq!(states.len(), 1680);

    let energies: Vec<f64> = states
        .iter()
        .map(|o| model.energetics().total_energy(model.lattice(), o))
        .collect();
    let e_min = energies.iter().cloned().fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = energies.iter().map(|e| (-(e - e_min) / kt).exp()).collect();
    let z: f64 = weights.iter().sum();
    let pi: Vec<f64> = weights.iter().map(|w| w / z).collect();
    let mut cumulative = Vec::with_capacity(pi.len());
    let mut acc = 0.0;
    for p in &pi {
        acc += p;
        cumulative.push(acc);
    }

    // Classes of equal energy.
    let mut sorted = energies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut class_energies: Vec<f64> = Vec::new();
    for e in sorted {
        match class_energies.last() {
            Some(&first) if (e - first).abs() <= 1e-9 => {}
            _ => class_energies.push(e),
        }
    }
    let class_of = |e: f64| -> usize {
        class_energies
            .iter()
            .rposition(|&first| e >= first - 1e-9)
            .unwrap()
    };
    let mut class_prob = vec![0.0; class_energies.len()];
    let state_class: Vec<usize> = energies.iter().map(|&e| class_of(e)).collect();
    for (i, &c) in state_class.iter().enumerate() {
        class_prob[c] += pi[i];
    }

    // Groups with expected count at least 5.
    let r = replicas as f64;
    let mut class_group = vec![0_usize; class_prob.len()];
    let mut group_prob = vec![0.0];
    for (c, &p) in class_prob.iter().enumerate() {
        let g = group_prob.len() - 1;
        class_group[c] = g;
        group_prob[g] += p;
        if r * group_prob[g] >= 5.0 {
            group_prob.push(0.0);
        }
    }
    if r * group_prob.last().unwrap() < 5.0 {
        let last = group_prob.pop().unwrap();
        let g = group_prob.len() - 1;
        group_prob[g] += last;
        for group in class_group.iter_mut() {
            if *group > g {
                *group = g;
            }
        }
    }
    let groups = group_prob.len();
    let state_group: Vec<usize> = state_class.iter().map(|&c| class_group[c]).collect();

    let t_s = 1000.0 / (8.0 * ATTEMPT_FREQUENCY * (-0.60 / kt).exp());
    let results = run_replicas(base_seed, replicas, |_, seed| {
        let u = KmcRng::from_seed(seed + INIT_OFFSET).open01();
        let start = cumulative
            .iter()
            .position(|&c| u < c)
            .unwrap_or(cumulative.len() - 1);
        let state = model.state(states[start].clone()).unwrap();
        let mut sim = Simulation::new(model.clone(), state, seed);
        loop {
            let held = state_group[index[sim.state().occupancy()]];
            assert!(matches!(sim.step().unwrap(), Step::Fired { .. }));
            if sim.time() > t_s {
                return held;
            }
        }
    })
    .unwrap();

    let mut observed = vec![0_u64; groups];
    for replica in &results {
        observed[replica.value] += 1;
    }
    let mut chi2 = 0.0;
    for g in 0..groups {
        let expected = r * group_prob[g];
        chi2 += (observed[g] as f64 - expected).powi(2) / expected;
        println!("group {g}: observed {} expected {expected:.3}", observed[g]);
    }
    let df = groups - 1;
    let critical = okrates_core::testing::chi2_upper_quantile(df, ALPHA);
    println!("chi2={chi2:.6} df={df} critical={critical:.6} groups={groups} t_s={t_s:.6e}");
    assert!(chi2 <= critical, "chi2 = {chi2}, critical = {critical}");
}

#[test]
fn equilibrium_boltzmann_smoke() {
    equilibrium_chi2(81_000_000, 400);
}

#[test]
#[ignore = "full tier: statistical"]
fn equilibrium_matches_boltzmann() {
    equilibrium_chi2(BASE, R);
}

#[test]
fn imported_dft_temp_range_is_enforced_by_fecr_model() {
    use okrates_models::tabulated::TabulatedEnergetics;
    use okrates_schema::{import_aiida_qe_json, import_pymatgen_vasp_json};

    let vasp_json = r#"{
        "name": "vasp-fecr-window",
        "tolerance_ev": 1e-9,
        "tasks": [
            {
                "task_id": "fe-wildcard",
                "migrating_specie": "Fe",
                "env_key": "*",
                "image_energies_ev": [-10.0, -9.35, -10.0],
                "v0_hz": 1.0e13,
                "functional": "PBE",
                "temp_range_k": [500.0, 1100.0]
            },
            {
                "task_id": "cr-wildcard",
                "migrating_specie": "Cr",
                "env_key": "*",
                "image_energies_ev": [-10.0, -9.42, -10.0],
                "v0_hz": 1.05e13,
                "functional": "PBE"
            }
        ]
    }"#;
    let vasp_set = import_pymatgen_vasp_json(vasp_json).unwrap();
    let vasp_tab = TabulatedEnergetics::new(vasp_set).unwrap();
    let lattice = BccLattice::new([3, 3, 3]).unwrap();
    assert!(FeCrModel::new(lattice.clone(), vasp_tab.clone(), ATTEMPT_FREQUENCY, 500.0).is_ok());
    assert!(FeCrModel::new(lattice.clone(), vasp_tab.clone(), ATTEMPT_FREQUENCY, 773.0).is_ok());
    assert!(matches!(
        FeCrModel::new(lattice.clone(), vasp_tab, ATTEMPT_FREQUENCY, 300.0),
        Err(FeCrError::BarrierTable(msg)) if msg.contains("outside [500, 1100] K")
    ));

    let aiida_json = r#"{
        "workchain_uuid": "uuid-fecr",
        "name": "qe-fecr-window",
        "dft_functional": "PBEsol",
        "tolerance_ev": 1e-9,
        "paths": [
            {
                "label": "fe-wildcard",
                "species": "Fe",
                "env_key": "*",
                "forward_barrier_ev": 0.65,
                "reverse_barrier_ev": 0.65,
                "reaction_energy_ev": 0.0,
                "attempt_frequency_thz": 10.0,
                "barrier_uncertainty_ev": 0.01,
                "temp_range_k": [500.0, 1100.0]
            },
            {
                "label": "cr-wildcard",
                "species": "Cr",
                "env_key": "*",
                "forward_barrier_ev": 0.58,
                "reverse_barrier_ev": 0.58,
                "reaction_energy_ev": 0.0,
                "attempt_frequency_thz": 10.5,
                "barrier_uncertainty_ev": null
            }
        ]
    }"#;
    let aiida_set = import_aiida_qe_json(aiida_json).unwrap();
    let aiida_tab = TabulatedEnergetics::new(aiida_set).unwrap();
    assert!(FeCrModel::new(lattice.clone(), aiida_tab.clone(), ATTEMPT_FREQUENCY, 500.0).is_ok());
    assert!(FeCrModel::new(lattice.clone(), aiida_tab.clone(), ATTEMPT_FREQUENCY, 773.0).is_ok());
    assert!(matches!(
        FeCrModel::new(lattice, aiida_tab, ATTEMPT_FREQUENCY, 300.0),
        Err(FeCrError::BarrierTable(msg)) if msg.contains("outside [500, 1100] K")
    ));
}

#[test]
fn tabulated_cycle_consistency_distinguishes_driven_fallback_from_conservative_table() {
    use okrates_models::tabulated::TabulatedEnergetics;
    use okrates_schema::{BarrierRecord, BarrierSet};

    let lattice = BccLattice::new([3, 3, 3]).unwrap();
    // Closed 4-step rhombic vacancy loop [0,0,0] -> [1,1,1] -> [2,0,0] -> [1,-1,-1] -> [0,0,0].
    let v0 = lattice.site_at([0, 0, 0]).unwrap();
    let s1 = lattice.site_at([1, 1, 1]).unwrap();
    let s2 = lattice.site_at([2, 0, 0]).unwrap();
    let s3 = lattice.site_at([1, 5, 5]).unwrap();
    let dir_of = |from: usize, to: usize| {
        lattice
            .neighbors(from)
            .iter()
            .position(|&nb| nb == to)
            .unwrap()
    };
    let walk = [
        dir_of(v0, s1),
        dir_of(s1, s2),
        dir_of(s2, s3),
        dir_of(s3, v0),
    ];

    let mut occ = vec![Species::Fe; lattice.site_count()];
    occ[v0] = Species::Vacancy;
    occ[lattice.site_at([5, 1, 1]).unwrap()] = Species::Cr;
    occ[lattice.site_at([1, 5, 1]).unwrap()] = Species::Cr;
    occ[lattice.site_at([2, 2, 2]).unwrap()] = Species::Cr;

    // Partial table passing BarrierSet::validate() with wildcard fallback violates Kolmogorov's cycle criterion.
    let nonconservative = TabulatedEnergetics::new(
        BarrierSet::new(
            "driven_fallback",
            1e-9,
            vec![
                BarrierRecord {
                    id: "fe_01".to_string(),
                    migrating_species: "Fe".to_string(),
                    env_key: "cr_atom=0,cr_vac=1".to_string(),
                    forward_barrier_ev: 0.70,
                    reverse_barrier_ev: 0.60,
                    delta_energy_ev: 0.10,
                    attempt_frequency_hz: 1.0e13,
                    reverse_attempt_frequency_hz: None,
                    barrier_std_ev: None,
                    temp_range_k: None,
                    provenance: None,
                },
                BarrierRecord {
                    id: "fe_default".to_string(),
                    migrating_species: "Fe".to_string(),
                    env_key: "*".to_string(),
                    forward_barrier_ev: 0.65,
                    reverse_barrier_ev: 0.65,
                    delta_energy_ev: 0.0,
                    attempt_frequency_hz: 1.0e13,
                    reverse_attempt_frequency_hz: None,
                    barrier_std_ev: None,
                    temp_range_k: None,
                    provenance: None,
                },
                BarrierRecord {
                    id: "cr_default".to_string(),
                    migrating_species: "Cr".to_string(),
                    env_key: "*".to_string(),
                    forward_barrier_ev: 0.58,
                    reverse_barrier_ev: 0.58,
                    delta_energy_ev: 0.0,
                    attempt_frequency_hz: 1.0e13,
                    reverse_attempt_frequency_hz: None,
                    barrier_std_ev: None,
                    temp_range_k: None,
                    provenance: None,
                },
            ],
        )
        .unwrap(),
    )
    .unwrap();
    assert!(!nonconservative.is_globally_conservative(1e-9));
    let (cycle_de, cycle_ln) = nonconservative
        .cycle_log_rate_ratio(&lattice, &occ, &walk, 800.0)
        .unwrap();
    let kt = okrates_models::vacancy::BOLTZMANN_EV_PER_K * 800.0;
    assert!((cycle_de - 0.10).abs() <= 1e-14, "cycle_de={cycle_de}");
    assert!((cycle_ln + 0.10 / kt).abs() <= 1e-12, "cycle_ln={cycle_ln}");
    assert!((cycle_ln.exp() - 0.234_437_85).abs() <= 1e-6);

    // Non-closed walk is rejected cleanly.
    assert!(matches!(
        nonconservative.cycle_log_rate_ratio(&lattice, &occ, &walk[..3], 800.0),
        Err(FeCrError::BarrierTable(msg)) if msg.contains("does not close")
    ));

    // Complete 1NN pair table with delta_E(sp, ca, cv) = c_sp * (cv - ca) is globally conservative.
    let mut conservative_records = Vec::new();
    for (sp, e0, c_sp, nu) in [
        ("Fe", 0.65_f64, 0.02_f64, 1.0e13),
        ("Cr", 0.58, -0.015, 1.2e13),
    ] {
        for ca in 0..=7_u8 {
            for cv in ca..=7_u8 {
                let de = c_sp * (f64::from(cv) - f64::from(ca));
                conservative_records.push(BarrierRecord {
                    id: format!("{sp}_{ca}_{cv}"),
                    migrating_species: sp.to_string(),
                    env_key: format!("cr_atom={ca},cr_vac={cv}"),
                    forward_barrier_ev: e0 + 0.5 * de,
                    reverse_barrier_ev: e0 - 0.5 * de,
                    delta_energy_ev: de,
                    attempt_frequency_hz: nu,
                    reverse_attempt_frequency_hz: None,
                    barrier_std_ev: None,
                    temp_range_k: None,
                    provenance: None,
                });
            }
        }
    }
    let conservative = TabulatedEnergetics::new(
        BarrierSet::new("conservative_1nn", 1e-12, conservative_records).unwrap(),
    )
    .unwrap();
    assert!(conservative.is_globally_conservative(1e-12));
    let (cons_de, cons_ln) = conservative
        .cycle_log_rate_ratio(&lattice, &occ, &walk, 800.0)
        .unwrap();
    assert!(cons_de.abs() <= 1e-14, "cons_de={cons_de}");
    assert!(cons_ln.abs() <= 1e-13, "cons_ln={cons_ln}");

    // Large barrier difference (> 709 k_B T) where `kf / kr` overflows `f64` must still yield
    // finite `kf.ln() - kr.ln()` on a closed walk when both `kf` and `kr` are finite positive.
    let stiff = TabulatedEnergetics::new(
        BarrierSet::new(
            "stiff_ratio",
            1e-12,
            vec![
                BarrierRecord {
                    id: "fe_stiff".to_string(),
                    migrating_species: "Fe".to_string(),
                    env_key: "cr_atom=1,cr_vac=2".to_string(),
                    forward_barrier_ev: 0.05,
                    reverse_barrier_ev: 6.25,
                    delta_energy_ev: -6.20,
                    attempt_frequency_hz: 1.0e13,
                    reverse_attempt_frequency_hz: None,
                    barrier_std_ev: None,
                    temp_range_k: None,
                    provenance: None,
                },
                BarrierRecord {
                    id: "fe_default".to_string(),
                    migrating_species: "Fe".to_string(),
                    env_key: "*".to_string(),
                    forward_barrier_ev: 0.65,
                    reverse_barrier_ev: 0.65,
                    delta_energy_ev: 0.0,
                    attempt_frequency_hz: 1.0e13,
                    reverse_attempt_frequency_hz: None,
                    barrier_std_ev: None,
                    temp_range_k: None,
                    provenance: None,
                },
                BarrierRecord {
                    id: "cr_default".to_string(),
                    migrating_species: "Cr".to_string(),
                    env_key: "*".to_string(),
                    forward_barrier_ev: 0.58,
                    reverse_barrier_ev: 0.58,
                    delta_energy_ev: 0.0,
                    attempt_frequency_hz: 1.0e13,
                    reverse_attempt_frequency_hz: None,
                    barrier_std_ev: None,
                    temp_range_k: None,
                    provenance: None,
                },
            ],
        )
        .unwrap(),
    )
    .unwrap();
    let stiff_model = FeCrModel::new(lattice.clone(), stiff.clone(), 1.0e13, 100.0).unwrap();
    let mut stiff_state = stiff_model.state(occ.clone()).unwrap();
    let kf_stiff = stiff_model.rate(&stiff_state, walk[0]);
    stiff_model
        .apply(&mut stiff_state, &FeCrJump { direction: walk[0] })
        .unwrap();
    let kr_stiff = stiff_model.rate(&stiff_state, 7 - walk[0]);
    assert!(kf_stiff.is_finite() && kf_stiff > 0.0);
    assert!(kr_stiff.is_finite() && kr_stiff > 0.0);
    assert!((kf_stiff / kr_stiff).is_infinite());
    let (stiff_de, stiff_ln) = stiff
        .cycle_log_rate_ratio(&lattice, &occ, &[walk[0], 7 - walk[0]], 100.0)
        .unwrap();
    assert!(stiff_de.abs() <= 1e-14, "stiff_de={stiff_de}");
    assert!(
        stiff_ln.is_finite() && stiff_ln.abs() <= 1e-11,
        "stiff_ln={stiff_ln}"
    );
}

/// Environment key of a mixed tabulated table used by the parity and pin tests.
#[derive(Clone, Copy, PartialEq)]
enum MixedKey {
    Full(u8, u8, u8),
    Pair(u8, u8),
    Saddle(u8),
    Wildcard,
}

/// `(species, key, forward_ev, reverse_ev, delta_ev, attempt_hz)` entries mixing all four key
/// kinds; complementary keys are never both present, so each entry is its own record.
fn mixed_table_entries() -> Vec<(Species, MixedKey, f64, f64, f64, f64)> {
    let reachable = |cs: u8, ca: u8, cv: u8| {
        ca.saturating_sub(4) + cv.saturating_sub(4) <= cs && cs <= ca.min(3) + cv.min(3)
    };
    let mut out = Vec::new();
    for (sp, full_mod, pair_mod, saddles, wildcard, nu) in [
        (Species::Fe, 0_u8, 0_u8, &[0_u8, 2, 4][..], true, 1.0e13),
        (Species::Cr, 1, 1, &[1, 3][..], false, 1.2e13),
    ] {
        for cs in 0..=6_u8 {
            for ca in 0..=7_u8 {
                for cv in ca..=7_u8 {
                    if reachable(cs, ca, cv) && (cs + 2 * ca + cv) % 3 == full_mod {
                        let de = if ca == cv {
                            0.0
                        } else {
                            0.01 * f64::from(cv - ca) + 0.002 * f64::from(cs)
                        };
                        let ef = 0.70 + 0.01 * f64::from(cs) + 0.003 * f64::from(ca);
                        let hz = nu * (1.0 + 0.01 * f64::from(cs));
                        out.push((sp, MixedKey::Full(cs, ca, cv), ef, ef - de, de, hz));
                    }
                }
            }
        }
        for ca in 0..=7_u8 {
            for cv in ca..=7_u8 {
                if (ca + cv) % 2 == pair_mod {
                    let de = 0.007 * f64::from(cv - ca);
                    let ef = 0.65 + 0.004 * f64::from(ca);
                    out.push((sp, MixedKey::Pair(ca, cv), ef, ef - de, de, nu * 1.05));
                }
            }
        }
        for &cs in saddles {
            let ef = 0.62 + 0.01 * f64::from(cs);
            out.push((sp, MixedKey::Saddle(cs), ef, ef, 0.0, nu * 0.95));
        }
        if wildcard {
            out.push((sp, MixedKey::Wildcard, 0.66, 0.66, 0.0, nu));
        }
    }
    out
}

fn mixed_tabulated() -> okrates_models::tabulated::TabulatedEnergetics {
    use okrates_schema::{BarrierRecord, BarrierSet};
    let records = mixed_table_entries()
        .into_iter()
        .enumerate()
        .map(|(i, (sp, key, ef, er, de, hz))| BarrierRecord {
            id: format!("r{i}"),
            migrating_species: sp.name().to_string(),
            env_key: match key {
                MixedKey::Full(cs, ca, cv) => format!("cr_saddle={cs},cr_atom={ca},cr_vac={cv}"),
                MixedKey::Pair(ca, cv) => format!("cr_atom={ca},cr_vac={cv}"),
                MixedKey::Saddle(cs) => format!("cr_saddle={cs}"),
                MixedKey::Wildcard => "*".to_string(),
            },
            forward_barrier_ev: ef,
            reverse_barrier_ev: er,
            delta_energy_ev: de,
            attempt_frequency_hz: hz,
            reverse_attempt_frequency_hz: None,
            barrier_std_ev: None,
            temp_range_k: None,
            provenance: None,
        })
        .collect();
    okrates_models::tabulated::TabulatedEnergetics::new(
        BarrierSet::new("mixed", 1e-12, records).unwrap(),
    )
    .unwrap()
}

/// Documented lookup precedence (module docs of `tabulated`), evaluated by linear scan:
/// returns `(barrier_ev, delta_ev, attempt_hz)`.
fn mixed_reference(sp: Species, cs: u8, ca: u8, cv: u8) -> Option<(f64, f64, f64)> {
    let entries = mixed_table_entries();
    let find = |key: MixedKey| {
        entries
            .iter()
            .find(|e| e.0 == sp && e.1 == key)
            .map(|&(_, _, ef, er, de, hz)| (ef, er, de, hz))
    };
    let fwd = |(ef, _, de, hz): (f64, f64, f64, f64)| (ef, de, hz);
    let rev = |(_, er, de, hz): (f64, f64, f64, f64)| (er, -de, hz);
    find(MixedKey::Full(cs, ca, cv))
        .map(fwd)
        .or_else(|| {
            (ca != cv)
                .then(|| find(MixedKey::Full(cs, cv, ca)).map(rev))
                .flatten()
        })
        .or_else(|| find(MixedKey::Pair(ca, cv)).map(fwd))
        .or_else(|| {
            (ca != cv)
                .then(|| find(MixedKey::Pair(cv, ca)).map(rev))
                .flatten()
        })
        .or_else(|| find(MixedKey::Saddle(cs)).map(fwd))
        .or_else(|| find(MixedKey::Wildcard).map(fwd))
}

/// Every reachable `(cs, ca, cv)` environment of both jumping species, along all 8 jump
/// directions, resolves bit-exactly to the documented precedence over the table records.
#[test]
fn tabulated_lookup_matches_documented_precedence_on_every_reachable_environment() {
    let lattice = BccLattice::new([3, 3, 3]).unwrap();
    let tab = mixed_tabulated();
    let v = lattice.site_at([0, 0, 0]).unwrap();
    let mut checked = 0;
    for dir in 0..8 {
        let a = lattice.neighbor(v, dir);
        let split = |center: usize, other: usize| -> (Vec<usize>, Vec<usize>) {
            lattice
                .neighbors(center)
                .iter()
                .copied()
                .filter(|&k| k != other)
                .partition(|k| lattice.second_neighbors(other).contains(k))
        };
        let (sa, na) = split(a, v);
        let (sv, nv) = split(v, a);
        assert_eq!([sa.len(), na.len(), sv.len(), nv.len()], [3, 4, 3, 4]);
        for jumper in [Species::Fe, Species::Cr] {
            for xs_a in 0..=3 {
                for xn_a in 0..=4 {
                    for xs_v in 0..=3 {
                        for xn_v in 0..=4 {
                            let mut occ = vec![Species::Fe; lattice.site_count()];
                            for &k in sa[..xs_a].iter().chain(&na[..xn_a]) {
                                occ[k] = Species::Cr;
                            }
                            for &k in sv[..xs_v].iter().chain(&nv[..xn_v]) {
                                occ[k] = Species::Cr;
                            }
                            occ[v] = Species::Vacancy;
                            occ[a] = jumper;
                            let (cs, ca, cv) = (xs_a + xs_v, xs_a + xn_a, xs_v + xn_v);
                            let want = mixed_reference(jumper, cs as u8, ca as u8, cv as u8);
                            let got = (
                                tab.barrier(&lattice, &occ, v, a),
                                tab.transition_delta_ev(&lattice, &occ, v, a),
                                tab.jump_attempt_frequency(&lattice, &occ, v, a),
                            );
                            match want {
                                Some((b, de, hz)) => {
                                    assert_eq!(
                                        got.0.to_bits(),
                                        b.to_bits(),
                                        "{dir} {cs} {ca} {cv}"
                                    );
                                    assert_eq!(
                                        got.1.to_bits(),
                                        de.to_bits(),
                                        "{dir} {cs} {ca} {cv}"
                                    );
                                    assert_eq!(got.2.map(f64::to_bits), Some(hz.to_bits()));
                                }
                                None => {
                                    assert!(got.0.is_nan() && got.1.is_nan() && got.2.is_none());
                                }
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(checked, 8 * 2 * 400);
}

fn fnv1a(hash: u64, word: u64) -> u64 {
    (hash ^ word).wrapping_mul(0x0000_0100_0000_01b3)
}

/// Bit-level pin of the tabulated barrier, delta and attempt-frequency lookups over random
/// alloys (table lookups only, so the digest is target-independent).
#[test]
fn tabulated_lookup_bits_are_pinned() {
    let lattice = BccLattice::new([4, 4, 4]).unwrap();
    let tab = mixed_tabulated();
    let helper = model([4, 4, 4]);
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    for (n_cr, seed) in [(13_usize, 1_u64), (40, 2), (64, 3), (100, 4), (120, 5)] {
        for rep in 0..20 {
            let state = helper
                .random_state(n_cr, 50_000 + 100 * seed + rep)
                .unwrap();
            let (occ, v) = (state.occupancy(), state.vacancy());
            for &a in lattice.neighbors(v) {
                let hz = tab.jump_attempt_frequency(&lattice, occ, v, a);
                for word in [
                    tab.barrier(&lattice, occ, v, a).to_bits(),
                    tab.transition_delta_ev(&lattice, occ, v, a).to_bits(),
                    hz.map_or(u64::MAX, f64::to_bits),
                ] {
                    digest = fnv1a(digest, word);
                }
            }
        }
    }
    println!("tabulated_lookup_bits digest {digest}");
    assert_eq!(digest, TABULATED_LOOKUP_DIGEST);
}

const TABULATED_LOOKUP_DIGEST: u64 = 14321071090381780083;

/// A complete conservative `cr_saddle`-resolved table over exactly the 256 geometrically
/// reachable BCC `(cs, ca, cv)` shells (cs-dependent KRA, `c_sp != 0`) is globally
/// conservative, with or without a symmetric `"*"` fallback that unreachable asymmetric shells
/// would hit; a non-conservative reachable shell is still detected.
#[test]
fn tabulated_conservative_check_covers_exactly_the_reachable_shells() {
    use okrates_models::tabulated::TabulatedEnergetics;
    use okrates_schema::{BarrierRecord, BarrierSet};

    let reachable = |cs: u8, ca: u8, cv: u8| {
        ca.saturating_sub(4) + cv.saturating_sub(4) <= cs && cs <= ca.min(3) + cv.min(3)
    };
    let record = |sp: &str, key: String, base: f64, de: f64, nu: f64| BarrierRecord {
        id: format!("{sp}:{key}"),
        migrating_species: sp.to_string(),
        env_key: key,
        forward_barrier_ev: base + 0.5 * de,
        reverse_barrier_ev: base - 0.5 * de,
        delta_energy_ev: de,
        attempt_frequency_hz: nu,
        reverse_attempt_frequency_hz: None,
        barrier_std_ev: None,
        temp_range_k: None,
        provenance: None,
    };
    let mut records = Vec::new();
    let mut shells = 0;
    for (sp, e0, kra_cs, c_sp, nu) in [
        ("Fe", 0.65_f64, 0.011_f64, 0.02_f64, 1.0e13),
        ("Cr", 0.58, -0.007, -0.015, 1.2e13),
    ] {
        for ca in 0..=7_u8 {
            for cv in 0..=7_u8 {
                for cs in (0..=6_u8).filter(|&cs| reachable(cs, ca, cv)) {
                    shells += 1;
                    if cv >= ca {
                        let de = c_sp * (f64::from(cv) - f64::from(ca));
                        let key = format!("cr_saddle={cs},cr_atom={ca},cr_vac={cv}");
                        records.push(record(sp, key, e0 + kra_cs * f64::from(cs), de, nu));
                    }
                }
            }
        }
    }
    assert_eq!(shells, 2 * 256);
    let build = |records: Vec<BarrierRecord>| {
        TabulatedEnergetics::new(BarrierSet::new("reachable", 1e-12, records).unwrap()).unwrap()
    };
    assert!(build(records.clone()).is_globally_conservative(1e-12));

    let mut with_wildcard = records.clone();
    with_wildcard.push(record("Fe", "*".to_string(), 0.65, 0.0, 1.0e13));
    with_wildcard.push(record("Cr", "*".to_string(), 0.58, 0.0, 1.2e13));
    assert!(build(with_wildcard).is_globally_conservative(1e-12));

    let key = "cr_saddle=1,cr_atom=0,cr_vac=1";
    let shell = records
        .iter()
        .position(|r| r.migrating_species == "Fe" && r.env_key == key);
    records[shell.unwrap()] = record("Fe", key.to_string(), 0.661, 0.03, 1.0e13);
    assert!(!build(records).is_globally_conservative(1e-12));
}

/// `k_B T` underflowing to zero is rejected; at `T = 10 K` (Boltzmann factor below
/// `f64::MIN_POSITIVE`) the rate is evaluated in log space, bit-equal to `vacancy::jump_rate`,
/// instead of underflowing to zero; in the normal range it is the direct product.
#[test]
fn rate_uses_log_space_below_boltzmann_underflow_and_rejects_zero_kt() {
    use okrates_models::vacancy::jump_rate;
    let lattice = BccLattice::new([3, 3, 3]).unwrap();
    let flat = || PairEnergetics::new([[0.0; 3]; 3], 0.65, 0.65).unwrap();
    assert_eq!(
        FeCrModel::new(lattice.clone(), flat(), ATTEMPT_FREQUENCY, 1e-320).unwrap_err(),
        FeCrError::Temperature(1e-320)
    );
    let cold = FeCrModel::new(lattice.clone(), flat(), ATTEMPT_FREQUENCY, 10.0).unwrap();
    let state = cold.random_state(5, 3).unwrap();
    let expected = jump_rate(ATTEMPT_FREQUENCY, 0.65, 10.0).unwrap();
    assert!(expected > 0.0 && expected < f64::MIN_POSITIVE);
    let warm = FeCrModel::new(lattice, flat(), ATTEMPT_FREQUENCY, TEMPERATURE_K).unwrap();
    let direct = ATTEMPT_FREQUENCY * (-0.65 / warm.kt()).exp();
    for d in 0..8 {
        assert_eq!(cold.barrier(&state, d), 0.65);
        assert_eq!(
            cold.rate(&state, d).to_bits(),
            expected.to_bits(),
            "dir {d}"
        );
        assert_eq!(warm.rate(&state, d).to_bits(), direct.to_bits(), "dir {d}");
    }
}

#[test]
fn tabulated_direct_queries_reject_small_lattice_when_saddle_shell_is_used() {
    use okrates_models::tabulated::TabulatedEnergetics;
    use okrates_schema::{BarrierRecord, BarrierSet};

    let rec = |id: &str, sp: &str, env_key: &str| BarrierRecord {
        id: id.to_string(),
        migrating_species: sp.to_string(),
        env_key: env_key.to_string(),
        forward_barrier_ev: 0.65,
        reverse_barrier_ev: 0.65,
        delta_energy_ev: 0.0,
        attempt_frequency_hz: 1.0e13,
        reverse_attempt_frequency_hz: None,
        barrier_std_ev: None,
        temp_range_k: None,
        provenance: None,
    };

    let tab_with_saddle = TabulatedEnergetics::new(
        BarrierSet::new(
            "saddle_with_wildcard_fallback",
            1e-12,
            vec![
                rec("fe_s0", "Fe", "cr_saddle=0"),
                rec("fe_all", "Fe", "*"),
                rec("cr_s0", "Cr", "cr_saddle=0"),
                rec("cr_all", "Cr", "*"),
            ],
        )
        .unwrap(),
    )
    .unwrap();
    let tab_pair_only = TabulatedEnergetics::new(
        BarrierSet::new(
            "pair_only_small_box",
            1e-12,
            vec![rec("fe_all", "Fe", "*"), rec("cr_all", "Cr", "*")],
        )
        .unwrap(),
    )
    .unwrap();

    let valid_3 = BccLattice::new([3, 3, 3]).unwrap();
    let mut occ_3 = vec![Species::Fe; valid_3.site_count()];
    occ_3[0] = Species::Vacancy;
    let atom_3 = valid_3.neighbor(0, 0);
    occ_3[atom_3] = Species::Cr;
    assert_eq!(tab_with_saddle.barrier(&valid_3, &occ_3, 0, atom_3), 0.65);
    assert_eq!(
        tab_with_saddle.jump_attempt_frequency(&valid_3, &occ_3, 0, atom_3),
        Some(1.0e13)
    );

    for cells in [[2, 2, 2], [2, 3, 3], [3, 2, 3], [3, 3, 2]] {
        let small = BccLattice::new(cells).unwrap();
        let mut occ = vec![Species::Fe; small.site_count()];
        occ[0] = Species::Vacancy;
        let atom = small.neighbor(0, 0);
        occ[atom] = Species::Cr;

        assert!(tab_with_saddle.barrier(&small, &occ, 0, atom).is_nan());
        assert!(
            tab_with_saddle
                .transition_delta_ev(&small, &occ, 0, atom)
                .is_nan()
        );
        assert!(
            tab_with_saddle
                .jump_attempt_frequency(&small, &occ, 0, atom)
                .is_none()
        );
        let (b, hz) = tab_with_saddle.jump_parameters(&small, &occ, 0, atom);
        assert!(b.is_nan() && hz.is_none());

        assert_eq!(tab_pair_only.barrier(&small, &occ, 0, atom), 0.65);
        assert_eq!(
            tab_pair_only.jump_attempt_frequency(&small, &occ, 0, atom),
            Some(1.0e13)
        );
    }
}
