//! Tests for RunManifest v1, BarrierRecord detailed-balance validation, and DFT JSON adapters.

use std::collections::BTreeMap;

use okrates_schema::{
    AdapterError, AiidaQeNebExport, BarrierJsonError, BarrierRecord, BarrierSet,
    BarrierValidationError, Conditions, EstimatorSpec, ManifestError, RngPolicy, RunManifest,
    export_aiida_qe_json, export_pymatgen_vasp_json, import_aiida_qe_json,
    import_pymatgen_vasp_json, sha256_hex,
};

#[test]
fn run_manifest_round_trips_and_tracks_checkpoint_lineage() {
    let mut comp = BTreeMap::new();
    comp.insert("Fe".to_string(), 391);
    comp.insert("Cr".to_string(), 40);
    comp.insert("Vacancy".to_string(), 1);
    let parent_bytes = b"OKRCKPT\0...";
    let mut manifest = RunManifest::new(
        "okrates.fecr_martinez2012",
        b"encoded-params-bytes",
        "sum_tree",
        RngPolicy::chacha12_substreams(42),
        Conditions {
            cells: [6, 6, 6],
            lattice_parameter: 2.8553,
            temperature_k: 773.0,
            composition: comp,
        },
    )
    .with_parent_checkpoint(parent_bytes);
    manifest.estimator = Some(EstimatorSpec {
        fit_method: "windowed_ols".to_string(),
        t_equil: 1e-6,
        t_end: 5e-6,
        sample_count: 10,
        replicas: 16,
        anneal_sweeps: 20,
    });

    let json = manifest.to_json_pretty().unwrap();
    let decoded = RunManifest::from_json(&json).unwrap();
    assert_eq!(manifest, decoded);
    assert!(decoded.build_target().is_some_and(|t| !t.is_empty()));
    assert_eq!(manifest.reproducibility_tier, "bitwise_same_crate_same_fp");
    assert_eq!(manifest.params_sha256, sha256_hex(b"encoded-params-bytes"));
    assert_eq!(
        manifest.parent_checkpoint_sha256.as_deref(),
        Some(sha256_hex(parent_bytes).as_str())
    );
    assert_eq!(
        manifest.canonical_sha256().unwrap(),
        decoded.canonical_sha256().unwrap()
    );

    // Legacy manifests omitting optional `git_dirty` and `build_target` remain valid.
    let mut legacy_val: serde_json::Value = serde_json::from_str(&json).unwrap();
    legacy_val.as_object_mut().unwrap().remove("git_dirty");
    legacy_val.as_object_mut().unwrap().remove("build_target");
    let legacy = RunManifest::from_json(&legacy_val.to_string()).unwrap();
    assert_eq!(legacy.git_dirty(), None);
    assert_eq!(legacy.build_target(), None);

    let bad_ver = json.replace("\"schema_version\": 1", "\"schema_version\": 99");
    assert!(matches!(
        RunManifest::from_json(&bad_ver),
        Err(ManifestError::UnsupportedVersion(99))
    ));
}

#[test]
fn barrier_set_enforces_detailed_balance_positivity_temperature_and_float_roundtrip() {
    let sub_ulp = f64::from_bits(1.0_f64.to_bits() - 1);
    let valid_record = BarrierRecord {
        id: "fe_nn1_cr2".to_string(),
        migrating_species: "Fe".to_string(),
        env_key: "cr_saddle=2".to_string(),
        forward_barrier_ev: sub_ulp,
        reverse_barrier_ev: sub_ulp - 0.05,
        delta_energy_ev: 0.05,
        attempt_frequency_hz: 1e13,
        reverse_attempt_frequency_hz: None,
        barrier_std_ev: Some(0.015),
        temp_range_k: Some([500.0, 1100.0]),
        provenance: None,
    };
    let set = BarrierSet::new("fe-cr-test", 1e-12, vec![valid_record.clone()]).unwrap();
    let json = serde_json::to_string_pretty(&set).unwrap();
    let reloaded: BarrierSet = serde_json::from_str(&json).unwrap();
    assert_eq!(
        reloaded.records[0].forward_barrier_ev.to_bits(),
        sub_ulp.to_bits()
    );
    assert_eq!(set.canonical_sha256(), reloaded.canonical_sha256());

    assert!(set.validate_at_temperature(773.0).is_ok());
    assert!(matches!(
        set.validate_at_temperature(300.0),
        Err(BarrierValidationError::TemperatureOutOfRange { .. })
    ));
    for bad_t in [f64::NAN, f64::INFINITY, 0.0, -50.0] {
        assert!(matches!(
            set.validate_at_temperature(bad_t),
            Err(BarrierValidationError::InvalidTemperature(_))
        ));
    }

    // Break Ef - Er == dE by 2 meV.
    let mut broken = valid_record.clone();
    broken.reverse_barrier_ev -= 0.002;
    assert!(matches!(
        BarrierSet::new("broken", 1e-4, vec![broken]),
        Err(BarrierValidationError::DetailedBalanceViolation { .. })
    ));

    // Negative barrier rejected.
    let mut neg = valid_record;
    neg.forward_barrier_ev = -0.02;
    neg.reverse_barrier_ev = 0.03;
    neg.delta_energy_ev = -0.05;
    assert!(matches!(
        BarrierSet::new("neg", 1e-4, vec![neg]),
        Err(BarrierValidationError::NegativeBarrier { .. })
    ));
}

#[test]
fn pymatgen_vasp_and_aiida_qe_adapters_round_trip_and_reject_unphysical_paths() {
    let vasp_json = r#"{
        "name": "vasp-neb-fecr",
        "tolerance_ev": 1e-9,
        "tasks": [
            {
                "task_id": "mp-neb-01",
                "migrating_specie": "Fe",
                "env_key": "cr=0",
                "image_energies_ev": [-354.120, -353.810, -353.470, -353.790, -354.100],
                "v0_hz": 1.0e13,
                "functional": "PBE",
                "temp_range_k": [500.0, 1100.0]
            },
            {
                "task_id": "mp-neb-02",
                "migrating_specie": "Cr",
                "env_key": "cr=0",
                "image_energies_ev": [-352.500, -352.100, -351.960, -352.200, -352.540],
                "v0_hz": 1.05e13,
                "functional": "PBE"
            }
        ]
    }"#;
    let mut set = import_pymatgen_vasp_json(vasp_json).unwrap();
    assert_eq!(set.records.len(), 2);
    assert!((set.records[0].forward_barrier_ev - 0.65).abs() < 1e-12);
    assert!((set.records[0].delta_energy_ev - 0.02).abs() < 1e-12);
    assert_eq!(set.records[0].temp_range_k, Some([500.0, 1100.0]));
    assert_eq!(set.records[1].temp_range_k, None);

    let reexported = export_pymatgen_vasp_json(&set).unwrap();
    assert!(!reexported.contains("\"temp_range_k\": null"));
    let reimported = import_pymatgen_vasp_json(&reexported).unwrap();
    assert_eq!(reimported.records.len(), 2);
    assert_eq!(reimported.records[0].temp_range_k, Some([500.0, 1100.0]));
    assert_eq!(reimported.records[1].temp_range_k, None);

    // Interior NEB image lower than endpoint produces negative barrier and is rejected.
    let bad_vasp = r#"{
        "name": "bad",
        "tolerance_ev": 1e-6,
        "tasks": [{
            "task_id": "bad-saddle",
            "migrating_specie": "Fe",
            "env_key": "cr=0",
            "image_energies_ev": [-10.0, -10.5, -10.0],
            "v0_hz": 1e13,
            "functional": "PBE"
        }]
    }"#;
    assert!(matches!(
        import_pymatgen_vasp_json(bad_vasp),
        Err(AdapterError::Validation(
            BarrierValidationError::NegativeBarrier { .. }
        ))
    ));

    let mut bad_vasp_temp: serde_json::Value = serde_json::from_str(&reexported).unwrap();
    bad_vasp_temp["tasks"][0]["temp_range_k"] = serde_json::json!([900.0, 400.0]);
    assert!(matches!(
        import_pymatgen_vasp_json(&bad_vasp_temp.to_string()),
        Err(AdapterError::Validation(
            BarrierValidationError::InvalidTemperatureBounds {
                id,
                min_k: 900.0,
                max_k: 400.0,
            }
        )) if id == "mp-neb-01"
    ));

    set.records[1].barrier_std_ev = Some(0.02);
    let vasp_with_std = export_pymatgen_vasp_json(&set).unwrap();
    assert!(!vasp_with_std.contains("\"barrier_std_ev\": null"));
    assert_eq!(
        import_pymatgen_vasp_json(&vasp_with_std).unwrap().records[1].barrier_std_ev,
        Some(0.02)
    );

    let aiida_json = export_aiida_qe_json(&set, "3e4a-uuid").unwrap();
    assert!(!aiida_json.contains("\"temp_range_k\": null"));
    let raw_aiida: AiidaQeNebExport = serde_json::from_str(&aiida_json).unwrap();
    assert!((raw_aiida.paths[1].attempt_frequency_thz - 10.5).abs() < 1e-12);
    assert_eq!(raw_aiida.paths[1].barrier_uncertainty_ev, Some(0.02));
    assert_eq!(raw_aiida.paths[0].temp_range_k, Some([500.0, 1100.0]));
    assert_eq!(raw_aiida.paths[1].temp_range_k, None);

    let aiida_set = import_aiida_qe_json(&aiida_json).unwrap();
    assert_eq!(aiida_set.records.len(), 2);
    assert!(
        (aiida_set.records[1].attempt_frequency_hz - 1.05e13).abs() < 1.0,
        "got {}",
        aiida_set.records[1].attempt_frequency_hz
    );
    assert_eq!(aiida_set.records[1].barrier_std_ev, Some(0.02));
    assert_eq!(aiida_set.records[0].temp_range_k, Some([500.0, 1100.0]));
    assert_eq!(aiida_set.records[1].temp_range_k, None);
    assert!(aiida_set.validate_at_temperature(773.0).is_ok());
    assert!(matches!(
        aiida_set.validate_at_temperature(300.0),
        Err(BarrierValidationError::TemperatureOutOfRange {
            id,
            temperature_k: 300.0,
            min_k: 500.0,
            max_k: 1100.0,
        }) if id == "mp-neb-01"
    ));

    let mut bad_aiida_temp: serde_json::Value = serde_json::from_str(&aiida_json).unwrap();
    bad_aiida_temp["paths"][0]["temp_range_k"] = serde_json::json!([0.0, 500.0]);
    assert!(matches!(
        import_aiida_qe_json(&bad_aiida_temp.to_string()),
        Err(AdapterError::Validation(
            BarrierValidationError::InvalidTemperatureBounds {
                id,
                min_k: 0.0,
                max_k: 500.0,
            }
        )) if id == "mp-neb-01"
    ));

    let bad_aiida = r#"{
        "workchain_uuid": "uuid-1",
        "name": "broken-qe",
        "dft_functional": "PBEsol",
        "tolerance_ev": 1e-4,
        "paths": [{
            "label": "p1",
            "species": "Fe",
            "env_key": "cr=1",
            "forward_barrier_ev": 0.70,
            "reverse_barrier_ev": 0.70,
            "reaction_energy_ev": 0.15,
            "attempt_frequency_thz": 10.0,
            "barrier_uncertainty_ev": 0.02
        }]
    }"#;
    assert!(matches!(
        import_aiida_qe_json(bad_aiida),
        Err(AdapterError::Validation(
            BarrierValidationError::DetailedBalanceViolation { .. }
        ))
    ));
}

#[test]
fn lossless_barrier_json_and_equilibrium_rate_ratio() {
    let mut rec = BarrierRecord {
        id: "db_check".to_string(),
        migrating_species: "Cr".to_string(),
        env_key: "pair=1".to_string(),
        forward_barrier_ev: 0.65,
        reverse_barrier_ev: 0.55,
        delta_energy_ev: 0.10,
        attempt_frequency_hz: 1.0e13,
        reverse_attempt_frequency_hz: Some(2.0e13),
        barrier_std_ev: Some(0.01),
        temp_range_k: Some([500.0, 1000.0]),
        provenance: None,
    };

    // Asymmetric reverse attempt frequency keeps rate ratio = nu_fwd / nu_rev when energies are reciprocal.
    let asym = rec.equilibrium_rate_ratio(750.0).unwrap();
    assert!((asym - 0.5).abs() < 1e-14, "got {asym}");

    rec.reverse_attempt_frequency_hz = None;
    let exact = rec.equilibrium_rate_ratio(750.0).unwrap();
    assert!((exact - 1.0).abs() < 1e-14, "got {exact}");

    // Combined log-space prefactor and barrier factor stays finite when individual factors would overflow.
    let stiff_rec = BarrierRecord {
        id: "log_space_overflow_guard".to_string(),
        migrating_species: "Cr".to_string(),
        env_key: "stiff=1".to_string(),
        forward_barrier_ev: 0.0,
        reverse_barrier_ev: 0.612,
        delta_energy_ev: 0.0,
        attempt_frequency_hz: 1.0e12,
        reverse_attempt_frequency_hz: Some(1.0e13),
        barrier_std_ev: None,
        temp_range_k: None,
        provenance: None,
    };
    let stiff_ratio = stiff_rec.equilibrium_rate_ratio(10.0).unwrap();
    assert!(
        stiff_ratio.is_finite() && stiff_ratio > 1.0e300,
        "got {stiff_ratio}"
    );

    // Export preserves reverse_attempt_frequency_hz losslessly; validation runs on import and export.
    rec.reverse_attempt_frequency_hz = Some(2.0e13);
    let set = BarrierSet::new("lossless-test", 1e-12, vec![rec.clone()]).unwrap();
    let json = set.to_json_pretty().unwrap();
    let roundtrip = BarrierSet::from_json_str(&json).unwrap();
    assert_eq!(roundtrip, set);
    assert_eq!(
        roundtrip.records[0].reverse_attempt_frequency_hz,
        Some(2.0e13)
    );

    let broken_json = json.replace(
        "\"reverse_barrier_ev\": 0.55",
        "\"reverse_barrier_ev\": -0.1",
    );
    assert!(matches!(
        BarrierSet::from_json_str(&broken_json),
        Err(BarrierJsonError::Validation(
            BarrierValidationError::NegativeBarrier { .. }
        ))
    ));
    assert!(matches!(
        rec.equilibrium_rate_ratio(0.0),
        Err(BarrierValidationError::InvalidTemperature(0.0))
    ));
}

#[test]
fn equilibrium_rate_ratio_rejects_subnormal_kt_underflow_and_exp_overflow() {
    let rec = BarrierRecord {
        id: "db_subnormal".to_string(),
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
    };
    assert!(matches!(
        rec.equilibrium_rate_ratio(1.0e-320),
        Err(BarrierValidationError::InvalidTemperature(t)) if t == 1.0e-320
    ));
    let mut pos_res = rec;
    pos_res.forward_barrier_ev = 0.650_001;
    assert!(matches!(
        pos_res.equilibrium_rate_ratio(1.0e-320),
        Err(BarrierValidationError::InvalidTemperature(t)) if t == 1.0e-320
    ));

    let overflow_rec = BarrierRecord {
        id: "db_overflow".to_string(),
        migrating_species: "Cr".to_string(),
        env_key: "stiff=1".to_string(),
        forward_barrier_ev: 0.0,
        reverse_barrier_ev: 0.612,
        delta_energy_ev: 0.0,
        attempt_frequency_hz: 1.0e13,
        reverse_attempt_frequency_hz: None,
        barrier_std_ev: None,
        temp_range_k: None,
        provenance: None,
    };
    assert!(matches!(
        overflow_rec.equilibrium_rate_ratio(1.0),
        Err(BarrierValidationError::InvalidTemperature(1.0))
    ));
}

#[test]
fn run_manifest_validate_rejects_invalid_conditions_digests_and_estimator() {
    let mut comp = BTreeMap::new();
    comp.insert("Fe".to_string(), 53);
    comp.insert("Vacancy".to_string(), 1);
    let mut base = RunManifest::new(
        "okrates.fecr_martinez2012",
        b"params",
        "direct",
        RngPolicy::chacha12_substreams(7),
        Conditions {
            cells: [3, 3, 3],
            lattice_parameter: 2.8665e-10,
            temperature_k: 800.0,
            composition: comp,
        },
    );
    base.estimator = Some(EstimatorSpec {
        fit_method: "windowed_ols".to_string(),
        t_equil: 1.0e-8,
        t_end: 5.0e-8,
        sample_count: 8,
        replicas: 4,
        anneal_sweeps: 0,
    });
    assert!(base.validate().is_ok());
    let valid_val: serde_json::Value =
        serde_json::from_str(&base.to_json_pretty().unwrap()).unwrap();

    let mut cases: Vec<serde_json::Value> = Vec::new();
    let mut push_mut = |f: &dyn Fn(&mut serde_json::Value)| {
        let mut v = valid_val.clone();
        f(&mut v);
        cases.push(v);
    };
    push_mut(&|v| v["conditions"]["cells"] = serde_json::json!([0, 3, 3]));
    push_mut(&|v| v["conditions"]["lattice_parameter"] = serde_json::json!(0.0));
    push_mut(&|v| v["conditions"]["temperature_k"] = serde_json::json!(0.0));
    push_mut(&|v| v["conditions"]["composition"] = serde_json::json!({}));
    push_mut(&|v| v["params_sha256"] = serde_json::json!("not-a-sha256"));
    push_mut(&|v| v["barrier_set_sha256"] = serde_json::json!("1234"));
    push_mut(&|v| v["parent_checkpoint_sha256"] = serde_json::json!("zzzz"));
    push_mut(&|v| v["estimator"]["t_end"] = serde_json::json!(1.0e-8));
    push_mut(&|v| v["estimator"]["sample_count"] = serde_json::json!(1));
    push_mut(&|v| v["estimator"]["replicas"] = serde_json::json!(0));
    push_mut(&|v| v["model_id"] = serde_json::json!("   "));

    for bad in cases {
        assert!(
            matches!(
                RunManifest::from_json(&bad.to_string()),
                Err(ManifestError::InvalidField { .. })
            ),
            "accepted invalid manifest: {bad}"
        );
    }

    let mut origin_val = valid_val.clone();
    origin_val["estimator"]["fit_method"] = serde_json::json!("origin_slope");
    origin_val["estimator"]["sample_count"] = serde_json::json!(1);
    assert!(RunManifest::from_json(&origin_val.to_string()).is_ok());

    for bad_method in ["windowed_ols ", " origin_slope", "ols", "", "   "] {
        let mut bad = valid_val.clone();
        bad["estimator"]["fit_method"] = serde_json::json!(bad_method);
        assert!(
            matches!(
                RunManifest::from_json(&bad.to_string()),
                Err(ManifestError::InvalidField {
                    field: "estimator.fit_method",
                    ..
                })
            ),
            "accepted invalid fit_method {bad_method:?}"
        );
    }

    let mut nan_manifest = base;
    nan_manifest.conditions.temperature_k = f64::NAN;
    assert!(matches!(
        nan_manifest.validate(),
        Err(ManifestError::InvalidField {
            field: "conditions.temperature_k",
            ..
        })
    ));
}

#[test]
fn export_aiida_qe_rejects_attempt_frequency_underflowing_in_thz() {
    let set = BarrierSet::new(
        "tiny-hz",
        1e-12,
        vec![BarrierRecord {
            id: "subnormal_thz".to_string(),
            migrating_species: "Fe".to_string(),
            env_key: "*".to_string(),
            forward_barrier_ev: 0.5,
            reverse_barrier_ev: 0.5,
            delta_energy_ev: 0.0,
            attempt_frequency_hz: 1.0e-315,
            reverse_attempt_frequency_hz: None,
            barrier_std_ev: None,
            temp_range_k: None,
            provenance: None,
        }],
    )
    .unwrap();
    assert!(export_pymatgen_vasp_json(&set).is_ok());
    assert!(matches!(
        export_aiida_qe_json(&set, "uuid-underflow"),
        Err(AdapterError::Validation(
            BarrierValidationError::InvalidAttemptFrequency { id, value_hz }
        )) if id == "subnormal_thz" && value_hz == 1.0e-315
    ));
}

#[test]
fn sha256_hex_matches_a_known_answer() {
    // Expected value is the output of `printf abc | sha256sum`.
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

fn canonical_manifest_fixture() -> RunManifest {
    let mut composition = BTreeMap::new();
    composition.insert("Fe".to_string(), 391);
    composition.insert("Cr".to_string(), 40);
    composition.insert("Vacancy".to_string(), 1);
    RunManifest {
        schema_version: 1,
        crate_version: "0.1.0".to_string(),
        git_sha: "fcc0db2000000000000000000000000000000000".to_string(),
        git_dirty: Some(false),
        build_target: Some("x86_64-unknown-linux-gnu".to_string()),
        reproducibility_tier: "bitwise_same_crate_same_fp".to_string(),
        model_id: "okrates.fecr_martinez2012".to_string(),
        params_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            .to_string(),
        barrier_set_sha256: Some(
            "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".to_string(),
        ),
        parent_checkpoint_sha256: None,
        catalog_backend: "sum_tree".to_string(),
        rng: RngPolicy::chacha12_substreams(0x0123_4567_89ab_cdef),
        conditions: Conditions {
            cells: [6, 8, 10],
            lattice_parameter: 0.1 + 0.2,
            temperature_k: 773.0,
            composition,
        },
        estimator: Some(EstimatorSpec {
            fit_method: "windowed_ols".to_string(),
            t_equil: -0.0,
            t_end: 5e-6,
            sample_count: 10,
            replicas: 16,
            anneal_sweeps: 20,
        }),
    }
}

const CANONICAL_MANIFEST_FIXTURE_SHA256: &str =
    "41b02c92fb384ff58e025ce32ec8740569c0a0c39f1519e22eb309dc96d88512";

#[test]
fn run_manifest_to_json_pretty_and_canonical_sha256_validate_and_pin_digest() {
    let manifest = canonical_manifest_fixture();
    // Computed by an independent implementation of the layout documented on
    // `RunManifest::canonical_bytes` (Python `struct` + `hashlib`), not by this crate.
    let raw = manifest.canonical_bytes().unwrap();
    assert_eq!(raw.len(), 616);
    assert_eq!(sha256_hex(&raw), CANONICAL_MANIFEST_FIXTURE_SHA256);
    assert_eq!(
        manifest.canonical_sha256().unwrap(),
        CANONICAL_MANIFEST_FIXTURE_SHA256
    );

    for json in [
        serde_json::to_string(&manifest).unwrap(),
        manifest.to_json_pretty().unwrap(),
    ] {
        let reloaded = RunManifest::from_json(&json).unwrap();
        assert_eq!(
            reloaded.canonical_sha256().unwrap(),
            CANONICAL_MANIFEST_FIXTURE_SHA256
        );
    }

    // Invalid and non-finite manifests must be rejected by to_json_pretty, canonical_bytes, and canonical_sha256.
    for bad_t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = manifest.clone();
        bad.conditions.temperature_k = bad_t;
        assert!(matches!(
            bad.to_json_pretty(),
            Err(ManifestError::InvalidField {
                field: "conditions.temperature_k",
                ..
            })
        ));
        assert!(matches!(
            bad.canonical_bytes(),
            Err(ManifestError::InvalidField {
                field: "conditions.temperature_k",
                ..
            })
        ));
        assert!(matches!(
            bad.canonical_sha256(),
            Err(ManifestError::InvalidField {
                field: "conditions.temperature_k",
                ..
            })
        ));
    }

    let mut bad_cells = manifest.clone();
    bad_cells.conditions.cells = [0, 8, 10];
    assert!(matches!(
        bad_cells.to_json_pretty(),
        Err(ManifestError::InvalidField {
            field: "conditions.cells",
            ..
        })
    ));
    assert!(matches!(
        bad_cells.canonical_sha256(),
        Err(ManifestError::InvalidField {
            field: "conditions.cells",
            ..
        })
    ));

    let mut bad_ver = manifest;
    bad_ver.schema_version = 99;
    assert!(matches!(
        bad_ver.to_json_pretty(),
        Err(ManifestError::UnsupportedVersion(99))
    ));
    assert!(matches!(
        bad_ver.canonical_sha256(),
        Err(ManifestError::UnsupportedVersion(99))
    ));
}

#[test]
fn run_manifest_canonical_sha256_changes_with_every_field() {
    let base = canonical_manifest_fixture();
    let digest = base.canonical_sha256().unwrap();
    type Edit = fn(&mut RunManifest);
    let edits: [(&str, Edit); 25] = [
        ("crate_version", |m| m.crate_version.push('x')),
        ("git_sha", |m| m.git_sha.push('x')),
        ("git_dirty Some(true)", |m| m.git_dirty = Some(true)),
        ("git_dirty None", |m| m.git_dirty = None),
        ("build_target", |m| m.build_target = None),
        ("reproducibility_tier", |m| m.reproducibility_tier.push('x')),
        ("model_id", |m| m.model_id.push('x')),
        ("params_sha256", |m| {
            m.params_sha256 = "f".repeat(64);
        }),
        ("barrier_set_sha256", |m| m.barrier_set_sha256 = None),
        ("parent_checkpoint_sha256", |m| {
            m.parent_checkpoint_sha256 = Some("a".repeat(64));
        }),
        ("catalog_backend", |m| m.catalog_backend = "direct".into()),
        ("rng.algorithm", |m| m.rng.algorithm.push('x')),
        ("rng.base_seed", |m| m.rng.base_seed += 1),
        ("rng.stream_policy", |m| m.rng.stream_policy.push('x')),
        ("conditions.cells", |m| m.conditions.cells[1] = 9),
        ("conditions.lattice_parameter", |m| {
            m.conditions.lattice_parameter = 2.86;
        }),
        ("conditions.temperature_k", |m| {
            m.conditions.temperature_k = 774.0;
        }),
        ("conditions.composition", |m| {
            m.conditions.composition.insert("Ni".into(), 1);
        }),
        ("estimator None", |m| m.estimator = None),
        ("estimator.fit_method", |m| {
            m.estimator.as_mut().unwrap().fit_method = "origin_slope".into();
        }),
        ("estimator.t_equil sign of zero", |m| {
            m.estimator.as_mut().unwrap().t_equil = 0.0;
        }),
        ("estimator.t_end", |m| {
            m.estimator.as_mut().unwrap().t_end = 6e-6;
        }),
        ("estimator.sample_count", |m| {
            m.estimator.as_mut().unwrap().sample_count = 11;
        }),
        ("estimator.replicas", |m| {
            m.estimator.as_mut().unwrap().replicas = 17;
        }),
        ("estimator.anneal_sweeps", |m| {
            m.estimator.as_mut().unwrap().anneal_sweeps = 21;
        }),
    ];
    for (label, edit) in edits {
        let mut changed = base.clone();
        edit(&mut changed);
        assert_ne!(changed.canonical_sha256().unwrap(), digest, "{label}");
    }
}

#[test]
#[allow(deprecated)]
fn legacy_manifest_sha256_still_hashes_compact_json() {
    let manifest = canonical_manifest_fixture();
    let json = serde_json::to_vec(&manifest).unwrap();
    assert_eq!(manifest.manifest_sha256().unwrap(), sha256_hex(&json));
    assert_ne!(
        manifest.manifest_sha256().unwrap(),
        manifest.canonical_sha256().unwrap()
    );
}

#[test]
fn pymatgen_vasp_round_trips_barrierless_record_within_tolerance() {
    let set = BarrierSet::new(
        "barrierless-tol",
        1e-4,
        vec![
            BarrierRecord {
                id: "r1".to_string(),
                migrating_species: "Fe".to_string(),
                env_key: "cr=0".to_string(),
                forward_barrier_ev: 0.0,
                reverse_barrier_ev: 0.0,
                delta_energy_ev: 1e-5,
                attempt_frequency_hz: 1e13,
                reverse_attempt_frequency_hz: None,
                barrier_std_ev: None,
                temp_range_k: None,
                provenance: None,
            },
            BarrierRecord {
                id: "r2".to_string(),
                migrating_species: "Cr".to_string(),
                env_key: "cr=1".to_string(),
                forward_barrier_ev: 1e-6,
                reverse_barrier_ev: 0.0,
                delta_energy_ev: 5e-5,
                attempt_frequency_hz: 1e13,
                reverse_attempt_frequency_hz: None,
                barrier_std_ev: None,
                temp_range_k: None,
                provenance: None,
            },
        ],
    )
    .unwrap();
    let exported = export_pymatgen_vasp_json(&set).unwrap();
    let reimported = import_pymatgen_vasp_json(&exported).unwrap();
    assert_eq!(reimported.records.len(), 2);
    for (orig, got) in set.records.iter().zip(&reimported.records) {
        assert_eq!(got.forward_barrier_ev, orig.forward_barrier_ev);
        assert_eq!(got.reverse_barrier_ev, orig.reverse_barrier_ev);
        assert!(
            (got.delta_energy_ev - orig.delta_energy_ev).abs() <= set.tolerance_ev,
            "id={}: delta {} vs {}",
            orig.id,
            got.delta_energy_ev,
            orig.delta_energy_ev
        );
    }
}

fn canonical_fixture() -> BarrierSet {
    BarrierSet::new(
        "canonical-fixture",
        1e-9,
        vec![
            BarrierRecord {
                id: "fe_full".into(),
                migrating_species: "Fe".into(),
                env_key: "cs=1,ca=2,cv=0".into(),
                forward_barrier_ev: 0.68,
                reverse_barrier_ev: 0.63,
                delta_energy_ev: 0.05,
                attempt_frequency_hz: 1e13,
                reverse_attempt_frequency_hz: Some(9.5e12),
                barrier_std_ev: Some(0.015),
                temp_range_k: Some([500.0, 1100.0]),
                provenance: Some(okrates_schema::BarrierProvenance {
                    source_code: "VASP".into(),
                    functional: Some("PBE".into()),
                    workflow_id: None,
                }),
            },
            BarrierRecord {
                id: "cr_wild".into(),
                migrating_species: "Cr".into(),
                env_key: "*".into(),
                forward_barrier_ev: 0.1 + 0.2,
                reverse_barrier_ev: 0.1 + 0.2,
                delta_energy_ev: -0.0,
                attempt_frequency_hz: 5e-324,
                reverse_attempt_frequency_hz: None,
                barrier_std_ev: None,
                temp_range_k: None,
                provenance: None,
            },
        ],
    )
    .unwrap()
}

#[test]
fn canonical_sha256_is_pinned_and_independent_of_json_layout() {
    let set = canonical_fixture();
    // Computed by an independent implementation of the layout documented on
    // `BarrierSet::canonical_bytes` (Python `struct` + `hashlib`), not by this crate.
    assert_eq!(set.canonical_sha256(), CANONICAL_FIXTURE_SHA256);
    assert_eq!(sha256_hex(&set.canonical_bytes()), CANONICAL_FIXTURE_SHA256);
    for json in [
        serde_json::to_string(&set).unwrap(),
        serde_json::to_string_pretty(&set).unwrap(),
    ] {
        let reloaded = BarrierSet::from_json_str(&json).unwrap();
        assert_eq!(reloaded.canonical_sha256(), CANONICAL_FIXTURE_SHA256);
    }
}

#[test]
fn canonical_sha256_changes_with_every_field() {
    let base = canonical_fixture();
    let digest = base.canonical_sha256();
    type Edit = fn(&mut BarrierSet);
    let edits: [(&str, Edit); 16] = [
        ("name", |s| s.name.push('x')),
        ("tolerance", |s| s.tolerance_ev = 2e-9),
        ("record order", |s| s.records.swap(0, 1)),
        ("id", |s| s.records[0].id.push('x')),
        ("species", |s| s.records[1].migrating_species = "Fe".into()),
        ("env_key", |s| s.records[0].env_key.push('x')),
        ("forward", |s| s.records[0].forward_barrier_ev = 0.69),
        ("reverse", |s| s.records[0].reverse_barrier_ev = 0.64),
        ("delta sign of zero", |s| s.records[1].delta_energy_ev = 0.0),
        ("attempt", |s| s.records[0].attempt_frequency_hz = 2e13),
        ("reverse attempt", |s| {
            s.records[1].reverse_attempt_frequency_hz = Some(0.0)
        }),
        ("std", |s| s.records[0].barrier_std_ev = None),
        ("temp range", |s| {
            s.records[0].temp_range_k = Some([500.0, 1000.0])
        }),
        ("provenance", |s| s.records[0].provenance = None),
        ("functional", |s| {
            s.records[0].provenance.as_mut().unwrap().functional = None
        }),
        ("workflow", |s| {
            s.records[0].provenance.as_mut().unwrap().workflow_id = Some(String::new())
        }),
    ];
    for (label, edit) in edits {
        let mut changed = base.clone();
        edit(&mut changed);
        assert_ne!(changed.canonical_sha256(), digest, "{label}");
    }
}

#[test]
#[allow(deprecated)]
fn legacy_content_sha256_still_hashes_compact_json() {
    let set = canonical_fixture();
    let json = serde_json::to_vec(&set).unwrap();
    assert_eq!(set.content_sha256().unwrap(), sha256_hex(&json));
    assert_ne!(set.content_sha256().unwrap(), set.canonical_sha256());
}

const CANONICAL_FIXTURE_SHA256: &str =
    "e11d57d448ae0399727fa5e4f032572cce93c4378ffb8d00e8d3071b154cc27e";
