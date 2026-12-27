# output.yml Schema Reference

The consolidated `output.yml` is written atomically to `<project_directory>/output/output.yml`
at the end of an ARC run. It contains all result data in a single file with run-relative paths
so downstream consumers (TCKDB, analysis scripts) need only one file.

Fields marked **nullable** may be `null` when the species did not converge,
the job was not requested, or the data is not applicable (e.g. monoatomic species).
Other fields are instead **omitted** — the key is absent from the mapping rather
than present with a `null` value — which matters to a consumer reading the
document with `.get()`. Which of the two applies is stated per field in the
tables below.

The distinction is enforced mechanically by `arc/schemas/output_yml_schema.json`,
validated in `arc/output_schema_test.py` against documents built by the real
writer. That schema, not this prose, is the authority: if the two disagree, the
document is a bug in this file.

---

## Quick Overview

```
output.yml
├── schema_version: "1.1"
├── project
├── arc_version
├── arc_git_commit?
├── arkane_version?
├── arkane_git_commit?
├── rmg_database_folder_check
├── datetime_started?
├── datetime_completed
│
├── composite_method?
├── opt_level?
├── freq_level?
├── sp_level?
├── neb_level (omitted unless the orca_neb TS adapter was configured)
├── ts_adapters (omitted when the run built no scheduler): {adapters, source}
├── arkane_level_of_theory?
├── freq_scale_factor?
├── freq_scale_factor_key?
├── freq_scale_factor_source?
├── bac_type?
├── atom_energy_corrections?
├── bond_additivity_corrections?
├── parser_evidence?
│   └── path, schema_name, schema_version, document_id
│
├── species: []
│   └── label, original_label, charge, multiplicity, converged, statmech_failure?
│       ├── smiles?, inchi?, inchi_key?, formula?
│       ├── xyz?
│       ├── conformers, conformer_energies   (both omitted when none were screened)
│       ├── sp_energy_hartree?, zpe_hartree?, opt_converged?
│       ├── coarse_opt_log?, coarse_opt_n_steps?, coarse_opt_final_energy_hartree?
│       ├── opt_n_steps?, opt_final_energy_hartree?
│       ├── coarse_opt_input_xyz?, coarse_opt_output_xyz?, opt_input_xyz?
│       ├── freq_n_imag?, imag_freq_cm1?, imaginary_frequencies_cm1?
│       ├── opt_log?, freq_log?, sp_log?
│       ├── sp_spin_diagnostic?
│       │   └── {s_squared, s_squared_expected?, s_squared_annihilated?, log?}
│       ├── wavefunction_stability?
│       │   └── {verdict, internal_instability, external_instability, relaxations,
│       │        negative_eigenvectors, lowest_eigenvalue, restricted,
│       │        invalidates_analytic_freq, log}
│       ├── scf_reference
│       │   └── {source, declared_number_of_radicals, verdict, verdict_restricted,
│       │        measured_on_ts_guess, sp_reference, freq_reference,
│       │        reference_mismatch, log}
│       ├── opt_input?, freq_input?, sp_input?
│       ├── opt_constraints: [], freq_constraints: [], sp_constraints: []
│       │   └── [{coordinate_type, atom_indices, index_base,
│       │        target_value?, target_value_units?}, ...]
│       ├── freq_hessian_method?
│       ├── opt_final_settings?, coarse_opt_final_settings?
│       ├── freq_final_settings?, sp_final_settings?
│       ├── rotor_scans: []
│       │   └── key, source_log?, constraints?, result
│       │       ├── dimension, relaxed?, zero_energy_reference_hartree?
│       │       ├── coordinate: {coordinate_type, atom_indices, index_base, unit,
│       │       │                sample_count, symmetry_number?,
│       │       │                requested_step_size?,
│       │       │                requested_start?, requested_end?}
│       │       └── samples: [{source_index, angle_degrees,
│       │                      relative_energy_kj_mol,
│       │                      electronic_energy_hartree?, geometry_xyz?}, ...]
│       ├── energy_corrections: []
│       │   └── correction_type, model, level_of_theory?, matched_arkane_key?,
│       │       total, components, reference_atom_energies?, parameter_table?,
│       │       unparameterized_bonds?
│       ├── energy_correction_failures?: [] (correction_type, scope, error)
│       ├── ess_versions?, ess_software?
│       ├── thermo?
│       │   ├── h298_kj_mol, s298_j_mol_k, tmin_k, tmax_k
│       │   ├── standard_state_pressure_pa?
│       │   ├── thermo_points?: [{temperature_k, cp_j_mol_k, h_kj_mol, s_j_mol_k, g_kj_mol}, ...]
│       │   ├── nasa_low?: {tmin_k, tmax_k, coeffs}
│       │   └── nasa_high?: {tmin_k, tmax_k, coeffs}
│       ├── aec_method_mismatch?: {sp_method, aec_method}
│       └── statmech?
│           ├── e0_kj_mol?, spin_multiplicity, optical_isomers, optical_isomers_cause?
│           ├── is_linear, external_symmetry, point_group?
│           ├── rigid_rotor_kind, harmonic_frequencies_cm1?
│           ├── torsions: []
│           │   └── symmetry_number, treatment, atom_indices, pivot_atoms,
│           │       barrier_kj_mol?, source_scan_key?
│           ├── rejected_torsions?: []
│           │   └── rotor_index, invalidation_reason, atom_indices, pivot_atoms,
│           │       dimension, source_log?
│           ├── ring_check_dropped_bonds?: []
│           │   └── atoms, distance_angstrom, ratio
│           ├── harmonic_fallback_torsions?: []
│           │   └── pivot_atoms, atom_indices, cause, reason
│           └── n_harmonic_fallback_torsions?, n_ring_torsions?
│
├── transition_states: []
│   └── (all species fields, plus:)
│       ├── chosen_ts_method?, successful_ts_methods?, skipped_ts_methods?
│       ├── ts_guesses: []
│       ├── neb_log?, gsm_log?, irc_logs: [], irc_log_directions: [], irc_converged?
│       ├── ts_checks: {E0?, e_elect?, IRC?, freq?, NMD?, warnings}
│       └── rxn_label
│
└── reactions: []
    └── label, reactant_labels, product_labels, family?, multiplicity, ts_label
        ├── long_kinetic_description   (omitted when empty)
        ├── ts_validation_caution      (omitted when none)
        ├── ts_adapter_failures: []    (adapter, exception_type, message)
        └── kinetics?
            └── A, A_units?, n, Ea, Ea_units?, Tmin_k, Tmax_k
                dA?, dn?, dEa?, dEa_units?, n_data_points?, tunneling
```

`?` in the tree above means "not always a value" and does **not** distinguish
nullable from omitted. That distinction is contractual and is stated per field in
the tables below, and is enforced mechanically by
`arc/schemas/output_yml_schema.json`: a field documented as **omitted** is a
validation error if present as `null`, and vice versa. When this document and the
schema disagree, the schema is authoritative — it is validated against documents
produced by the real writer in `arc/output_schema_test.py`.

TS entries share all species fields but add IRC/NEB/method fields and always have
`thermo: null`.

---

## Top-level

**Versioning.** `schema_version` changes when a field is renamed or removed. An optional
addition, such as `energy_correction_failures`, does not change it: a consumer that reads
only the fields it knows keeps working. Validate against the schema file of the ARC release.

| Field | Type | Description |
|---|---|---|
| `schema_version` | `str` | Output contract version. `1.1` adds the optional `parser_evidence` descriptor, renames the thermo block's `cp_data` to `thermo_points` (widened from Cp-only to Cp/H/S/G per temperature; there is no `cp_data` alias), renames the AEC `parameter_table` to `reference_atom_energies`, adds `imaginary_frequencies_cm1`, the per-correction `matched_arkane_key` and `freq_scale_factor_key`, adds `ess_software` so each `ess_versions` banner can be paired with the program that actually produced it, adds `arkane_version`, read together with `arkane_git_commit` from one install so the run carries an Arkane software identity even where there is no git repository to report a commit from, adds `freq_hessian_method`, whose three tokens are TCKDB's `HessianMethod` vocabulary and record the provenance of the frequency method ARC requested, adds the optional `statmech.rejected_torsions`, `statmech.ring_check_dropped_bonds`, `statmech.harmonic_fallback_torsions`, `statmech.n_harmonic_fallback_torsions`, `statmech.n_ring_torsions` and `statmech.optical_isomers_cause`, adds the TS-only `ts_checks` and the reaction's optional `ts_validation_caution`, adds `kinetics.T0_k` and the constraints' `target_value_units`, adds the thermo block's `standard_state_pressure_pa`, which names the standard state its entropy, free energy and NASA fit belong to, adds the `rotor_scans` block, whose samples carry `angle_degrees` — the **absolute** dihedral measured on each sample's own geometry, never a displacement — and whose `requested_step_size` is signed, so a reversed scan records its direction instead of losing the whole requested grid, adds the reactions' `ts_adapter_failures`, adds the optional per-species `energy_correction_failures`, adds the optional `unparameterized_bonds` of a Petersson `bond_additivity` record, adds `statmech_failure`, which marks a record whose last Arkane step failed, adds `aec_method_mismatch`, which marks thermo with atom energies of another method, and adds the optional `rmg_database_folder_check`, which says whether RMG's environment holds the database folder that ARC reads. An optional addition does not change `schema_version`; a rename or a removal does. Emitted from a single constant shared with the evidence sidecar's `output_schema_version`, so the two cannot drift |
| `project` | `str` | ARC project name |
| `arc_version` | `str` | ARC version string |
| `arc_git_commit` | `str?` | ARC repo HEAD commit hash |
| `arkane_version` | `str?` | Version of the Arkane (RMG-Py) install ARC invoked for this run, whether or not that run produced corrections; `null` when it cannot be resolved |
| `arkane_git_commit` | `str?` | RMG-Py (Arkane) repo HEAD commit hash, from the same install as `arkane_version` |
| `rmg_database_folder_check` | `str` | Whether RMG's environment holds the database folder that ARC reads: `same`, `different` or `not known`. ARC always writes it; a file of an earlier ARC has none |
| `datetime_started` | `str?` | Run start timestamp (`YYYY-MM-DD HH:MM`); `null` when ARC has no recorded start time |
| `datetime_completed` | `str` | Completion timestamp (`YYYY-MM-DD HH:MM`) |
| `parser_evidence` | `dict` | Descriptor for `parser_evidence.json`. **Omitted** (key absent, never `null`) unless the sidecar was written successfully |

The word in `rmg_database_folder_check` is about the folder in RMG's settings in that
environment; if it is `different`, both folders stand in the ARC log.

The descriptor binds `output.yml` to the parser-neutral evidence sidecar with
`path`, `schema_name`, `schema_version`, and a shared UUID4 `document_id`.
ARC writes the sidecar first and `output.yml` second so consumers can reject a
stale or interrupted pair by comparing document IDs. The evidence file contains
best-effort, versioned Hessian, IRC, and GSM facts parsed by ARC; it contains no
TCKDB upload request objects.

The sidecar's `output_schema_version` is emitted from the same constant as
`schema_version` above, so a consumer gating on it cannot be misled by drift
between the two files.

The sidecar's `producer` block identifies the software the evidence came from:
`name` (always `ARC`), `version` and `git_commit` for ARC itself, and
`arkane_version` and `arkane_git_commit` copied from the fields of the same name
in `output.yml`. All four version and commit fields are always present and are
`null` when `output.yml` carries no value for them, including when it predates
the Arkane fields entirely. Naming the Arkane install in the sidecar lets a reader
identify the software ARC invoked without holding `output.yml` alongside it; both
files report it from the single resolution described under
[Arkane provenance](#arkane-provenance), so they cannot disagree.

### Arkane provenance

`arkane_version` and `arkane_git_commit` identify the Arkane (RMG-Py) install ARC
invoked for this run, the way `arc_version` and `arc_git_commit` identify ARC itself.

**They name the software that ran, not a claim about what it produced.** Arkane prints
the header they are read from when it starts, before it computes anything, and ARC does
not act on whether that run then failed. So a project whose Arkane run died still
carries the identity of the Arkane that died — which is what a reader diagnosing the
failure needs — and `atom_energy_corrections` and `bond_additivity_corrections` can be
empty while these two fields are populated. Neither field is evidence that the
corrections in the document came from a completed Arkane run; the corrections
themselves are.

**Both come from one install.** They are read together, never resolved separately, so
they cannot name two different RMG-Py trees in the same document. The first source is
the header Arkane prints at the top of its own log, at
`calcs/statmech/<thermo|kinetics>/{arkane.log,stdout.log}` — it carries both the version
and the RMG-Py HEAD of the Arkane that actually ran this project. A log last modified
before the run started is skipped, because that directory survives between runs and an
older log describes an earlier one. A log holding more than one header is read from the
first one, so the version and the commit always come from the same run. If no such log
yields a version, both fields come instead from `RMG_PATH`: `__version__` in
`rmgpy/version.py`, and that repository's HEAD.

`arkane_git_commit` alone is `null` whenever the source reports no repository, which is
the normal case for a pip- or conda-installed RMG-Py; `arkane_version` still names the
software there, which is the point of the pair.

Both are `null` when no Arkane log is readable and `RMG_PATH` does not point at an
RMG-Py source tree. `RMG_PATH` is discovered from `$RMG_PATH`, `$GITHUB_WORKSPACE`,
`sys.path` entries and `~/Code/RMG-Py` only — it has no site-packages search — so on a
conda install with nothing exported the fallback contributes nothing and the log is the
only source.

### Hessian evidence and Cartesian frames

Each `freq_hessian` record pairs `lower_triangle` (packed lower triangle,
row-major including the diagonal, in hartree/bohr²) with `geometry_xyz_text`
and a `frame` label naming the Cartesian frame **both** share.

This matters more than it looks. A Hessian is only meaningful against the
geometry it was evaluated at, in the same frame — mass-weighting and projecting
out translation and rotation both mix the two. Gaussian prints its force
constants in the *input* orientation while reporting geometries in the
*standard* orientation, and the two are a pure rigid-body rotation apart:
identical internal distances, different Cartesian coordinates. Pairing them
reconstructs a materially different spectrum — invented low-frequency modes and
errors of hundreds of wavenumbers, with a TS's imaginary mode moving by an order
of magnitude — and **no size, length, or finiteness check can detect it**,
because a rotation changes none of those.

ARC therefore reads the geometry from the Hessian's own source: Gaussian's last
`Input orientation:` table (`frame: "gaussian_input_orientation"`) or Orca's
`.hess` `$atoms` block (`frame: "orca_hess_atoms"`). When that frame-matched
geometry cannot be recovered, the record degrades to
`{"status": "unavailable", "reason": "hessian_frame_unavailable"}` rather than
shipping a mismatched pair. `parser_version` is `arc-hessian-1`.

`frame` is an ARC-local field. Consumers that forward this data to a schema
which fixes the frame by contract rather than by label (TCKDB among them) should
use it to validate, then drop it during payload translation — as with every
other ARC-native name here, translation is the consumer's job, not ARC's.

### GSM path evidence and the two reaction coordinates

Each `gsm` record's points carry the stringfile geometry, the stringfile's own
relative energy (`stringfile_relative_energy_kcal_mol`), and
`cumulative_com_superposed_displacement_angstrom`.

That coordinate is the running sum, zero at the first frame, of the displacement
between consecutive frames after each pair is superposed: translated so their
centers of **mass** coincide, then optimally rotated. Each term is the Frobenius
norm of the superposed coordinate difference — `sqrt(sum_atoms |dr|^2)`, which is
`sqrt(N_atoms)` x RMSD. The norm itself is unweighted, but the superposition
frame is mass-dependent, so the value is not invariant to isotopic substitution
and is an upper bound on the freely-superposed minimum. The name states which
superposition produced the number.

It is **not** a reaction coordinate. The IRC records' `reaction_coordinate_sqrt_amu_bohr`
is the mass-weighted intrinsic reaction coordinate, in bohr*sqrt(amu) and signed about
the TS: Gaussian prints a per-branch cumulative arc length, which is non-negative on
both branches, and ARC negates it on every point whose `direction` is `reverse`, so the
two branches of one reaction concatenate into a single coordinate increasing from
reactants to products. `abs()` recovers the magnitude Gaussian printed, and a point
whose `direction` could not be read keeps that magnitude because its branch is unknown.
The two coordinates share no units, no sign convention, and no origin; they must never
be compared or plotted on one axis.

**Per-node energies are attached by geometry, never by id arithmetic.** GSM runs
every gradient through `./ograd <run>.<slot> <ncpu>`, and ARC's queue wrapper
archives each result as `gsm_node_outputs/<run>.<slot>.{energy,gradient,xtbout}`.
`slot` is GSM's ICoord array index plus `runend` (1), ICoords that are not string
nodes write into the same id space (the exact-TS optimizer uses `runend - 1`, the
string's own gradient object uses `runend` itself), and `cp -p` overwrites — so a
file holds whichever ICoord evaluated under that id last, and the id does not
identify a frame arithmetically. On a real run, `0000.01` holds the *last* frame's
geometry, not the first.

The `.gradient` file does, however, record the geometry its gradient was evaluated
at. ARC parses that geometry and superposes it against every frame, attaching the
energy and gradient norms only on a unique match within
`1e-3` Angstrom that no other invocation also claims. Attached points carry
`geometry_matched_ograd_invocation_id` and `geometry_match_displacement_angstrom`
alongside `electronic_energy_hartree` and the gradient norms; observed residuals
are ~1e-5 Angstrom against a nearest-non-match of ~0.3 Angstrom, four orders of
margin. Points with no verified match carry none of those keys.

`ograd_invocations` remains the verbatim record of what was archived — a list of
`{invocation_id, electronic_energy_hartree, max_gradient_hartree_per_bohr?,
rms_gradient_hartree_per_bohr?}`, ordered numerically by `(run, slot)`. It asserts
no correspondence to any `source_point_index`; the key is absent when nothing was
archived.

This matters because the xTB/GSM build writes `0.000000` into every stringfile
comment line, so `stringfile_relative_energy_kcal_mol` is identically zero on real
runs and the geometry-verified attachment is the only energy a GSM point carries.

`parser_version` is `arc-gsm-stringfile-1`.

## Levels of Theory

Every level field is a **level dict**: `Level.as_dict()` with the `repr` and
`compatible_ess` keys removed. Only the level's non-`None` attributes appear, so the
key set varies between runs; the possible keys are `method`, `basis`,
`auxiliary_basis`, `dispersion`, `cabs`, `method_type` (e.g. `dft`, `wavefunction`,
`composite`, `force_field`), `software`, `software_version`, `solvation_method`,
`solvent`, `solvation_scheme_level`, `args`, and `year`.

`year` appears only when the level carries one. On `arkane_level_of_theory` it selects
which RMG-database parameterisation of the atom-energy and bond-additivity corrections
Arkane matched, so two runs with the same `method` and `basis` but different `year` can
legitimately report different correction tables; the field is what tells them apart.

`solvation_scheme_level` is itself a nested level dict, held to the same key set —
`Level.as_dict()` leaves a `Level` object there, which ARC converts recursively so
the document contains only plain types that `yaml.safe_load` accepts. `args` is the
one free-form value (arbitrary ESS keywords).

| Field | Type | Description |
|---|---|---|
| `composite_method` | `dict?` | Composite method level (e.g. CBS-QB3, G4); `null` when no composite method was used |
| `opt_level` | `dict?` | Geometry optimization level |
| `freq_level` | `dict?` | Frequency calculation level |
| `sp_level` | `dict?` | Single-point energy level |
| `neb_level` | `dict` | NEB TS search level. **Omitted** (key absent) unless the `orca_neb` TS adapter was configured for the run and `orca_neb_settings['level']` is set — it does not indicate that an NEB job actually ran |
| `ts_adapters` | `dict` | The TS search adapters the run used (`adapters`, lowercased) and where the list came from (`source`: `repo default`, `~/.arc/settings.py`, or `input file`). **Omitted** (key absent) when the run built no scheduler, or when its source is not one of these three. Optional in schema 1.1; it does not change `schema_version` |
| `arkane_level_of_theory` | `dict?` | Composite level Arkane uses for energy corrections |
| `freq_scale_factor` | `float?` | Harmonic frequency scaling factor |
| `freq_scale_factor_key` | `str?` | The entry key in ARC's `data/freq_scale_factors.yml` that `freq_level` resolved to — e.g. `"wb97xd/def2tzvp, software: gaussian"`. This is the block the factor was read from, so a consumer can check the factor against its own copy of the file. `null` when the user supplied the factor, when `freq_level` has no entry in that file, or when the file cannot be read |
| `freq_scale_factor_source` | `str?` | The literature source that the `freq_scale_factor_key` entry points at. Each entry in `data/freq_scale_factors.yml` carries an explicit integer `source` index which is resolved against the file's top-level `sources` mapping; this field is that resolved string. `null` whenever `freq_scale_factor_key` is `null`, and also when the matched entry carries no resolvable index |
| `bac_type` | `str?` | Bond additivity correction type the run **requested**: `"p"`, `"m"`, or `null`. Requested is not applied: ARC applies a BAC only in the thermo statmech run, so on a rates-only run (`compute_rates` without `compute_thermo`), on every transition state, and on a species whose own `compute_thermo` and `e0_only` are both off, no BAC is applied and no `bond_additivity` record appears under that species' `energy_corrections` |
| `atom_energy_corrections` | `dict?` | Arkane's **reference atomic electronic energies** in Hartree (`{element: value, ...}`), the table Arkane looked up for `arkane_level_of_theory`. These are *not* per-atom corrections and do not sum to the applied correction: Arkane **subtracts** them and additionally applies an `atom_hf - atom_thermal` term not represented here. For the per-atom quantities that do sum to the applied total, see `energy_corrections[].components[].contribution_value` |
| `bond_additivity_corrections` | `dict?` | Arkane's BAC parameter table for `arkane_level_of_theory`, in the native unit of Arkane's tables — **kcal/mol**. (Earlier revisions of this document said kJ/mol; the data was always kcal/mol.) The shape follows `bac_type`: for `"p"` (Petersson) a flat `{bond: float}` map; for `"m"` (Melius) Arkane's nested `{atom_corr, bond_corr_length, bond_corr_neighbor, mol_corr}` structure, where the first three are `{element: float}` maps and `mol_corr` is a float |

## Species

`species` is a list of entries, one per non-TS species.

Calculation constraints, rotor scans, and energy corrections are deliberately
tool-neutral. Constraint and scan coordinates retain their source atom indices
with an explicit `index_base`; scan samples retain source ordering and explicit
units; correction records retain the applied model, total, components, level
of theory, and native parameter table. Consumers own any database enum,
one-based-index, calculation-DAG, or payload nesting conversion.

### Identity

| Field | Type | Description |
|---|---|---|
| `label` | `str` | Species label |
| `original_label` | `str?` | Original user-provided label |
| `charge` | `int` | Molecular charge |
| `multiplicity` | `int?` | Spin multiplicity |
| `converged` | `bool` | Whether all requested jobs converged |
| `statmech_failure` | `dict?` | `null` unless the last Arkane step that ran for this record failed or produced no result for it. Then `{step, cause}`: `step` is `thermo`, `e0` (an E0-only step: the TS energy check, or an `e0_only` species) or `kinetics`; `cause` is one line, at most 200 characters, with each absolute path cut to its file name. An E0 from an earlier step is never kept: `statmech.e0_kj_mol` of such a record is `null` unless this step itself gave an E0 before it failed. A failed `thermo` step leaves `thermo: null`. This is how a failed thermo step differs from thermo that was not requested, which also reads `thermo: null` but has `statmech_failure: null`. If Arkane worked and ARC could not read its thermo, both are `null` too, and the log has the error. `statmech_failure` describes the Arkane steps of the run that wrote the file. `converged` does not change |
| `aec_method_mismatch` | `dict?` | `null` unless the record has `thermo` that ARC computed and the method of its energy is not the method of `arkane_level_of_theory`, whose atom energies Arkane uses. Then `{sp_method, aec_method}`: `sp_method` is the composite method, or else the method of `sp_level`; with `adaptive_levels`, it is the one of the level that applies to this species. Another year, spelling or basis set is no mismatch, and neither is `cbs-qb3-paraskevas` with `cbs-qb3`, in either order: ARC runs both as `cbs-qb3`. Do not take `h298_kj_mol` of such a record as an enthalpy of formation, e.g., for a thermo library; differences in which the atoms cancel, the entropy and the heat capacity are not affected. Such a species is left out of the RMG thermo library unless `allow_not_verified_in_libraries` is set |
| `is_ts` | `false` | Always `false` for species |
| `conformer_verified` | `bool?` | `true` once every rotor was scanned and checked and no lower conformer is pending or unresolved; `false` when a rotor scan found a lower conformer ARC could not reach (re-optimization returned to the previous geometry, or troubleshooting was exhausted or not applied); `null` when nothing checked it (e.g., no scanned rotors). A `false` entry is left out of the RMG libraries unless `allow_not_verified_in_libraries` is set |
| `conformer_verified_cause` | `str?` | Why `conformer_verified` is `false`, including the energy gap; `null` otherwise |
| `conformer_change_pending` | `int?` | How many conformer changes (a rotor scan found a lower conformer and ARC re-optimized from it) were never judged, counted at the end of the run; `null` in output from a run that did not count them. A nonzero count leaves the entry out of the RMG libraries unless `allow_not_verified_in_libraries` is set, even though `conformer_verified` stays `null` and `conformer_verified_cause` is empty |
| `smiles` | `str?` | SMILES string |
| `inchi` | `str?` | InChI identifier |
| `inchi_key` | `str?` | InChI key |
| `formula` | `str?` | Molecular formula |
| `xyz` | `str?` | Final (or initial) geometry as an XYZ block |

### Screened Conformers

Both keys are **omitted** (absent, not `null`) when ARC screened no conformers for
the species, so a consumer must use `.get()` rather than indexing.

| Field | Type | Description |
|---|---|---|
| `conformers` | `list[str]` | Screened conformer geometries as XYZ blocks, in ARC's conformer order |
| `conformer_energies` | `list[float?]` | One energy per conformer relative to the lowest, in lockstep with `conformers`. An entry is `null` for a conformer whose energy has not been filled in yet: the list is pre-allocated to the conformer count and populated one job at a time, so a partly-`null` list is an ordinary mid-run state, not an error. **The unit is stage-dependent and nothing in this document distinguishes the two stages**: it is kcal/mol while the list still holds force-field energies from the conformer screen, and kJ/mol once the conformers have been optimized at a quantum-chemical level. Treat this list as an ordering aid, and use `sp_energy_hartree` / `statmech.e0_kj_mol` when an unambiguous scale is required |

### Energies

| Field | Type | Description |
|---|---|---|
| `sp_energy_hartree` | `float?` | Single-point electronic energy (Hartree), **as the ESS reported it** — no atom-energy or bond-additivity correction has been applied. The corrections are reported separately under `energy_corrections`, which is also where their sign and unit conventions are stated |
| `zpe_hartree` | `float?` | Zero-point energy (Hartree), **unscaled** — `freq_scale_factor` has *not* been applied, exactly as for `statmech.harmonic_frequencies_cm1`. It *has* been applied to `statmech.e0_kj_mol`, so `sp_energy_hartree + zpe_hartree` will not reproduce `e0_kj_mol`: the two differ by the applied energy corrections and by the unscaled ZPE excess `(1 - freq_scale_factor) * ZPE`. `null` for monoatomic |
| `opt_converged` | `bool?` | Whether geometry optimization converged |

### Optimization Details

| Field | Type | Description |
|---|---|---|
| `coarse_opt_log` | `str?` | Run-relative path to coarse optimization log |
| `coarse_opt_n_steps` | `int?` | Number of coarse optimization steps |
| `coarse_opt_final_energy_hartree` | `float?` | Final energy from coarse optimization |
| `opt_n_steps` | `int?` | Number of (fine) optimization steps |
| `opt_final_energy_hartree` | `float?` | Final energy from (fine) optimization |

**Optimization geometry provenance.** ARC's two-stage convention is
`initial_xyz → coarse opt → coarse output → fine opt → xyz`. When no coarse stage
ran, the chain collapses to `initial_xyz → opt → xyz`.

| Field | Type | Description |
|---|---|---|
| `coarse_opt_input_xyz` | `str?` | Geometry submitted to the coarse optimization; `null` unless a coarse stage ran and its output geometry parsed |
| `coarse_opt_output_xyz` | `str?` | Geometry the coarse optimization produced; `null` under the same condition |
| `opt_input_xyz` | `str?` | Geometry submitted to the fine optimization: the coarse output when a coarse stage ran and parsed, otherwise the species' initial geometry |

### Frequency Results

| Field | Type | Description |
|---|---|---|
| `freq_n_imag` | `int?` | Number of imaginary frequencies; `0` for a clean stable species, `null` for monoatomic or non-converged |
| `imag_freq_cm1` | `float?` | The most negative imaginary frequency (cm-1), or `null` when there are none. Normally `null` for a non-TS species, but a stable species that converged with a spurious imaginary mode reports it rather than hiding it |
| `imaginary_frequencies_cm1` | `list[float]?` | **All** imaginary frequencies (cm-1), not just the most negative; `null` when there are none, or when the species is monoatomic or non-converged |

### Log File Paths

All paths are relative to the project directory.

| Field | Type | Description |
|---|---|---|
| `opt_log` | `str?` | Geometry optimization log |
| `freq_log` | `str?` | Frequency calculation log |
| `sp_log` | `str?` | Single-point energy log |
| `opt_input` | `str?` | Geometry optimization input deck; `null` when the deck is not on disk |
| `freq_input` | `str?` | Frequency calculation input deck; `null` when the deck is not on disk |
| `sp_input` | `str?` | Single-point energy input deck; `null` when the deck is not on disk |
| `ess_versions` | `dict?` | ESS version banners, keyed by job type (`{'opt'|'freq'|'sp'|'neb': banner_str, ...}`). Each value is the **full banner** as the program printed it (e.g. `'Gaussian 16, Revision C.01'`, `'ORCA 6.0.0'`), not a bare version number — nothing trims it. A job type is absent when its log is missing or its banner could not be parsed; the whole field is `null` for a non-converged species or when nothing could be parsed |
| `ess_software` | `dict?` | The ESS that produced each log, keyed by the same job types and read from the same log files (`{'opt': 'gaussian', 'sp': 'orca', ...}`). Values are ARC's lowercase ESS names. Pair `ess_versions[job]` with `ess_software[job]` — a run may use different programs for different job types, so the level of theory's declared software is not a safe stand-in. The key set is a **superset** of `ess_versions`': a log whose ESS is identified but whose banner cannot be parsed appears here only. `null` under the same conditions as `ess_versions` |

Each input deck sits in the same directory as its log, under the ESS-specific
filename from `settings['input_filenames']`. Software with no entry in that map
(`gcn`, `torchani`, `mockter`, ...) yields `null`.

### Held-Fixed Constraints

`opt_constraints`, `freq_constraints` and `sp_constraints` each hold the
coordinates that were frozen for that calculation, parsed from the ESS input
deck or log. Each is `[]` when the deck records none or is not on disk. The
scanned coordinate of a rotor scan is *not* a constraint and never appears
here; a rotor scan's own frozen coordinates are under `rotor_scans[].constraints`.

| Field | Type | Description |
|---|---|---|
| `coordinate_type` | `str` | `"cartesian"`, `"distance"`, `"angle"` or `"dihedral"` |
| `atom_indices` | `list[int]` | The atoms defining the coordinate, in the source deck's own numbering |
| `index_base` | `int` | The numbering convention of `atom_indices`: `1` for Gaussian, `0` for Orca. ARC does **not** renumber them |
| `target_value` | `float?` | The value the coordinate was held at, exactly as the deck states it and never converted. `null` when the deck froze the coordinate without naming a value |
| `target_value_units` | `str?` | The unit `target_value` is in, never converted. `"degree"` for `angle` and `dihedral` on every ESS. For `distance` and `cartesian` it is `"angstrom"` for both a Gaussian ModRedundant coordinate and an Orca `%geom Constraints` entry — the unit Orca reads by default and the one ARC writes. Orca does **not** echo the unit its block was written in, so a hand-written Orca deck using Bohr carries a value this field does not describe |

### Frequency Hessian Method

| Field | Type | Description |
|---|---|---|
| `freq_hessian_method` | `str?` | `"analytic"`, `"finite_difference_gradient"`, `"finite_difference_energy"`, or `null` when ARC cannot state it |

`freq_hessian_method` records how the frequency job's Hessian was built, in TCKDB's
closed `HessianMethod` vocabulary. It is the provenance of the method **ARC
requested**, resolved through the documented behaviour of the ESS that ran it: ARC
states it only where the request settles the answer, and emits `null` everywhere
else rather than inferring one from weaker evidence.

The freq input deck is read in preference to the log, the deck being ARC's request
rather than an echo of it; the log is the fallback when the deck is not on disk. The
field is `null` when the species did not converge and when neither the deck nor the
log is on disk.

| ESS | Signal | Result |
|---|---|---|
| `gaussian` | route's `freq` carries `numer`/`numerical` | `finite_difference_gradient` |
| `gaussian` | route's `freq` carries `enonly` | `finite_difference_energy` |
| `gaussian` | bare `freq`, method `hf`/`rhf`/`uhf`, `mp2`, `cis`, `casscf` | `analytic` |
| `gaussian` | bare `freq`, R/U DFT functional (`b2plyp`, `b2plypd3`, `mpw2plyp` included) | `analytic` |
| `gaussian` | bare `freq`, method `mp3`, `mp4(sdq)`, `mp4(dq)`, `ccd`, `ccsd`, `cid`, `cisd`, `qcisd`, `bd` | `finite_difference_gradient` |
| `gaussian` | bare `freq`, method `rohf` | `finite_difference_gradient` |
| `gaussian` | bare `freq`, method `mp4` (i.e. MP4(SDTQ)), `mp5`, `ccsd(t)`, `qcisd(t)`, `qcisd(tq)`, `bd(t)`, `bd(tq)` | `finite_difference_energy` |
| `gaussian` | bare `freq`, `ro`-prefixed MP2/MP3/MP4 or coupled cluster | `finite_difference_energy` |
| `gaussian` | bare `freq`, `ro`-prefixed DFT, a double hybrid Gaussian does not document (see below), an option-bearing correlated spelling such as `mp4(full)`, any unlisted method, or a composite / semiempirical / force-field level | `null` |
| `orca` | keyword line carries `NumFreq` | `finite_difference_gradient` |
| `orca` | keyword line carries `NumFreq` **and** `NumGrad` | `finite_difference_energy` |
| `orca` | `AnFreq` or bare `Freq`, method HF or a non-double-hybrid DFT functional, no `RI-JK` | `analytic` |
| `orca` | `AnFreq` or bare `Freq`, any other method (MP2, DLPNO, coupled cluster, a double hybrid) or an `RI-JK` keyword line | `null` |
| `orca` | no keyword line readable, log carries an `ORCA SCF HESSIAN` header | `analytic` |
| `orca` | no keyword line readable, no such header | `null` |
| `pyscf` | multiplicity 1 | `analytic` |
| `pyscf` | multiplicity > 1 | `finite_difference_gradient` |
| any other ESS | — | `null` |

The Gaussian route is read free-format, as Gaussian reads it: `Freq=Numer`,
`Freq = Numer`, `Freq=(NoRaman, Numer)` and `Freq (Numer)` are one keyword with one
option list. A keyword the `freq` letters merely appear inside — `freqchk`,
`anharmonicfreq`, `opt=calcnumerfc` — is not that keyword, and a parenthesised group
belonging to a *following* keyword (`freq scf=(numer)`, `freq IOp(7/33=1)`) is not
that option list.

Gaussian never prints its analytic default, so a bare `freq` route is resolved from
the method name, matched as a whole token with a leading `u`/`r` spin prefix
stripped. `RO` is handled apart from `R`/`U`: Gaussian computes numerical
frequencies for ROHF, is energies-only for RO-MP*/RO-CC, and documents neither for
RO-DFT, which is therefore `null`. `mp4` alone means MP4(SDTQ).

A method name outside those tables is checked against a correlated-method pattern
(`mp3`-`mp9`, `cc`, `qci`, `ci`, `bd`, `cas` and `hf`, optionally spin-prefixed)
before the DFT rule is applied, and yields `null` when it matches. Gaussian's option
syntax admits many spellings the tables do not carry — `mp4(full)`, `MP4(SDTQ,Full)`,
`mp4sdq(full)`, `mp5(full)` — and `Level.deduce_method_type` types every one of them
as DFT, since its wavefunction list stops at `mp3`. Without the pattern those
spellings would be reported `analytic`, which is wrong for every one of them; with it
they are `null`. The pattern is deliberately anchored so that a DFT functional whose
name opens with the same letters keeps its analytic answer: `hfs` and `hfb` (Gaussian's
Slater and Becke88 exchange functionals), `hf3c`, `mpw3lyp`, `mpw2plyp` and `b2plyp`
are all left to the DFT rule.

The double hybrids Gaussian does not document an analytic Hessian for are excluded
from the DFT rule by **substring** match, matching how the Orca branch excludes the
same family: a name carrying `dsd`, `pwpb95`, `qidh`, `pbe0dh`, `pbe0-dh`, `b2gpplyp`
or `wb97x-2` is `null`. This covers spelling variants — `dsd-pbep86`, `revdsdpbep86`,
`dsd-blyp`, `pbe-qidh` — that an exact-match list missed. `b2plyp`, `b2plypd3` and
`mpw2plyp`, which Gaussian *does* implement with analytic second derivatives, are not
matched by any of those substrings and stay `analytic`.

A **composite** level yields `null`: the internal frequency step of a composite
method is the method's own choice, not ARC's request. Gaussian *log* text is not
consulted — the `Differentiating once with respect to nuclear coordinates` line is
printed by the analytic CPHF link and appears in every Gaussian frequency fixture,
so it distinguishes nothing.

The whole Gaussian branch keys on `Level.method_type`, so a method that ARC's type
deduction misclassifies yields no value: `cam-b3lyp` contains `am` and is typed
semiempirical, so it is reported `null` rather than `analytic`. That is the
conservative direction — a missing value, never a wrong one — but it is a limitation
of the type deduction rather than a statement about the functional.

On the Orca side the keyword line is read from the head of the file: a log's echoed
input block ends at `****END OF INPUT****` and the scan stops there, and in any case
after a few thousand lines, so a multi-hundred-megabyte log is not read through. When
no keyword line can be read at all — an archived log truncated to its tail — an
`ORCA SCF HESSIAN` header found within the first 50,000 lines is taken as analytic.
No numerical header is relied on for the reverse direction.

Orca documents `Freq` as an alias of `AnFreq`, which is why a bare `Freq` — what ARC
writes unless `use_num_freq` is set — is analytic, but only for the levels Orca
documents an analytic Hessian for. `NumFreq` differentiates gradients, or energies
when the gradients are themselves numerical (`NumGrad`). When no keyword line can be
read at all, an `ORCA SCF HESSIAN` header in the log is accepted as analytic; no
numerical header is relied on, none having been observed in an ARC fixture.

The PySCF rule is not re-derived here: `run_freq` in
`arc/job/adapters/scripts/pyscf_script.py` branches on the spin multiplicity alone —
multiplicity 1 builds an analytic RKS Hessian, and anything higher a central finite
difference of analytic gradients.

### Spin Diagnostic

`sp_spin_diagnostic` reports the S² spin contamination of the single-point
wavefunction. It is parsed from the sp log, falling back to the freq log and then
the opt/geo log (ARC may reuse the optimization output for the sp energy). It is
`null` when the species did not converge, and for restricted/closed-shell
calculations, whose logs print no `<S**2>` at all.

| Field | Type | Description |
|---|---|---|
| `s_squared` | `float` | The `<S**2>` value the ESS reported. Always present when the block is non-`null` |
| `s_squared_expected` | `float?` | The exact `<S**2>` for a pure spin state, recomputed from ARC's own `multiplicity` and falling back to the value in the log. **Omitted** when neither source yields a value |
| `s_squared_annihilated` | `float?` | The `<S**2>` after spin annihilation, when the ESS reports one. **Omitted** otherwise |
| `log` | `str` | Run-relative path of the ESS log the value was read from |

### Wavefunction Stability and the SCF Reference

`wavefunction_stability` carries the verdict of a wavefunction stability analysis,
and is `null` when no analysis was run, when its log is missing, or when the log
holds no verdict. `verdict` is one of `stable`, `internal_instability`,
`external_instability`, `unattributed_instability` or `unknown`.

`log` names the analysis log. Every other field of an ESS that follows an
instability rather than only reporting it describes one of two wavefunctions:
`verdict`, `lowest_eigenvalue`, `negative_eigenvectors` and `restricted` belong to
the wavefunction under test, while the energies and spin expectation values that
log also holds belong to the followed solution the ESS relaxed into.

| Field | Type | Description |
|---|---|---|
| `verdict` | `str` | The analysis verdict |
| `internal_instability` | `bool?` | Whether a spin-conserving instability was found |
| `external_instability` | `bool?` | Whether a spin-symmetry-breaking instability was found. `null` when the sector was not tested |
| `relaxations` | `[str]` | The relaxed constraint each external verdict names, e.g. `RHF -> UHF` |
| `negative_eigenvectors` | `[{label, eigenvalue}]` | The negative roots of the stability matrix |
| `lowest_eigenvalue` | `float?` | The smallest reported eigenvalue, negative or not |
| `restricted` | `bool?` | The reference that was tested |
| `invalidates_analytic_freq` | `bool?` | Whether the verdict puts the analytic frequencies outside their range of validity |
| `n_analyses` | `int?` | Number of analyses the log holds (ORCA) |
| `followed_to_stable` | `bool?` | Whether the ESS relaxed into a stable solution (ORCA) |
| `s_squared_after_follow` | `float?` | `<S**2>` of the followed solution (ORCA) |
| `measured_on_ts_guess` | `int?` | Index of the abandoned TS guess a carried-over verdict was measured on |
| `log` | `str?` | Run-relative path of the stability analysis log |

`scf_reference` reports which source decided the species' open-shell character and
which SCF references the sp and freq jobs actually ran with. It is always present.

| Field | Type | Description |
|---|---|---|
| `source` | `str?` | `declared` when the user declared more than one radical, `derived` when a measured stability verdict ARC acts on called for an unrestricted reference, `null` when the multiplicity alone decided |
| `declared_number_of_radicals` | `int?` | The user's declaration, when there is one |
| `verdict` | `str?` | The stability verdict the reference was derived from |
| `verdict_restricted` | `bool?` | The reference that verdict was measured on |
| `measured_on_ts_guess` | `int?` | Index of the abandoned TS guess the verdict was measured on |
| `sp_reference` | `str?` | The SCF reference the sp job ran with |
| `freq_reference` | `str?` | The SCF reference the freq job ran with |
| `reference_mismatch` | `bool?` | Whether the two differ. `null` when either is unknown |
| `log` | `str?` | Run-relative path of the log the verdict came from |

### Final Calculation Settings

These carry the calc-specific scientific knobs that defined the final job, as
distinct from level-of-theory identity and from scheduler/operational fields.
Today ARC can prove exactly one such setting from run state — which stage of the
two-stage optimization convention a calc represents — so the dicts hold only
`optimization_stage`, and the fields are `null` rather than fabricated whenever
that signal is absent.

| Field | Type | Description |
|---|---|---|
| `opt_final_settings` | `dict?` | `{'optimization_stage': 'fine'}` when a coarse stage ran and parsed; `null` for a single-stage optimization |
| `coarse_opt_final_settings` | `dict?` | `{'optimization_stage': 'coarse'}` under the same condition; `null` otherwise |
| `freq_final_settings` | `null` | Always `null`; ARC has no equally reliable signal for freq jobs yet |
| `sp_final_settings` | `null` | Always `null`; ARC has no equally reliable signal for sp jobs yet |

### Energy Corrections

`energy_corrections` is always present and is always a list. A correction is listed only
if the record has the E0 that an Arkane step gave it. Without that E0 the list is empty,
and `energy_correction_failures` says why. The list is also empty when no correction was
expected or none could be computed. Where a bond correction was expected, an `atom_energy`
record alone means that the record has an E0, and that ARC could not compute the bond
correction for its own record. With no `atom_energy` record there is no `bond_additivity`
one: Arkane stops at a missing atom energy, before the bond correction.

Every record here is a correction ARC **applied** to this species, never one it merely
configured. A `bond_additivity` record therefore appears only where the thermo statmech
run — the only Arkane run that applies a BAC — actually covered the species: one with
`compute_thermo` or `e0_only`, on a run that computes thermo, and never a transition state.
A species or TS that did not converge, or that was loaded from an Arkane YAML file, is not
corrected and has an empty list. Read the run-level `bac_type` as the request and this list
as the outcome.

| Field | Type | Description |
|---|---|---|
| `correction_type` | `str` | `"atom_energy"` or `"bond_additivity"` |
| `model` | `str` | `"arkane_atom_energy"`, or `"petersson"` / `"melius"` for BAC |
| `level_of_theory` | `dict?` | The ARC level of theory (a level dict) whose energies the correction was applied to — ARC's own `arkane_level_of_theory`, **not** an Arkane database key; `null` when unknown |
| `matched_arkane_key` | `str?` | The Arkane database key string (e.g. `"LevelOfTheory(method='wb97xd',basis='def2tzvp',software='gaussian')"`) that ARC matched in the section this correction's parameters live in: the atom-energy section for `atom_energy`, the Petersson or Melius bond-additivity section for `bond_additivity`. The two sections are searched independently, so the two records for one species may carry different keys — a key's method can also carry a refit vintage the run's own level does not (`b3lyp2023` for a job run at `b3lyp`). The atom-energy key is additionally the model chemistry ARC hands Arkane, so it is the key the totals in **both** records were computed under. `null` when nothing matched in that record's section |
| `total` | `dict` | `{value: float, unit: str}` — the applied correction total. `unit` is a closed vocabulary tied to `correction_type`: `hartree` for `atom_energy`, `kcal_mol` for `bond_additivity`. Same for `components[].parameter_unit`, by `component_kind` |
| `components` | `list` | Native per-atom / per-bond decomposition. Always present; `[]` when no decomposition is available, and deliberately emptied for a BAC whose bonds are not all parameterized (a partial decomposition would not sum to `total`) |
| `unparameterized_bonds` | `list[str]?` | **Petersson BAC only.** The bond types with no Petersson parameter, which Arkane skips while it applies the rest; not a failure. **Omitted** when every bond is parameterized |

Each **`components[]`** entry (from `arc/scripts/get_species_corrections.py`) is:

| Field | Type | Description |
|---|---|---|
| `component_kind` | `str` | `"atom"` for an AEC component, `"bond"` for a BAC component |
| `key` | `str` | The element symbol (AEC) or bond descriptor such as `"C-H"` (BAC) |
| `multiplicity` | `int` | How many times this atom or bond occurs in the species |
| `parameter_value` | `float?` | The raw table parameter for this key; `null` when the key is not parameterized |
| `parameter_unit` | `str` | The unit of `parameter_value` |
| `contribution_value` | `float?` | This component's signed contribution to `total`, in `total`'s unit; `null` when not computable. **This is the quantity that sums to `total`** — not `multiplicity * parameter_value`, which for an AEC differs from it in both sign and magnitude |
| `reference_atom_energies` | `dict?` | **AEC only.** `{unit: "hartree", applied_as: "subtracted", values: {element: float, ...}}` — Arkane's bare atomic electronic energies for this level. Reconstructing the correction as `sum(count * value)` is wrong in both sign and magnitude; use `components[].contribution_value`. **Omitted** when the run has no such table |
| `parameter_table` | `dict?` | **BAC only.** `{unit: "kcal_mol", values: {bond: float, ...}}` — the per-bond BAC parameters ARC actually used. **Omitted** when the run has no such table, unless `bac_type == 'p'` (so a Melius run never carries one), and unless the key matched in the BAC section is also the atom-energy key the totals were computed under |

`energy_correction_failures` lists the corrections ARC expected to record for this
species or TS that are missing from `energy_corrections`. **Omitted** (key absent, never
`null` or `[]`) when there are none. An atom-energy correction is expected for every
converged species or TS that was not loaded from an Arkane YAML file, once an atom-energy
key matched; a bond-additivity correction is expected where the run applies one (see
above), so a TS carries only `atom_energy` rows. The two lists are disjoint: a correction
type in neither list was not expected for this record. A row whose error starts with
`not applied:` says that Arkane did not apply the correction. Any other row says that ARC
could not compute the correction for its own record. The three `not applied:` texts are:

- `not applied: the Arkane <step> step gave no E0 for this record`: the step is the one in
  `statmech_failure` of the same record, which also has the cause.
- `not applied: no Arkane step gave an E0 for this record`: the record has no E0 and no
  `statmech_failure`, for example a reactant whose TS did not converge on a run without thermo.
- `not applied: Arkane stops at the atom energy`: a `bond_additivity` row of a record for
  which ARC has no value of the atom correction.

Each row is closed:

| Field | Type | Description |
|---|---|---|
| `correction_type` | `str` | `"atom_energy"` or `"bond_additivity"` |
| `scope` | `str` | `"species"`: the correction is missing for this species: the helper raised, or it returned no value, or Arkane stops before this correction, or the record has no E0. `"batch"`: the helper gave no result for this species: it failed as a whole, or this species is missing from its output. Any stderr is in `arc.log` |
| `error` | `str` | The last line of the helper's exception, or a text of ARC, which can have more than one line |

### Rotor Scans

`rotor_scans` is always a list, `[]` for monoatomic or non-converged species. It holds
one record per successful 1D rotor whose scan log parsed cleanly; rotors that fail any
of those conditions — unsuccessful, multi-dimensional, or unparseable — are skipped
entirely, so the list can be shorter than `statmech.torsions` and the matching
torsion's `source_scan_key` is then `null`. `constraints` (held-fixed coordinates,
excluding the scanned coordinate itself) is **omitted** when none were found, and
`result.zero_energy_reference_hartree` is **omitted** when the parser reports none.

**`result`** itself carries:

| Field | Type | Description |
|---|---|---|
| `dimension` | `int` | Always `1` — only 1D rotors are emitted here |
| `relaxed` | `bool?` | Whether the remaining degrees of freedom were optimized at each scan point. `true` for an ESS-native scan and for any `*_opt` directed scan, `false` for the rigid `brute_force_sp` family, and `null` when the scan type is not recognized. Not a constant: asserting `true` unconditionally would misdescribe every rigid scan |
| `zero_energy_reference_hartree` | `float?` | The absolute energy the relative curve is zeroed against. **Omitted** when the parser reports none |
| `coordinate` | `dict` | The scanned coordinate and requested grid, below |
| `samples` | `list` | One entry per parsed scan point |

**`result.coordinate`** describes the scanned coordinate and the requested grid:

| Field | Type | Description |
|---|---|---|
| `coordinate_type` | `str` | Always `"dihedral"` |
| `atom_indices` | `list[int]` | The 4 atoms defining the dihedral, in source order |
| `index_base` | `int` | Always `1` — the atom indices are 1-based |
| `unit` | `str` | Always `"degree"` |
| `sample_count` | `int` | Number of parsed scan points, matching `len(samples)` |
| `symmetry_number` | `int` | The rotor's symmetry number. **Omitted** unless ARC determined an integer symmetry of at least 1 |
| `requested_step_size` | `float?` | The step size the user requested, in degrees, read back from the ESS log rather than inferred from point spacing. **Signed**: negative for a scan that sweeps toward decreasing dihedral values, so the direction of a reversed scan is recorded rather than lost. Never `0` — a zero step is 'unknown', not a literal zero-degree grid. Gaussian only — other ESS raise `NotImplementedError` from the same parser, so this is **omitted** for them |
| `requested_start` | `float?` | The requested starting dihedral in degrees, taken from the geometry the scan was launched against. Grid metadata describing the extent that was *asked for* — **not** an anchor to add to a sample's `angle_degrees`, which is already absolute. **Omitted** without a `requested_step_size` or a computable dihedral |
| `requested_end` | `float?` | `requested_start + requested_step_size * steps`, where `steps` is the step count **requested** in the scan's ModRedundant header — not the number of completed points, so a truncated scan still reports the span that was asked for. Falls back to `sample_count - 1` only when the requested count is unavailable. Because `requested_step_size` is signed, a reversed scan ends **below** `requested_start`. Deliberately not wrapped into `[-180, 180]`, so a full rotation ends at `start ± 360` rather than back at `start`. **Omitted** under the same condition as `requested_start` |

#### `result.samples[]`

One entry per parsed scan point, in the order the ESS reported them.

| Field | Type | Description |
|-------|------|-------------|
| `source_index` | `int` | The point's 0-based position in the parsed scan, so a sample can be traced back to the log |
| `angle_degrees` | `float` | **The absolute dihedral, not a displacement.** The value of the scanned internal coordinate at this point, in degrees, measured on *this point's own geometry* at `coordinate.atom_indices` — so it agrees by construction with what a consumer recomputes from the `geometry_xyz` published beside it, and nothing has to be added back to it. The sequence is unwrapped and never folded into a `0-360` window: a full rotation that starts at `59.867` ends at `419.867` (the same angle modulo 360) so the curve stays monotone across the closing step, and a scan that sweeps toward decreasing values goes below its start and may go negative. A scan whose points do not all yield a measurable dihedral is **not published at all** — there is no absolute coordinate for it and a displacement is not a substitute |
| `relative_energy_kj_mol` | `float` | Electronic energy in kJ/mol relative to the lowest point of *this* scan, so the largest value is the torsional barrier. The zero is `result.zero_energy_reference_hartree` when that field is present |
| `electronic_energy_hartree` | `float` | The point's absolute electronic energy in Hartree. **Omitted** (key absent, never `null`) when the ESS adapter has no Hartree-preserving parse or its list did not align 1:1 with the energies |
| `geometry_xyz` | `str` | The point's geometry as an XYZ block. **Omitted** (key absent, never `null`) when per-point geometries were unavailable or did not align 1:1 with the energies; coverage is all-or-nothing, never partial |

### Thermochemistry

`thermo` is `null` for non-converged species or species without thermo data.

| Field | Type | Description |
|---|---|---|
| `h298_kj_mol` | `float` | Standard enthalpy at 298 K (kJ/mol) |
| `s298_j_mol_k` | `float?` | Standard entropy at 298 K (J/(mol K)) |
| `tmin_k` | `float?` | Minimum temperature (K) |
| `tmax_k` | `float?` | Maximum temperature (K) |
| `standard_state_pressure_pa` | `float?` | Standard-state pressure (Pa) that `s298_j_mol_k`, the NASA polynomials and every `thermo_points` entropy and free energy belong to. Recovered by `arc/scripts/save_arkane_thermo.py` from RMG's translational partition function — the one place the standard state enters a statmech result — rather than restated as a literal. Arkane runs at 1 atm (101325 Pa) and exposes no way to change it, so every record of a run carries the same value; a consumer that assumes 1 bar is wrong by about 0.11 J/(mol K) in S. `null` when the thermo did not come from a statmech run that recorded one, which is the case for every `output.yml` written before this field existed |
| `thermo_points` | `list?` | Tabulated per-temperature thermochemistry (see below) |
| `nasa_low` | `dict?` | Low-temperature NASA polynomial |
| `nasa_high` | `dict?` | High-temperature NASA polynomial |

**`thermo_points`** entries (one per evaluation temperature; `temperature_k` is required, all others are optional but emitted by default when produced via `arc/scripts/save_arkane_thermo.py`):

| Field | Type | Description |
|---|---|---|
| `temperature_k` | `float` | Temperature (K) |
| `cp_j_mol_k` | `float?` | Heat capacity at constant pressure (J/(mol K)) |
| `h_kj_mol`    | `float?` | Enthalpy at this temperature (kJ/mol) |
| `s_j_mol_k`   | `float?` | Entropy at this temperature (J/(mol K)) |
| `g_kj_mol`    | `float?` | Gibbs free energy at this temperature (kJ/mol) |

**`nasa_low` / `nasa_high`**:

| Field | Type | Description |
|---|---|---|
| `tmin_k` | `float` | Polynomial validity range minimum (K) |
| `tmax_k` | `float` | Polynomial validity range maximum (K) |
| `coeffs` | `list[float]` | 7 NASA polynomial coefficients |

### Statistical Mechanics

`statmech` is `null` for monoatomic or non-converged species.

| Field | Type | Description |
|---|---|---|
| `e0_kj_mol` | `float?` | Ground-state energy (kJ/mol) |
| `spin_multiplicity` | `int?` | Spin multiplicity |
| `optical_isomers` | `int?` | Number of optical isomers |
| `optical_isomers_cause` | `str?` | Optional. Why ARC wrote `optical_isomers` into the Arkane file: `n = 2` for a chiral optimised geometry, unless the treated rotors reach its mirror image (`1`). The rule is exact only within the independent 1D-rotor model. Each cause states D, the largest signed-torsion deviation (degrees) from the aligned mirror image, e.g. `mirror well reached by the C2-C3 rotor (D = 8.7 deg)` or `C2-C3 torsion harmonic: scan failed (...), mirror well counted by n (D = 131.4 deg)`. `not determined: <reason>` when ARC omitted the key and Arkane estimated it from the point group. `null` when no Arkane file was generated |
| `is_linear` | `bool?` | Whether the molecule is linear |
| `external_symmetry` | `int?` | External symmetry number |
| `point_group` | `str?` | Point group (e.g. `C2v`) |
| `rigid_rotor_kind` | `str` | `"linear"` or `"asymmetric_top"`. The builder has a third `"atom"` branch, but `statmech` is `null` for monoatomic species, so it never reaches `output.yml` |
| `harmonic_frequencies_cm1` | `list[float]?` | Harmonic frequencies (cm-1) as parsed from the ESS, **unscaled** — `freq_scale_factor` has *not* been applied, although it has been applied to `statmech.e0_kj_mol`, so recomputing ZPE from this list will not reproduce `e0_kj_mol` unless you scale first. For TSs **every** negative (imaginary) frequency is dropped, not only the reaction mode — a TS that legitimately carries additional small imaginary modes (which `check_imaginary_frequencies` permits) loses those too, so the list can be shorter than the species' true mode count. Non-TS species are not filtered at all |
| `torsions` | `list` | Internal rotation data (see below) |
| `rejected_torsions` | `list` | Rotors ARC evaluated and rejected (see below). **Optional in the schema** — not in `statmech`'s `required` list — unlike every other field in this table. This version of the writer always emits it (`[]` when there is nothing to report, never omitted), but a consumer reading documents from other producers, or from before this key existed, must tolerate its absence rather than assuming `[]` |
| `ring_check_dropped_bonds` | `list` | TS only: the TS 2D-graph bonds the reactive ring check dropped, each with 1-indexed `atoms`, `distance_angstrom` and `ratio` (distance over the single bond length). A bond is dropped when its ratio in the TS geometry exceeds the cut (1.8) and the reaction neither forms nor breaks it. `[]` for a well or when nothing was dropped. Optional in the schema; always emitted by this writer |
| `harmonic_fallback_torsions` | `list` | Every torsion Arkane did **not** treat as a hindered rotor, so it stays a harmonic mode of the frequency calculation (see below). Unlike `rejected_torsions`, it also carries pending (`success is None`) rotors, ring torsions, and torsions skipped because rotor scans were turned off. Optional in the schema; always emitted by this writer |
| `n_harmonic_fallback_torsions` | `int` | Number of `harmonic_fallback_torsions` entries whose `cause` is neither `"ring"` nor `"reactive ring"`: torsions that could have been hindered rotors and were not. `0` when every rotor was treated. Optional in the schema |
| `n_ring_torsions` | `int` | Number of `harmonic_fallback_torsions` entries whose `cause` is `"ring"` or `"reactive ring"` (structural, not failures). Optional in the schema |

**`torsions`** entries (only successful rotors):

| Field | Type | Description |
|---|---|---|
| `symmetry_number` | `int?` | Torsional symmetry number |
| `treatment` | `str` | `"hindered_rotor"` or `"free_rotor"` |
| `dimension` | `int` | Rotor dimensionality. `1` for an ordinary rotor. ND directed rotors are reported here with their real dimensionality — `rotor_scans` remains 1D-only, so an ND torsion always has `source_scan_key: null` |
| `atom_indices` | `list[int]?` | 4-atom dihedral defining atoms (1-indexed). For an ND rotor (`dimension > 1`) this is a **list of lists**, one quartet per dimension |
| `pivot_atoms` | `list[int]?` | 2-atom rotation axis (1-indexed). For an ND rotor this is a **list of pairs**, one per dimension |
| `barrier_kj_mol` | `float?` | Torsional barrier height (kJ/mol). `null` for an ND rotor (`dimension > 1`), whose barrier cannot be derived from a 1D scan parse |
| `source_scan_key` | `str?` | The `rotor_scans[].key` (e.g. `"scan_rotor_3"`) this torsion was derived from. `null` when `rotor_scans` holds no record for that rotor, so the reference can never dangle |

**`harmonic_fallback_torsions`** entries:

| Field | Type | Description |
|---|---|---|
| `pivot_atoms` | `list[int]?` | 2-atom rotation axis (1-indexed), shaped as in `torsions` |
| `atom_indices` | `list[int]?` | 4-atom dihedral (1-indexed), shaped as in `torsions`. `null` for a ring torsion whose bond has no dihedral with four distinct atoms (e.g., the O-O bond of dioxirane) |
| `cause` | `str` | `"scan failed"` (`success is False`), `"scan stopped (lower conformer found)"` (`success is None` after a change-conformer troubleshooting), `"scan not completed"` (`success is None` otherwise), `"TS reaction zone"` (pivots in the TS reaction zone, code `pivTS`), `"reactive ring"` (torsion in the TS reactive ring), `"TS graph contradicts the geometry"` (the rotor top in the TS 2D graph differs from its top in the TS geometry, or the graph and the geometry are in different atom orders), `"ring"` (a bond in a ring of the 2D graph that is single and non-aromatic in every resonance structure; never a rotor candidate), `"user choice"` (rotor scans turned off), or `"not scanned (BDE fragment)"` (a bond-dissociation fragment, whose rotors ARC does not scan) |
| `reason` | `str` | The recorded `invalidation_reason`, whitespace-normalized; `""` when none was recorded |

The same list is written as a `# Harmonic fallback:` comment into each species and TS Arkane input file, logged, and
added to that label's `warnings` in `output/status.yml`.

**`rejected_torsions`** entries (rotors ARC evaluated and rejected, i.e. `rotors_dict` entries whose `success` is `False`):

A rotor's `success` field is three-state: `None` means pending — not yet
started, mid-troubleshooting, or scanning against a previous/lower
conformer — and is *not* a rejection, so pending rotors are simply **absent**
from `rejected_torsions`, the same way they are absent from `torsions`
today; there is no separate "was this rotor attempted" signal. `False` means
ARC genuinely rejected the rotor, either after convergence invalidated it or
because it determined the coordinate isn't a torsion at all. Only
`success is False` rotors appear here.

A rejected rotor never gets a `rotor_scans` record — `rotor_scans` (see above)
holds only *successful* 1D rotors — so a rejection's evidence is recorded
directly on the entry rather than by reference, as `source_log`, whenever a
scan log for the rotor is found on disk when `output.yml` is written.

**`source_log`'s presence or absence is *not* a reliable discriminator
between rejection causes.** An earlier version of this document claimed
that presence of `source_log` meant "we scanned this rotor and rejected the
result" and absence meant "this coordinate was never treated as a torsion."
That claim is false: `source_log` is populated only when
[`_resolve_scan_path`](../arc/output.py) finds the file *actually present on
disk* at write time, and there are several reachable ways for a genuinely
scanned, genuinely rejected rotor to have no surviving log:

- A restart-restored rejected rotor's stale relative `scan_path` is only
  repaired for rotors where `success` is truthy (see `arc/main.py`), so a
  rejected rotor's path routinely fails the on-disk check even though the
  rotor was scanned.
- A failed directed scan has its `scan_path` deliberately blanked to `''`
  while still recording a real, non-empty `invalidation_reason` (see
  `Scheduler.check_directed_scan` in `arc/scheduler.py`) — the scan ran and
  failed, but the record looks identical to "never scanned."
- A TS reaction-zone pivot exclusion (see `arc/checks/ts.py`) sets
  `success = False` for a policy reason, typically before any scan is
  attempted at all — a different kind of rejection than either of the above.

ARC's `rotors_dict` does not currently distinguish these rejection stages
from a genuine "not a torsion" determination. `invalidation_reason` is the
only signal available for telling them apart, and it is free-text and
imperfect — do not rely on `source_log`'s presence or absence as a
substitute.

| Field | Type | Description |
|---|---|---|
| `rotor_index` | `int` | The rotor's key in `rotors_dict` — its identifying index among the species' rotors, not an atom index |
| `invalidation_reason` | `str` | ARC's recorded reason(s) the rotor was rejected, verbatim. An empty string means ARC recorded no specific reason — it is not fabricated into something more descriptive. This is accumulated with `+=` across troubleshooting rounds, so it may hold more than one concatenated reason rather than a single discrete one |
| `atom_indices` | `list[int]?` | 4-atom dihedral defining atoms (1-indexed). For an ND rotor (`dimension > 1`) this is a **list of lists**, one quartet per dimension. `null` when `rotors_dict` has no `scan` entry for this rotor |
| `pivot_atoms` | `list[int]?` | 2-atom rotation axis (1-indexed). For an ND rotor this is a **list of pairs**, one per dimension. `null` when `rotors_dict` has no `pivots` entry for this rotor |
| `dimension` | `int` | Rotor dimensionality, exactly as the successful torsion shape's `dimension`. `1` for an ordinary 1D rotor; higher for an ND directed rotor |
| `source_log` | `str?` | The rejected rotor's scan log path, relative to the project directory, recorded directly from `rotors_dict`'s `scan_path` rather than via a `rotor_scans` key, since this rotor has no `rotor_scans` record. A log that lies outside the project directory is not part of the export and yields no path at all (same treatment `rotor_scans[].source_log` gets), so this field is absent for it too. **Omitted** (never `null`) when `rotors_dict` records no on-disk scan for this rotor at write time. See the note above: absence does not mean the rotor was never a torsion |

---

## Transition States

`transition_states` is a list of entries that include **all species fields above**, plus:

| Field | Type | Description |
|---|---|---|
| `is_ts` | `true` | Always `true` |
| `freq_n_imag` | `int?` | The **number** of imaginary frequencies found, `null` when non-converged or monoatomic. Usually `1` for a well-behaved TS, but ARC permits additional small imaginary modes, so `2` or more is a legitimate value — do not treat this field as a converged-TS flag |
| `imag_freq_cm1` | `float?` | The most negative imaginary frequency (cm-1), i.e. the reaction mode |
| `imaginary_frequencies_cm1` | `list[float]?` | All imaginary frequencies (cm-1), including any additional small ones beyond the reaction mode |
| `chosen_ts_method` | `str?` | The TS search method that was selected |
| `successful_ts_methods` | `list[str]?` | All TS methods that succeeded |
| `skipped_ts_methods` | `dict[str, str]?` | TS adapters that never ran because their engine is not available, each mapped to the cause. A skip is not a failure. Null when none was skipped. Always written from this version on; optional in the schema only so older records validate. A project restarted from a record written before this field keeps such adapters among its unsuccessful methods |
| `ts_guesses` | `list[dict]` | Sanitized provenance for the chosen guess: `index`, `chosen`, `method`, and merged `method_sources` |
| `neb_log` | `str?` | Run-relative path to the NEB log. Taken from the run's `neb` path slot, falling back to the chosen TS guess's log when that guess's method is `orca_neb` |
| `gsm_log` | `str?` | Run-relative path to the selected GSM stringfile. Taken from the run's `gsm` path slot, falling back to the chosen TS guess's log when that guess's method is `xtb_gsm` |
| `irc_logs` | `list[str]` | Run-relative paths to IRC logs |
| `irc_log_directions` | `list[str?]` | Which branch of the reaction path each log traversed, in lockstep with `irc_logs`. A closed vocabulary — `"forward"`, `"reverse"`, or `null` when ARC recorded no direction for that log — because this is the one field where a wrong value silently swaps reactant and product |
| `irc_converged` | `bool?` | **Whether the IRC jobs completed, not whether the IRC validated the TS.** It becomes `true` once both IRC directions finished, whatever their endpoints turned out to be, and is `null` when the run did not request IRC. The validation verdict is `ts_checks.IRC` |
| `ts_checks` | `dict` | ARC's own verdicts on this transition state (see below) |
| `rxn_label` | `str?` | Reaction label this TS belongs to |
| `thermo` | `null` | Always `null` for transition states |
| `aec_method_mismatch` | `null` | Always `null` for transition states |

### TS Validation Verdicts

`ts_checks` is the transition state's provenance: one verdict per validation ARC
runs. `true` is a pass, `false` a failure, and `null` means the check did not run
or reached no conclusion — **`null` is not a failure**, and a TS whose checks are
all `null` has not been shown to be wrong, only left unvalidated.

| Field | Type | Description |
|---|---|---|
| `E0` | `bool?` | The zero-point-corrected energy of the TS lies above both reaction wells |
| `e_elect` | `bool?` | The electronic energy of the TS lies above both reaction wells |
| `IRC` | `bool?` | The intrinsic reaction coordinate connects this TS to the reaction's own reactants and products. This — not `irc_converged` — is the IRC verdict |
| `freq` | `bool?` | The frequency calculation yielded exactly one imaginary mode, of a magnitude consistent with the reaction |
| `NMD` | `bool?` | The imaginary mode's normal mode displacement moves the atoms whose bonds the reaction forms and breaks |
| `warnings` | `str` | Free text accumulated by the checks above; `""` when none raised anything |

---

## Reactions

`reactions` is a list of entries, one per reaction.

| Field | Type | Description |
|---|---|---|
| `label` | `str` | Reaction label |
| `reactant_labels` | `list[str]` | Species labels of reactants |
| `product_labels` | `list[str]` | Species labels of products |
| `family` | `str?` | Reaction family |
| `multiplicity` | `int?` | Reaction spin multiplicity |
| `ts_label` | `str?` | Label of the associated transition state |
| `kinetics` | `dict?` | Fitted kinetics (see below); `null` if not computed |
| `long_kinetic_description` | `str` | ARC's verbose description of how the rate coefficient was obtained. **Omitted** (key absent) when the reaction carries no such description |
| `ts_validation_caution` | `str` | A non-blocking caution: an IRC was requested for the TS and `ts_checks.IRC` of the TS is `null`, so the TS was not confirmed to connect this reaction's reactants and products. The rate is kept. Always starts with `IRC NOT CONFIRMED (<cause>)`, so a consumer can match on that prefix. The cause is `IRC job failed` (an IRC job gave no usable endpoint: the server errored it, or it ended on an ESS error before its path got 5 kJ/mol below the TS; its cause, with how far its path got, is in the TS's `ts_checks.warnings`), `endpoint opt not converged` (an IRC endpoint has no optimized geometry, so the endpoints were never compared), `comparison inconclusive` (both endpoints were optimized but could not be compared with the wells), or `IRC not completed` (no other cause applies). **Omitted** (key absent) when `kinetics` is `null`, when no IRC was requested for the TS (as for a TS loaded from an Arkane YAML file, on which ARC runs no jobs), or when `ts_checks.IRC` is `true` or `false` |
| `ts_adapter_failures` | `list[dict]` | TS search adapters that raised an exception for this reaction. ARC logged each one's traceback at ERROR and went on with the other adapters; an adapter whose job had already reached a queue keeps that job tracked, any other is skipped. Each entry has `adapter`, `exception_type` and `message` (the first line of the exception message, or the type name when it is empty). `[]` when no adapter raised |

**`kinetics`**:

| Field | Type | Description |
|---|---|---|
| `A` | `float?` | Pre-exponential factor |
| `A_units` | `str?` | Units of `A`, verbatim from the fit. Not pinned by the schema because it follows the reaction's molecularity (`s^-1` unimolecular, `cm^3/(mol*s)` bimolecular, and so on) — read it, never assume it |
| `n` | `float?` | Temperature exponent |
| `Ea` | `float?` | Activation energy |
| `Ea_units` | `str?` | Units of `Ea`, verbatim from the fit (`kJ/mol` or `kcal/mol`). Not pinned for the same reason as `A_units`: ARC reports the source's unit rather than converting |
| `T0_k` | `float?` | The reference temperature (K) of `k = A (T/T0)^n exp(-Ea/RT)`. `A` and `n` cannot be interpreted without it |
| `Tmin_k` | `float?` | Minimum fitted temperature (K) |
| `Tmax_k` | `float?` | Maximum fitted temperature (K) |
| `dA` | `float?` | **Multiplicative** uncertainty factor on `A`, dimensionless, as Arkane reports it (`dA = *|/ 1.48466`). The one-sigma band is `[A / dA, A * dA]` — **not** `A ± dA`. This is why it has no units sibling: unlike `dEa` there is no unit to carry |
| `dn` | `float?` | **Additive** uncertainty on `n`: the band is `n ± dn`. Dimensionless |
| `dEa` | `float?` | **Additive** uncertainty on `Ea`: the band is `Ea ± dEa`, in `dEa_units` |
| `dEa_units` | `str?` | Units of dEa |
| `n_data_points` | `int?` | Number of data points used in fitting |
| `tunneling` | `str?` | The tunneling correction applied to the fitted `A`/`n`/`Ea`, stamped by the Arkane run that produced them (currently `"Eckart"`). `null` when the kinetics did not come from that run — user-supplied in the input YAML, restored from a restart file, or produced by a non-Arkane statmech adapter — because those carry no tunneling correction. Never defaulted from the template constant: a consumer must be able to tell "Eckart was applied" from "nothing is known" |
