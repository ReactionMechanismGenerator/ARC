.. _TS_search:

Transition State Search
=======================

ARC can automatically search for and validate transition states (TSs) for a wide
range of reaction types, from fast heuristic builders to machine-learning and
reaction-path approaches. This section describes the currently supported TS-search
methods and how to use them through ARC input files.

All methods are registered as **TS adapters** and configured via the ``ts_adapters``
list in the ARC input file. ARC tries each adapter in order and collects all
resulting TS guesses for downstream optimization and validation (energy, frequency,
and IRC).

How ARC chooses the reaction family
-----------------------------------

The reaction family decides which TS adapters run and which atom map they use, so when several
families of ``rmg_family_set`` match a reaction, ARC chooses one in four steps. First, the direction
gate: if any family matches in the forward direction, the families that match only in reverse are
dropped. Second, the radical gate: if a reactant has unpaired electrons, the families whose recipe
neither gains nor loses a radical are dropped, provided that at least one family is kept and at least
one is dropped. Third, the most specific family rule: the reaction center of a match is the set of
reactant atoms that the family recipe acts on (template labels that no recipe step names, such as a
ring path, do not count), and when the center of one family's match strictly contains the center of
another family's match, the larger family describes more of the same change and is ranked above the
smaller one. Fourth, the families that remain are ranked by the fewest bonds their recipe forms or
breaks, then by the fewest bonds whose order it changes, then by their order in the family set; this
is all that orders families with equal centers. ARC logs every matched family and the one it uses,
and ``output.yml`` lists, for each reaction, ``family_candidates`` (each with the gate that dropped
it, if any), ``n_family_candidates`` (the number left after both gates), and ``family_source``
(``rule``, ``input``, or ``restart_legacy``). To use a different family, set ``family`` for the
reaction in the input file; a family set by the user always wins.

**Overlap ties.** Two families can give the same products through different bond changes, with
centers that overlap without one containing the other. These are two reaction channels, and the
most specific family rule does not choose between them; the fourth step does, by bond-change counts
and family order, which carries no chemistry. ARC then warns that the reaction is an overlap tie,
searches only the first family's channel, and writes ``family_tie`` next to the rate in
``output.yml``: the families matched, the one searched, and the ones not searched. The computed rate
is for the searched channel only. For an identity reaction both TSs connect the same wells, so the
IRC check passes for either channel. To search a specific channel, set ``family`` for the reaction in
the input file. For a degenerate H shift in an alkyl radical that ``1,2_shiftC`` also matches, ARC
searches ``1,2_shiftC`` unless the input sets ``family: intra_H_migration``. For example, the
degenerate 1,4-H shift of n-butyl, ``[CH2]CCC <=> [CH2]CCC``, also matches ``1,2_shiftC`` (a 1,2
alkyl shift, which is not observed in alkyl radicals); to compute the H shift, set
``family: intra_H_migration``.

**Identity reactions.** For an identity reaction, both channels connect the same wells, so the IRC check cannot tell which channel a TS belongs to. ARC marks identity reactions in output.yml. If the family ARC reports is not the channel you want, set family.

**Where the rule acts.** Over the training reactions of the RMG families in ``rmg_family_set``,
both for the default set (8,204 reactions) and for the default set extended with the families that
ARC's atom map supports (8,278 reactions), and over a set of designed pericyclic reactions, one
family pair nests:

- ``6_membered_central_C-C_shift`` over ``1,3_sigmatropic_rearrangement``, in Cope-type reactions
  such as ``C=CCC(C)C=C <=> CC=CCCC=C``: the suprafacial [3,3] shift through a chair TS is thermally
  allowed, while the suprafacial [1,3] carbon shift to the same product is forbidden.

The overlap ties found are ``intra_H_migration`` and ``intra_halogen_migration``, each with
``1,2_shiftC`` (in degenerate and some cyclic radicals), and ``Intra_R_Add_Endocyclic`` with
``Intra_R_Add_Exocyclic``. A pair of families that never matched the same reaction in this survey
may still nest, or tie, for other reactions.

ARC-native methods
------------------

These methods are implemented directly inside ARC and do not require any external
package beyond the standard ARC environment.

Heuristics adapter
^^^^^^^^^^^^^^^^^^

ARC includes an internal TS-guess adapter named ``heuristics``. The implementation
lives in ``arc/job/adapters/ts/heuristics.py`` and runs incore; it generates
candidate TS geometries directly from the mapped reactant and product wells and the
RMG reaction-family template rather than submitting a separate external TS-search
program. It does not perform any electronic-structure calculation; TS construction is
purely geometric.

The current heuristic adapter supports:

- ``H_Abstraction`` reactions
- ``carbonyl_based_hydrolysis`` reactions
- ``ether_hydrolysis`` reactions
- ``nitrile_hydrolysis`` reactions

Use it by listing ``heuristics`` under ``ts_adapters``:

.. code-block:: yaml

   ts_adapters:
     - heuristics

.. graphviz::
   :caption: How the heuristic TS adapter fits into an ARC run.

   digraph heuristic_ts {
      graph [rankdir=LR, bgcolor="transparent"];
      node [shape=box, style="rounded,filled", fillcolor="#f5f7fa", color="#9fb3c8", fontname="Helvetica"];
      edge [color="#5b6676", fontname="Helvetica"];

      rxn [label="ARCReaction\nmapped wells"];
      family [label="Reaction family"];
      heuristics [label="heuristics.py"];
      guesses [label="TSGuess objects\nXYZ geometries"];
      opt [label="TS optimization"];
      validate [label="frequency / IRC\nvalidation"];

      rxn -> family -> heuristics -> guesses -> opt -> validate;
   }

Hydrogen abstraction heuristic TS search
""""""""""""""""""""""""""""""""""""""""

For RMG ``H_Abstraction`` reactions, the heuristic adapter constructs TS guesses
for reactions of the form:

.. code-block:: text

   R1-H + R2 <=> R1 + R2-H

The algorithm identifies the transferred hydrogen and the two reacting centers
from the mapped reaction, combines reactant/product geometries with the abstracted
hydrogen between the donor and the acceptor, and scans the approach dihedral at a
configurable increment to generate multiple rotamer guesses. The breaking donor--H
bond and the forming H--acceptor bond are set independently, each by the element of
its partner atom:

.. list-table::
   :header-rows: 1

   * - Partner element
     - Breaking D--H (by donor), Å
     - Forming H--A (by acceptor), Å
   * - C
     - 1.31
     - 1.37
   * - N
     - 1.23
     - 1.30
   * - O
     - 1.19
     - 1.26

These are the per-element medians over 1670 DFT-optimized H-abstraction transition
states. A bond to any other partner element (e.g. H, S or a halogen) is set to 1.2
times the respective bond of the reactant or product well. The
``dihedral_increment`` keyword controls the rotational scan resolution (default 30°;
smaller values yield more guesses). Duplicate and colliding geometries are filtered
before ARC stores the remaining guesses as ``TSGuess(method='Heuristics')`` entries.

At minimum, the reaction must have:

- A recognized ``H_Abstraction`` family assignment.
- 3D coordinates for all reactant and product wells.
- Atom mapping between reactants and products, including the transferred H.
- ``heuristics`` enabled in ``ts_adapters``.

Example input pattern:

.. code-block:: yaml

   project: h_abstraction_example

   ts_adapters:
     - heuristics

   species:
     - label: methane
       smiles: C
     - label: OH
       smiles: "[OH]"
     - label: methyl
       smiles: "[CH3]"
     - label: water
       smiles: O

   reactions:
     - label: methane + OH <=> methyl + water
       reactants:
         - methane
         - OH
       products:
         - methyl
         - water

ARC then uses the heuristic guesses as normal TS candidates: it optimizes them,
checks for a single meaningful imaginary frequency, optionally runs IRCs, and
uses the successful TS in kinetics processing.

Neutral hydrolysis TS search
""""""""""""""""""""""""""""

ARC supports automated TS generation and validation for **neutral hydrolysis reactions**.
This capability is designed to start from a high-level reaction definition (e.g., SMILES-defined reactants/products)
and proceed through TS generation, optimization, and validation without requiring manual TS construction.

Supported sub-families
~~~~~~~~~~~~~~~~~~~~~~~
The current implementation supports the following neutral hydrolysis sub-families:

- Ester hydrolysis
- Amide hydrolysis
- Acyl halide hydrolysis
- Ether hydrolysis
- Nitrile hydrolysis

How it is used
~~~~~~~~~~~~~~
To run neutral hydrolysis TS search, define the reacting species and the overall reaction in the input file
(see ARC's examples folder for an input file that executes a neutral hydrolysis TS search).
At minimum, specify:

- The participating species (e.g., SMILES, xyz, InChI, or adjacency list)
- A reaction string connecting the species labels (e.g., ``A + H2O <=> products``)
- The TS generation adapter(s) under ``ts_adapters`` (in this case, use: ``['heuristics']``)
- The electronic structure levels used for optimization/validation (e.g., ``opt_level``, ``freq_level``, ``irc_level``)

What ARC does
~~~~~~~~~~~~~
For neutral hydrolysis reactions, ARC performs the following general steps:

1. Identify the relevant reactive atoms based on the reaction family definition.
2. Generate one or more chemically reasonable TS guesses for the hydrolysis transformation.
3. Optimize the TS candidates that pass internal filtration.
4. Validate the TS using vibrational frequency and IRC calculations.

Quaternary ammonium degradation TS search
""""""""""""""""""""""""""""""""""""""""""

The ``heuristics`` adapter also generates TS guesses for the degradation of quaternary ammonium (QA) cations by
hydroxide, in three ARC families (implemented in ``arc/job/adapters/ts/heuristics_qa.py``):

- ``qa_sn2`` - SN2 attack of the hydroxide at a carbon bonded to the QA nitrogen, releasing a tertiary amine.
- ``qa_ring_opening`` - the same SN2 attack when the broken C-N bond is in a ring, giving a single amino alcohol.
- ``qa_hofmann`` - Hofmann (E2) elimination of a beta hydrogen, giving an alkene and a tertiary amine.
  A ring-opening Hofmann elimination (a C-N bond in a ring) is not covered by this family.

Microsolvated species
~~~~~~~~~~~~~~~~~~~~~

The hydroxide is represented with one explicit water molecule, since the water is hydrogen-bonded to the attacking
hydroxide in the TS. The water-containing species are written as single (disconnected) ARC species:

- the hydroxide as ``[OH-].O`` (OH\ :sup:`-`\ ·H\ :sub:`2`\ O),
- the SN2 and ring-opening alcohol product together with the water, e.g., ``CO.O``,
- the Hofmann water product as a water dimer, ``O.O``.

For example, the SN2 degradation of tetramethylammonium is ``C[N+](C)(C)C + [OH-].O <=> CO.O + CN(C)C``.
The computed rate coefficient therefore refers to the QA cation reacting with OH\ :sup:`-`\ ·H\ :sub:`2`\ O,
and the thermodynamic properties of these clusters are those of the microsolvated cluster, not of the free ions or
molecules. For this reason, set ``compute_thermo: False`` unless the cluster thermochemistry is of interest.

The TS guesses are optionally ranked by a UMA single point, keeping the best-ranked ones
(set ``UMA_TS_GUESS_PREFILTER = True`` in ``~/.arc/settings.py``; requires the ``uma_env`` environment).

Linear interpolation adapter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``linear`` adapter is an in-core adapter that generates TS guess geometries by
interpolating internal coordinates (Z-matrices) between reactant and product. It
handles both isomerization (A ⇌ B) and addition/dissociation (A ⇌ B + C) reactions,
covering many families that ``heuristics`` does not support.

For **isomerization** reactions, a strategy pipeline is executed for each reaction
path identified from the RMG template:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Strategy
     - Description
   * - Ring scission
     - Folds the reactant chain into a ring, then stretches breaking bonds.
       Used for ring-opening reactions discovered in reverse.
   * - Direct contraction
     - Moves a terminal group toward its forming-bond partner. Useful for
       radical ring-closure reactions (e.g., Intra_R_Add_Exocyclic).
   * - Ring closure
     - Rotates backbone torsions to close a forming bond into a ring.
   * - Z-matrix interpolation
     - The core method. Builds two Z-matrix chimeras (Type R from the
       reactant topology, Type P from the product topology), blends them at
       the interpolation weight, and converts back to Cartesian coordinates.
       Only coordinates referencing reactive atoms are interpolated; spectator
       coordinates are kept from the source geometry.
   * - 3-center shift
     - Repositions a migrating atom (e.g., halogen, sulfur) between its
       donor and acceptor for 1,2-shift reactions.

For **addition/dissociation** reactions, the adapter starts from the unimolecular
species and:

1. Identifies which bonds to cut using the RMG template or combinatorial
   fragmentation.
2. Stretches the fragments apart to Pauling TS-estimate distances.
3. Migrates atoms (typically H) between fragments when the product
   composition requires it.
4. For concerted multi-bond eliminations (e.g., XY_elimination producing
   C=C + H₂ + CO₂), a concerted builder simultaneously stretches breaking
   bonds and contracts forming bonds.

**Dedicated family builders:**

* **XY elimination hydroxyl** — builds a 6-membered ring TS by folding the
  molecule through three dihedral rotations, then setting element-specific
  Pauling distances (H–H short, H–O shorter than H–C, C–C long).

**Post-processing:** every guess goes through family-specific post-processing
(forming-bond triangulation for H-transfer, donor H staggering, umbrella inversion
for migrating groups, reactive-bond distance adjustment, H orientation correction)
and validation (collision detection, detached-atom checks, fragment counting,
backbone drift, family-specific motif filters).

Set ``ts_adapters: ['heuristics', 'linear']`` to run both native adapters. The
linear adapter is complementary to heuristics.

External-package methods
------------------------

These methods rely on external packages that must be installed separately. See
:ref:`installation` for setup instructions.

AutoTST (``'autotst'``)
^^^^^^^^^^^^^^^^^^^^^^^^

Uses the `AutoTST <https://github.com/ReactionMechanismGenerator/AutoTST>`_
package to generate TS guesses from RMG reaction templates. AutoTST performs
systematic conformer searches of the TS using distance-geometry embedding and
RDKit force-field optimization, guided by the reaction family template distances.

Runs as a subprocess. Requires the ``autotst`` conda environment. ``make install-autotst``
registers the AutoTST clone in that environment through an ``autotst.pth`` file in its
``site-packages`` (ARC runs the subprocess without the caller's ``PYTHONPATH``, so a
``PYTHONPATH`` entry in ``~/.bashrc`` is not used).

KinBot (``'kinbot'``)
^^^^^^^^^^^^^^^^^^^^^

Uses the `KinBot <https://github.com/zadorlab/KinBot>`_ package, which performs
automated reaction discovery and TS search using semiempirical or DFT methods.
KinBot explores the potential energy surface starting from a given species and
locates TS geometries for elementary reactions.

Runs as a subprocess.  Requires the ``kinbot_env`` conda environment
(created by ``devtools/install_kinbot.sh``).

TS-GCN (``'gcn'``)
^^^^^^^^^^^^^^^^^^

Uses a graph-convolutional neural network (TS-GCN) trained on DFT-optimized TS
geometries to predict 3D TS structures directly from the reactant and product
graphs. This is the fastest external method but is limited to the atom types and
reaction classes in its training data.

Runs as a subprocess. Requires the ``ts_gcn`` conda environment.

xTB-GSM (``'xtb_gsm'``)
^^^^^^^^^^^^^^^^^^^^^^^

Uses the `Growing String Method (GSM)
<https://github.com/ZimmermanGroup/molecularGSM>`_ with the GFN2-xTB
semiempirical method to locate approximate TS geometries along the
minimum-energy path between reactant and product. This is a reaction-path method
rather than a guess-based method, so it tends to produce higher-quality initial TS
geometries at the cost of longer compute time.

Runs as a subprocess. Requires ``xtb`` and ``gsm`` executables.

ORCA NEB (``'orca_neb'``)
^^^^^^^^^^^^^^^^^^^^^^^^^

Uses ORCA's nudged elastic band (NEB) implementation to find the minimum-energy
path and locate the TS as the highest-energy image. This is a DFT-level
reaction-path method and produces high-quality TS geometries, but is significantly
more expensive than the heuristic methods.

Requires a configured ORCA installation and server access.

General workflow
----------------

Regardless of which adapter(s) are used, ARC follows the same general workflow
for each reaction:

1. **TS guess generation** — each adapter produces one or more candidate TS
   geometries.
2. **Clustering** — near-duplicate guesses are removed.
3. **Optimization** — each surviving guess is optimized at the specified level
   of theory.
4. **Validation** — frequency analysis confirms exactly one meaningful imaginary
   frequency, and IRC calculations verify that the TS connects the correct
   reactant and product wells.

Multiple adapters can be combined (e.g., ``ts_adapters: ['heuristics', 'linear',
'gcn', 'kinbot']``) to maximize coverage across reaction families.

Outputs and validation
----------------------
Validated TS results are reported in the project output (log files and generated artifacts),
together with the supporting calculations (optimization, frequency, and IRC).
ARC does not require TS geometries to be isomorphic with a stored 2D adjacency list, since a TS does not have a
single strict graph representation. Instead, TS validation relies on TS-specific checks such as the imaginary
frequency, normal mode displacement analysis, IRC results, and energetic consistency.

References
----------

[1] C. Pieters, A. Grinberg Dana, *"Learning Rates: Predicting Rate Coefficients for Hydrogen Abstraction Reactions"*,
Digital Discovery 2026.

[2] L. Fahoum, A. Grinberg Dana, *"Automated reaction transition state search for bimolecular liquid-phase reactions
using internal coordinates: a test case for neutral hydrolysis"*, Digital Discovery 2026, 5, 1372-1387,
DOI: 10.1039/D5DD00506J.

GoFlow (flow-matching ML TS generator)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

ARC supports automated TS generation via **GoFlow**, a flow-matching, E(3)-equivariant
neural network that predicts transition-state Cartesian geometries from atom-mapped
reactant + product 2D graphs (SMILES + RDKit features). The model was trained on the
`RDB7 <https://zenodo.org/records/13328872>`_ database of single-step organic reactions.

Supported domain
""""""""""""""""
GoFlow is **opt-in only** — its inference stack (``goflow_env`` + pretrained
checkpoint) is heavyweight, so it is intentionally absent from the default
``ts_adapters`` list. When enabled, the adapter skips cleanly at runtime if
``goflow_env`` or the checkpoint is not installed, and it enforces a runtime
domain guard:

- Molecularity: unimolecular reactions only (one side has a single species), the
  same scope as the Linear adapter. ``A + B <=> C`` qualifies; a 2↔2 reaction
  such as ``CH4 + OH <=> CH3 + H2O`` does not.
- Elements: H, C, N, O, F
- Reaction size: up to 100 atoms

Accordingly, GoFlow is registered per family in ``ts_adapters_by_rmg_family`` —
for the same families as the Linear adapter, so ``H_Abstraction`` is excluded —
rather than in ``all_families_ts_adapters``.

Reactions outside this domain (or hosts without the GoFlow stack installed) are
skipped with a warning instead of being attempted with out-of-distribution inputs.

How it is used
""""""""""""""
To enable GoFlow, install its environment and request it explicitly:

1. Install the dedicated conda env and download the pretrained checkpoint:

   .. code-block:: bash

      make install-goflow

   This creates ``goflow_env`` (PyTorch 2.6 + PyTorch Geometric + GoFlow), clones
   ``goflow_lean``, downloads the published checkpoint from Zenodo
   (`10.5281/zenodo.20073635 <https://doi.org/10.5281/zenodo.20073635>`_), and verifies
   its SHA-256.

2. Add ``goflow`` to ``ts_adapters`` in the input file:

   .. code-block:: yaml

      ts_adapters:
        - heuristics
        - goflow

   Once requested, GoFlow is invoked automatically for every reaction within its
   supported domain.

3. (Optional) Override the default checkpoint or feature-dictionary location via env vars:

   .. code-block:: bash

      export ARC_GOFLOW_CKPT=/path/to/your/epoch_<NNN>.ckpt
      export ARC_GOFLOW_FEAT_DICT=/path/to/your/feat_dict_organic.pkl

   These take precedence over both the in-repo paths and the Zenodo download.

What ARC does
"""""""""""""
For each reaction with GoFlow selected, ARC:

1. Validates the reaction is within GoFlow's supported domain (elements + atom count); skips with a warning otherwise.
2. Builds atom-mapped reactant and product SMILES (every hydrogen explicit; map numbers consistent across sides via ``rxn.atom_map``).
3. Spawns the GoFlow inference subprocess (in ``goflow_env``), which performs flow-matching ODE sampling and returns multiple candidate TS geometries.
4. Filters out colliding-atom geometries and consolidates near-duplicate samples that share a heavy-atom skeleton (torsion-invariant deduplication; controlled by ``GOFLOW_DEDUP_DMAT_RMSD = 0.15`` Å).
5. Appends the surviving guesses to the reaction's TS species for downstream optimization, frequency, and IRC validation by ARC's standard pipeline.

GoFlow is best used **alongside** other adapters (e.g. ``heuristics``) — its samples
provide additional starting points but do not replace the optimization/validation steps.

Outputs and validation
""""""""""""""""""""""
Each surviving TS guess is written as a numbered ``GoFlow N.xyz`` file under the
TS-guess directory of the reaction, alongside the staged ``input.yml`` and the raw
multi-frame ``output.yml`` returned by the subprocess. Optimized + validated TSs follow
the same reporting flow as any other ARC TS guess.

Reference
"""""""""
The GoFlow model is described in:
L. Galustian, K. Mark, J. Karwounopoulos, M. P.-P. Kovar, E. Heid,
*"GoFlow: efficient transition state geometry prediction with flow matching and
E(3)-equivariant neural networks"*, Digital Discovery 2025, DOI
`10.1039/D5DD00283D <https://doi.org/10.1039/D5DD00283D>`_.

The upstream implementation lives at `heid-lab/goflow_lean
<https://github.com/heid-lab/goflow_lean>`_.

RitS (flow-matching ML TS generator)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

ARC supports automated TS generation via **RitS** (*Right into the Saddle*),
a flow-matching neural network from the Isayev lab that predicts transition-
state Cartesian geometries directly from atom-mapped reactant + product 3D
structures. Unlike GCN — which is restricted to single-bond isomerizations —
RitS handles multi-bond rearrangements and charged species.

Like GoFlow and the Linear adapter, RitS is scoped to **unimolecular reactions**
(one side has a single species): ``A + B <=> C`` qualifies, a 2↔2 reaction such
as ``CH4 + OH <=> CH3 + H2O`` does not. It is therefore registered per family in
``ts_adapters_by_rmg_family`` — for the same families as the Linear adapter, so
``H_Abstraction`` is excluded — rather than in ``all_families_ts_adapters``, and
the adapter declines anything bimolecular at runtime with a warning.

How it is used
""""""""""""""
RitS is **opt-in only** — its inference stack is heavyweight, so it is
intentionally absent from the default ``ts_adapters`` list. To enable it,
install its environment once and request it in the ARC input file:

1. Install the dedicated conda env and download the pretrained checkpoint:

   .. code-block:: bash

      make install-rits

   This creates ``rits_env`` (PyTorch 2.7 + PyTorch Geometric + RitS / megalodon),
   clones ``RitS``, downloads the published checkpoint from Zenodo
   (`10.5281/zenodo.19474153 <https://doi.org/10.5281/zenodo.19474153>`_), and
   verifies its SHA-256 (~364 MB).

2. Opt in to the adapter for a given run by adding it to ``ts_adapters``:

   .. code-block:: yaml

      ts_adapters:
        - heuristics
        - rits

3. (Optional) Override the default repository or checkpoint location via env vars:

   .. code-block:: bash

      export ARC_RITS_REPO=/path/to/your/RitS
      export ARC_RITS_CKPT=/path/to/your/rits.ckpt

   These take precedence over both the default ``~/Code/RitS`` /
   sibling-of-ARC discovery and the install-time Zenodo download.

What ARC does
"""""""""""""
For each reaction with RitS selected, ARC:

1. Builds atom-mapped reactant and product XYZ files using the reaction's
   ``rxn.atom_map``-aligned coordinates.
2. Spawns the RitS inference subprocess (in ``rits_env``), which performs
   flow-matching ODE sampling and returns ``n_samples`` candidate TS
   geometries in a single multi-frame XYZ.
3. Deduplicates near-duplicate samples that share a heavy-atom skeleton via
   ``compare_confs`` (translation- and rotation-invariant distance-matrix
   comparison).
4. Appends the surviving guesses to the reaction's TS species for downstream
   optimization, frequency, and IRC validation by ARC's standard pipeline.

If ``rits_env`` or the checkpoint is missing, the adapter logs a warning
and skips cleanly — the rest of the TS pipeline continues unaffected.

Outputs and validation
""""""""""""""""""""""
Each surviving TS guess is written as a numbered ``RitS N.xyz`` file under
the TS-guess directory of the reaction, alongside the staged ``input.yml``
and the raw multi-frame ``output.yml`` returned by the subprocess. Optimized
+ validated TSs follow the same reporting flow as any other ARC TS guess.

Reference
"""""""""
The RitS model is described in:
*"Right into the Saddle"* (Isayev lab),
DOI `10.26434/chemrxiv.15001681/v1 <https://doi.org/10.26434/chemrxiv.15001681/v1>`_.

The upstream implementation lives at `isayevlab/RitS
<https://github.com/isayevlab/RitS>`_.

CREST
^^^^^

CREST is an external conformational sampling tool used by ARC as a TS-search wrapper stage.
In ARC's current flow, CREST is applied to TS seeds generated by base TS search methods and uses
family-specific constraints from ARC.

CREST is **opt-in only** — it needs its own environment and an external binary, so it is
intentionally absent from the default ``ts_adapters`` list. Install it once with
``make install-crest`` and request it per run:

.. code-block:: yaml

   ts_adapters:
     - heuristics
     - crest

Current ARC family support for CREST:

- ``H_Abstraction`` (RMG family reference:
  `H_Abstraction <https://rmg.mit.edu/database/kinetics/families/H_Abstraction/>`_).
- ``XY_Addition_MultipleBond``, seeded by the four-centre XY-addition builder and constrained on all
  six pairwise distances among the ring atoms ``*1``, ``*2``, ``*3`` and ``*4``, so that the
  multiple bond and the ring diagonals cannot relax away from the seed while the forming and
  breaking bonds are held. The builder stretches the ``*1``--``*2`` multiple bond to 1.04 times its
  reactant length, places a hydrogen ``*3`` at 1.31 and a halogen ``*3`` or ``*4`` at 1.50 times the
  respective single-bond length. For a homonuclear X2 it drops the seed of an assignment that only
  interchanges ``*3`` and ``*4``, which gives the same geometry with the two X atoms swapped. CREST is the only
  adapter through which that builder is reached, so it never runs unless CREST is requested. This
  family belongs to RMG's ``halogens`` family set rather than the ``default`` set, so it is only
  classified — and the builder only reached — when that set is enabled for the run, i.e. with
  ``rmg_family_set: 'halogens'`` or ``rmg_family_set: 'all'``. A list of family-set labels such as
  ``['default', 'halogens']`` does not work: ``get_all_families()`` does not expand family-set
  labels given in a list, so they are taken for family names and every RMG family is dropped.
- ``carbonyl_based_hydrolysis``, ``ether_hydrolysis`` and ``nitrile_hydrolysis``, constrained on all
  six pairwise distances among the four reactive atoms (electrophilic centre, leaving group, water
  oxygen and the transferring water hydrogen). Four atoms have six internal degrees of freedom, so
  a smaller set would leave the reactive core free to relax away from the saddle. These are
  ARC-native families and are always available.

A reaction runs as one queue job of the local server that ARC tracks like any other job: ARC builds the
seeds, submits the job, and goes on; the TS conformer jobs of the reaction wait for it. A heuristics sweep
can produce dozens of seeds for a single reaction, and at most ``MAX_CREST_SEEDS`` of the most
geometrically distinct ones are run; the number dropped is logged. The job runs the CREST process of every
seed at once, each under ``timeout`` for ``MAX_CREST_WALL_TIME_SECONDS``, and splits the ``cpus`` of the
local server evenly across them. The walltime the job requests from the queue is that timeout plus a
margin (``CREST_WALL_TIME_MARGIN_SECONDS``), and bounds the job's ``max_job_time``. When the job is done,
ARC reads the ``crest_best.xyz`` of every seed and keeps the ones that can be parsed, have no colliding
atoms, and preserve the seed's restrained distances. The kept geometries are appended as TS guesses and
deduplicated with the other adapters' guesses by clustering, which credits ``'crest'`` to the
``method_sources`` of a guess it duplicates. A job the queue kills at its walltime is not rerun: the
geometries CREST had written by then are used. A reaction with no usable seed ends without submitting a
job.

CREST runs on the local server only. ARC writes the submit script for a local server whose ``cluster_soft`` is
PBS or HTCondor (HTCondor has no walltime directive, so the per-seed timeout is the only bound there). Any
other cluster software needs a ``submit_scripts['local']['crest']`` template in your ``~/.arc/submit.py``, as for
any other adapter, and an entry in ``submit_filenames``. The template has to change into the job directory
(``{pwd}``) and run ``./crest_seeds.sh``, which holds the activation of the CREST environment and the
CREST commands. With a different cluster software and no such template, CREST is reported as unavailable and
skipped for the reaction.

Restarting: the CREST job is saved in ``restart.yml`` with the other running jobs. A restart tracks it
again from its job id, without submitting it a second time or rewriting its directory, ingests its results
when it is done, and holds the reaction's TS conformer jobs until then.

Locating the binary: set ``CREST_PATH`` (the executable) and/or ``CREST_ENV_PATH`` (a shell line
activating the environment that provides it) in your ``~/.arc/settings.py``. When neither is set,
CREST is located when it is first used: under ``CREST_STANDALONE_DIR`` (or the
``ARC_CREST_STANDALONE_DIR`` environment variable), a directory of versioned standalone builds; then
in the common conda/mamba ``crest_env`` locations under the home directory; then on ``PATH``.
When both ``CREST_PATH`` and ``CREST_ENV_PATH`` are set, the job activates ``CREST_ENV_PATH`` and
runs the ``crest`` it provides; ``CREST_PATH`` is not used, which is logged. A ``crest`` run without an
activation line (a configured ``CREST_PATH`` alone, or a located executable) runs with its own
directory first on ``PATH``, so CREST calls the ``xtb`` next to it; if there is no ``xtb`` next to it
and none on ``PATH``, CREST is reported as unavailable.

Upgrading an existing checkout: ``arc/constants.pxd`` gained ``angstrom_to_bohr``, so a stale
compiled ``arc.constants`` shadows the source and lacks the symbol. Re-run ``make compile`` after
pulling, otherwise the first CREST job fails with an ``AttributeError`` rather than at import.

External references:

- `CREST documentation <https://crest-lab.github.io/crest-docs/>`_
- `CREST constrained sampling example <https://crest-lab.github.io/crest-docs/page/examples/example_4.html>`_

Wrapper Extension Guide
"""""""""""""""""""""""

Use this guide when extending CREST-based TS workflows in ARC (for example, adding hydrolysis support to CREST,
or allowing CREST to wrap a new TS seed source adapter).

ARC uses a neutral wrapper hub API for TS seed generation and wrapper-specific constraints:

- ``arc.job.adapters.ts.seed_hub.get_ts_seeds(...)``
- ``arc.job.adapters.ts.seed_hub.get_wrapper_constraints(...)``

Current status
""""""""""""""

- ``CrestAdapter`` requests seeds using ``base_adapter='heuristics'``.
- ``CrestAdapter`` requests constraints using ``wrapper='crest'``.
- CREST constraints are implemented for ``H_Abstraction``, ``XY_Addition_MultipleBond`` and the
  three hydrolysis families.
- The ``$constrain`` block restrains the Cartesian positions of the reactive atoms (its ``atoms:``
  line, relative to the ``coords.ref`` reference) and, in addition, the interatomic distances the
  family specification lists (``distance:`` lines; for H-abstraction the A--B separation as well).
  No angle restraint is written. Distances alone do not hold a degenerate core rigidly. At a linear
  A--H--B triad the A--B distance is stationary in the angle, so a small change of it allows a large
  bend; likewise, the six distances of a planar four-centre ring (the XY-addition seed is one) change
  only to second order when it puckers. A completed geometry is accepted only if every restrained
  distance (for H-abstraction, A--H, H--B and A--B) stays within
  ``MAX_RESTRAINED_DISTANCE_DEVIATION`` (0.15 Å) of the seed. For a linear C/N/O seed this admits a
  bend to about 140 degrees with A--H and H--B at their seed lengths, and to about 115 degrees when
  they also stretch within the tolerance; the A--H--B angle itself is not checked.

Seed schema contract
""""""""""""""""""""

``get_ts_seeds(...)`` returns a list of seed dictionaries with the following fields:

- ``xyz``: Cartesian coordinates dictionary.
- ``family``: Reaction family associated with the seed.
- ``method``: Method label for provenance.
- ``source_adapter``: TS-search adapter id that generated the seed.
- ``metadata``: Optional adapter-specific metadata dictionary.

``get_wrapper_constraints(wrapper='crest', ...)`` returns ``None`` when no constraints can be
derived for a seed, and otherwise a dictionary that every family populates with:

- ``atoms``: The zero-based indices of the reactive atoms CREST holds in place.
- ``distance_pairs``: The zero-based atom index pairs whose distances are restrained.

Only the H-abstraction specification additionally carries ``angle_atoms`` (the A, H and B indices,
also available as the ``A``, ``H`` and ``B`` keys); do not rely on those keys for other families.

Extension instructions: Add a new family to CREST
"""""""""""""""""""""""""""""""""""""""""""""""""

1. Add the family's seed builder to ``get_heuristics_seeds(...)`` in ``arc/job/adapters/ts/heuristics.py`` if the
   heuristics adapter does not generate seeds for it yet; ``get_ts_seeds(...)`` in
   ``arc/job/adapters/ts/seed_hub.py`` takes its seeds from there.
2. Add family-specific CREST constraints in ``_get_crest_constraints(...)`` (or family helper it calls) in
   ``arc/job/adapters/ts/seed_hub.py``.
3. Add/update tests in ``arc/job/adapters/ts/heuristics_test.py`` (``TestHeuristicsHub``).
4. Update ``ts_adapters_by_rmg_family`` mapping if CREST should be enabled for that family.

Extension instructions: Let CREST wrap a new TS seed adapter
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

1. Add a ``base_adapter`` branch in ``get_ts_seeds(...)``.
2. Ensure the returned seed objects satisfy the seed schema contract.
3. Reuse ``get_wrapper_constraints(wrapper='crest', ...)`` with those seeds.
4. Add tests for the new adapter branch and constraints compatibility.

Minimal usage pattern
"""""""""""""""""""""

.. code-block:: python

    from arc.job.adapters.ts.seed_hub import get_ts_seeds, get_wrapper_constraints

    seeds = get_ts_seeds(
        reaction=rxn,
        base_adapter='heuristics',
        dihedral_increment=30,
    )
    for seed in seeds:
        crest_constraints = get_wrapper_constraints(
            wrapper='crest',
            reaction=rxn,
            seed=seed,
        )
        if crest_constraints is None:
            continue
        reactive_atoms = crest_constraints['atoms']
        restrained_pairs = crest_constraints['distance_pairs']

.. include:: links.txt
