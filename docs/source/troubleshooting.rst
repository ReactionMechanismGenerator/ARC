.. _troubleshooting:

Developing ESS Troubleshooters
==============================

This page describes how ARC troubleshoots a failed electronic structure software
(ESS) job, and how to add troubleshooting for an ESS or a remedy to the
troubleshooter of an existing one. For the user-facing switches
(``trsh_ess_jobs``, ``initial_trsh``) see :ref:`advanced`.

The code is in the :ref:`arc.job.trsh <trsh>` package: ``base`` has the classes
the ESS modules share, ``ess`` has the functions the rest of ARC calls, and there
is one module per ESS (``gaussian``, ``qchem``, ``orca``, ``molpro``,
``terachem``). The ``scan``, ``freq`` and ``server`` modules, which troubleshoot
rotor scans, negative frequencies, and queues and nodes, are not covered here.

Each ESS implements its troubleshooting in a subclass of
:class:`~arc.job.trsh.base.ESSTroubleshooter`, registered under the name of its
job adapter (e.g., ``gaussian``, ``orca``). The subclass determines the status of
a job from its output file, and troubleshoots the job from the error keywords.


Determining the status of a job
-------------------------------

:func:`~arc.job.trsh.ess.determine_ess_status` takes ``output_path``,
``species_label``, ``job_type``, and optionally ``job_log`` and ``software``. It
returns a tuple of four values: the status (``'done'`` or ``'errored'``), the
standardized error keywords, a description of the error, and the line of the
output file the error was parsed from. It proceeds in this order:

1. :func:`~arc.job.trsh.ess.determine_job_log_memory_issues` checks the server
   job log, if given. A job that exceeded its memory, or that used far less than
   it requested, returns ``'errored'`` with the keyword ``Memory`` without the
   output file being read.
2. If ``software`` is ``None``, the ESS is determined from the output file with
   ``arc.parser.parser.determine_ess()``. The job adapter passes its own name.
3. An output path that ends with ``.yml`` is read by
   :func:`~arc.job.trsh.ess.determine_ess_status_from_yaml`, which serves the
   in-core adapters that report in ARC's YAML schema.
4. An output file shorter than five lines returns ``'errored'`` with the keyword
   ``NoOutput``.
5. Otherwise the ``determine_status()`` class method of the troubleshooter
   registered under exactly ``software`` parses the lines of the file. A name with
   no troubleshooter gets ``('', [], '', '')``.


Troubleshooting a job
---------------------

:func:`~arc.job.trsh.ess.trsh_ess_job` is the entry point of the scheduler. It
builds a :class:`~arc.job.trsh.base.TrshContext` from its arguments, calls
:func:`~arc.job.trsh.ess.troubleshoot_ess_job`, and returns the resulting
:class:`~arc.job.trsh.base.TrshResult` as a plain tuple. Tests call
``troubleshoot_ess_job(context)`` directly.

``troubleshoot_ess_job()`` resolves the troubleshooter class from
``context.software`` (see `Software name resolution`_), instantiates it with the
context, and calls its ``troubleshoot()`` method, which runs these steps in order:

1. ``warn_default_server_memory()``. If the context names a server whose entry in
   the ``servers`` setting has no ``memory`` key, a warning is logged that names
   the server and the 64 GB (``DEFAULT_SERVER_NODE_MEMORY_GB``) that this pass
   assumes for it. The ``servers`` setting is never changed. The troubleshooter
   keeps that node memory as ``node_memory_gb`` for the pass, which the memory
   remedies of Q-Chem and Gaussian and the memory estimate of the Orca remedy read.
   The Molpro remedy reads the ``memory`` key of the setting itself
   (``get_declared_max_job_memory_gb``), so it sees that the server defines none.
   A job troubleshooted for memory (``memory`` is in its ``ess_trsh_methods``) is
   written for such a server as for a node of 64 GB (``JobAdapter.set_cpu_and_mem``).
   An Orca job is not, since the Orca remedy keeps the memory of the failed job.
2. ``refuse_finished_job()``. A job that finished without an error (the status is
   ``done`` and there are no keywords), which a check of its results failed, for
   example the negative frequency check of a stable species, is not resubmitted with
   a remedy of its ESS, whichever the ESS, and no error is recorded: it sets
   ``couldnt_trsh`` and the pass ends without ``report_couldnt_trsh()``.
3. ``refuse_unfixable_failure()``. A ``DiskSpace`` keyword is refused, and so is
   a ``BasisSet`` keyword whose error text contains ``Unrecognized basis set`` or
   ``is not appropriate for the this chemistry``. A refusal appends an error to
   ``output_errors`` and sets ``couldnt_trsh``.
4. ``refuse()``, a hook for failures specific to the ESS. It returns ``False`` by
   default. Gaussian uses it for the failures that
   ``get_gaussian_non_retryable_keyword()`` reports.
5. ``apply_remedies()``, which runs only if no refusal fired. It changes the
   state of the instance and sets ``couldnt_trsh`` when no remedy is left. It may
   raise: the Orca troubleshooter raises ``TrshError`` for a DLPNO method with a
   single-electron species.
6. ``report_couldnt_trsh()``, which runs if ``couldnt_trsh`` is set, whether by a
   refusal (but not by ``refuse_finished_job()``) or by ``apply_remedies()``. It logs an error and appends
   ``Error: Could not troubleshoot <job_type> for <label>! ...`` to
   ``output_errors``, naming the methods that were tried. ``trsh_attempt``
   entries of ``ess_trsh_methods`` are counted in the message and left out of the
   list of methods. A refusal therefore produces two ``output_errors`` entries,
   its own message and this report.
7. ``result()``, which collects the state of the instance into a ``TrshResult``.

``TrshContext``
~~~~~~~~~~~~~~~

``TrshContext`` is a frozen, keyword-only dataclass holding the failed job:

========================  ======================================================
Field                     Meaning
========================  ======================================================
``label``                 The species label.
``level_of_theory``       A ``Level`` object.
``server``                The server name, or ``None``.
``job_status``            A dictionary. ``keywords`` (list of strings) and
                          ``error`` (string) are read by the troubleshooters.
``job_type``              The job type, e.g., ``opt``, ``freq``, ``sp``.
``software``              The job adapter name.
``fine``                  Whether the job used an ultrafine grid.
``memory_gb``             The memory of the job, in GB.
``num_heavy_atoms``       The number of heavy atoms of the species.
``cpu_cores``             The number of cpu cores of the job.
``ess_trsh_methods``      The list of remedies already tried for this job.
``is_h``                  Whether the species is a hydrogen atom or an isotope.
                          Defaults to ``False``.
``is_monoatomic``         Whether the species is a single atom. Defaults to
                          ``False``.
``is_ts``                 Whether the species is a transition state. Defaults to
                          ``False``.
``job_args``              The ``args`` of the failed job, which holds the keywords
                          and blocks of the user. Defaults to ``None``.
``has_constraints``       Whether the job had constraints. Defaults to ``False``.
``has_restart_geometry``  Whether the scheduler has a geometry of the failed job
                          that the next job can start from. Only Q-Chem reads it.
                          Defaults to ``False``.
========================  ======================================================

``TrshResult``
~~~~~~~~~~~~~~

``TrshResult`` is a ``NamedTuple`` whose fields are in the order of the tuple
that ``trsh_ess_job()`` returns:

======================  ========================================================
Field                   Meaning
======================  ========================================================
``output_errors``       Error strings to add to the output of the species.
``ess_trsh_methods``    The list of remedies tried, including this pass.
``remove_checkfile``    Whether to remove the checkfile before resubmitting.
``level_of_theory``     Copied from the context unchanged.
``software``            Copied from the context unchanged.
``job_type``            Copied from the context unchanged.
``fine``                Copied from the context unchanged.
``trsh_keyword``        The remedies for the next input: a dictionary holding
                        ``remedies.as_dict()`` under ``REMEDIES_KEY`` (see
                        `Remedies`_), or ``''`` if the pass has none.
``memory``              The memory for the next job, in GB.
``shift``               Always ``''``. The Molpro level shift is part of its
                        remedies.
``cpu_cores``           The number of cpu cores for the next job.
``couldnt_trsh``        ``True`` if no remedy was found.
======================  ========================================================

The other fields are the attributes of the same name on the troubleshooter
instance, which start as: ``output_errors`` an empty list, ``remove_checkfile``
and ``couldnt_trsh`` ``False``, and ``memory`` and ``cpu_cores`` the values of the
context. The instance attribute ``remedies`` starts as ``None`` and holds the
remedies of the pass, from which ``trsh_keyword`` is built.

The ``ess_trsh_methods`` list
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ess_trsh_methods`` is the troubleshooting history of one job, a list of
strings. ``self.ess_trsh_methods`` is the list the caller passed in, not a copy,
and the remedies append to it in place. ``TrshResult.ess_trsh_methods`` is the
same object.

The scheduler appends ``trsh_attempt`` to the list before each pass, stops after
``max_ess_trsh`` attempts, passes the list to the next job, and assigns the
returned list back to ``job.ess_trsh_methods``. The job writes the list under
``ess_trsh_methods`` in its dictionary, so it is saved in ``restart.yml`` with the
running jobs and a restarted run continues from the same history. The Gaussian
adapter reads markers from the list when it writes the input file (e.g.,
``no_tight``, ``cc_maxcyc=<N>``, ``int=grid=...``, ``memory_headroom_<fraction>``).
No other adapter reads the list.

A remedy of the usual form tests whether its marker is in the list, appends the
marker if not, and changes the state, so that it applies once. The remedies of
the existing troubleshooters do not all follow this form:

* The Gaussian ladder ends through a comparison in ``apply_remedies()``: if the
  list was not empty on entry and is unchanged after all remedies ran,
  ``all_attempted`` is appended and ``couldnt_trsh`` is set.
* The Orca ``Memory`` and ``cpu`` branches, the Gaussian ``remedy_memory``, the
  Q-Chem ``Memory`` branch and the Molpro ``Memory`` branch apply on every pass
  whether or not their marker is in the list. The Q-Chem branch appends ``memory``
  each time and the Molpro branch appends its stack marker; both set
  ``couldnt_trsh`` when the memory of a node cannot be raised any further, and
  otherwise the number of passes is bounded by ``max_ess_trsh``. A Q-Chem or Molpro
  failure that reports a request as too high is the exception: ``lower_memory``
  appends ``memory_lowered`` and applies only once.
* ``remedy_cartesian`` and ``remedy_nosymm`` in Gaussian have an ``elif``, and
  ``remedy_int_accuracy`` an ``else``, that re-adds the keyword and clears
  ``couldnt_trsh`` when the marker is already in the list (see `Adding a remedy`_).

Where the result goes
~~~~~~~~~~~~~~~~~~~~~

``Scheduler.troubleshoot_ess`` unpacks the result. It appends each entry of
``output_errors`` to the errors of the species, clears the ``checkfile`` of the
species when ``remove_checkfile`` is set, and assigns ``ess_trsh_methods`` back to
the job. Unless ``couldnt_trsh`` is set, it then calls ``Scheduler.run_job``, which
builds the next job:
a dictionary ``trsh_keyword`` becomes ``args['trsh'] = trsh_keyword`` of the job,
``memory`` becomes ``job_memory_gb``, and ``cpu_cores`` and ``ess_trsh_methods`` are
passed to the adapter constructor. The registered troubleshooters never return a
string ``trsh_keyword`` or a non-empty ``shift``, which the scheduler would turn
into ``args['trsh'] = {'trsh': trsh_keyword}`` and ``args['shift']``. The adapter of
an ESS is responsible for writing the remedies into its input file, and the memory
and the cpu cores into its input file or submit script. A job that is resubmitted
to another server keeps ``args['trsh']``, so its remedies survive.


Software name resolution
------------------------

``troubleshoot_ess_job()`` calls ``get_ess_troubleshooter(software,
match_substring=True)``, which looks for a troubleshooter in this order:

1. The one registered under exactly ``software`` (case-sensitive).
2. The first registered one, in the order of registration, whose
   ``match_software_by_substring`` attribute is ``True`` and whose registered name
   is contained in ``software``. The registration order is that of the imports in
   ``arc/job/trsh/__init__.py``: ``gaussian``, ``qchem``, ``orca``, ``molpro``,
   ``terachem``. Of these, ``orca``, ``molpro`` and ``terachem`` match by
   substring. So ``orca_neb`` is troubleshot as Orca, and ``molpro_orca`` is
   troubleshot as Orca, because ``orca`` is registered before ``molpro``.

If neither finds one, the function returns ``None``. The callers fall back to
``UnsupportedESSTroubleshooter``: ``troubleshoot_ess_job()`` and
``determine_ess_status()`` both use ``get_ess_troubleshooter(...) or
UnsupportedESSTroubleshooter``. Its ``determine_status()`` returns ``('', [], '',
'')``, and its ``apply_remedies()`` logs ``Troubleshooting methods are not
implemented for <software>`` and sets ``couldnt_trsh``, after which
``report_couldnt_trsh()`` appends the general error.

The substring match is requested by ``troubleshoot_ess_job()`` only.
``determine_ess_status()`` and ``trsh_conformer_isomorphism()`` look up the exact
name, so ``orca_neb`` has an empty status and no conformer troubleshooting level.
``gaussian`` and ``qchem`` do not match by substring, so ``gaussian_x`` has no
troubleshooter.


Adding an ESS
-------------

An ESS first needs a job adapter: a ``JobEnum`` entry and a registered
``JobAdapter`` subclass. Troubleshooting is registered under the name of that
adapter. ``arc/job/trsh/base_test.py`` fails if a registered job adapter has no
troubleshooter and is not listed in ``ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING``.

Without troubleshooting
~~~~~~~~~~~~~~~~~~~~~~~

Add the adapter name to ``ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING`` in
``arc/job/trsh/base.py``. Only the tests read this set. At run time the adapter
is handled as described in `Software name resolution`_: a text output file has
an empty status (an adapter that writes ``.yml`` is read by
``determine_ess_status_from_yaml()``), a failed job is not resubmitted, and
``trsh_conformer_isomorphism()`` logs a warning and returns ``None``.

With troubleshooting
~~~~~~~~~~~~~~~~~~~~

1. Create ``arc/job/trsh/<ess>.py`` with a subclass of ``ESSTroubleshooter``.
2. Implement the two abstract members:

   * ``determine_status(cls, *, lines, forward_lines, reverse_lines,
     species_label, job_type)``, a class method that returns
     ``(status, keywords, error, line)``. ``lines`` and ``forward_lines`` are the
     lines of the file in order, ``reverse_lines`` is the same in reverse. The
     existing troubleshooters keep the parsing in a module-level
     ``determine_<ess>_status()`` function and call it from this method.
   * ``apply_remedies(self)``, which reads ``self.context`` and
     ``self.ess_trsh_methods`` and sets the result attributes (``memory``,
     ``cpu_cores``, ``remedies``, ``remove_checkfile``, ``output_errors``). It
     sets ``self.couldnt_trsh = True`` when no remedy applies. The TeraChem
     troubleshooter does only that.

3. Optionally set or override:

   * ``refuse(self) -> bool``. Return ``True`` after setting ``couldnt_trsh`` for
     a failure that no remedy can fix; ``apply_remedies()`` is then skipped.
   * ``conformer_trsh_levels``, a tuple of level-of-theory strings, which is
     ``None`` by default. ``trsh_conformer_isomorphism()`` offers these levels in
     order, through ``next_conformer_trsh_level()``, to a species whose conformers
     failed the isomorphism check, and records each as ``conformer <level>`` in
     ``ess_trsh_methods``. With ``None`` it returns ``None``.
   * ``match_software_by_substring``, ``False`` by default. Set it to ``True`` if
     software names that contain the registered name (e.g., ``<ess>_neb``) are
     troubleshot by this class.
   * ``remedies_class``, ``None`` by default: the ``ESSRemedies`` subclass that
     holds the remedies which change the input text of the ESS (see `Remedies`_).
     Set it, and set ``self.remedies`` in ``apply_remedies()``, only if the ESS
     has such remedies.

4. At the bottom of the module, register the class under the job adapter name
   with ``register_ess_troubleshooter('<job adapter name>', <Class>)``. It raises
   ``TypeError`` for a class that is not a subclass of ``ESSTroubleshooter``.
5. Import the class, and its remedies class, in ``arc/job/trsh/__init__.py`` and
   add them to ``__all__``. The import runs the registration, and its position
   among the other ESS imports sets the precedence of substring matching.
6. Add an ``automodule`` section for the module to ``docs/source/api/trsh.rst``.
7. Update ``test_registration_order`` in ``arc/job/trsh/base_test.py``, which
   hard-codes the list of registered names. The other tests of that file check
   that every job adapter is covered, that no adapter declared without
   troubleshooting resolves to a troubleshooter, and that every registered name
   is a ``JobEnum`` value.

Example
~~~~~~~

The following troubleshooter is for a fictional ESS named ``fictionalc``. It
doubles the memory after a ``Memory`` failure, turns on SCF damping after an
``SCF`` failure, refuses a ``Syntax`` failure, and offers one level of theory for
a conformer isomorphism failure.

.. code-block:: python

   import dataclasses
   from typing import ClassVar

   from arc.job.trsh.base import ESSRemedies, ESSTroubleshooter, register_ess_troubleshooter


   def determine_fictionalc_status(reverse_lines: tuple[str, ...],
                                   ) -> tuple[str, list[str], str, str]:
       """
       Determine the status of a fictionalc job from the lines of its output file.
       """
       for line in reverse_lines:
           if 'Run completed' in line:
               return 'done', list(), '', ''
           elif 'out of memory' in line.lower():
               return 'errored', ['Memory'], 'Insufficient job memory.', line
           elif 'SCF failed to converge' in line:
               return 'errored', ['SCF'], 'Unconverged SCF.', line
           elif 'Invalid keyword' in line:
               return 'errored', ['Syntax'], line.strip(), line
       return 'errored', ['Unknown'], 'fictionalc job terminated for an unknown reason.', ''


   @dataclasses.dataclass(frozen=True, kw_only=True)
   class FictionalCRemedies(ESSRemedies):
       """
       The remedies of a fictionalc job, in the form its adapter renders them.
       """
       software: ClassVar[str] = 'fictionalc'
       display_name: ClassVar[str] = 'FictionalC'
       scf_damping: float | None = None

       def __post_init__(self) -> None:
           self.check_types(floats=('scf_damping',))


   class FictionalCTroubleshooter(ESSTroubleshooter):
       """
       Determine the status of a failed fictionalc job and troubleshoot it.
       """

       conformer_trsh_levels = ('b3lyp/def2-svp',)
       remedies_class = FictionalCRemedies

       @classmethod
       def determine_status(cls,
                            *,
                            lines: list[str],
                            forward_lines: tuple[str, ...],
                            reverse_lines: tuple[str, ...],
                            species_label: str,
                            job_type: str,
                            ) -> tuple[str, list[str], str, str]:
           return determine_fictionalc_status(reverse_lines=reverse_lines)

       def refuse(self) -> bool:
           if 'Syntax' not in self.context.job_status['keywords']:
               return False
           self.output_errors.append(f'Error: Could not troubleshoot {self.context.job_type} for '
                                     f'{self.context.label}! The fictionalc input has a syntax error; ')
           self.couldnt_trsh = True
           return True

       def apply_remedies(self) -> None:
           keywords = self.context.job_status['keywords']
           if 'Memory' in keywords and 'memory' not in self.ess_trsh_methods:
               self.ess_trsh_methods.append('memory')
               self.memory = self.context.memory_gb * 2
           elif 'SCF' in keywords and 'scf_damping' not in self.ess_trsh_methods:
               self.ess_trsh_methods.append('scf_damping')
               self.remedies = FictionalCRemedies(scf_damping=0.5)
           else:
               self.couldnt_trsh = True


   register_ess_troubleshooter('fictionalc', FictionalCTroubleshooter)


Adding a remedy
---------------

In the Q-Chem, Orca and Molpro troubleshooters, ``apply_remedies()`` is a single
``if``/``elif`` chain that ends in ``else: self.couldnt_trsh = True``. A remedy is
a branch of that chain. A branch of Q-Chem or Molpro appends the marker of the rung
it applies to ``ess_trsh_methods``, and ``apply_remedies()`` then rebuilds the
remedies of the whole history (see `Q-Chem remedies`_ and `Molpro remedies`_). A
branch that changes only the memory or the cpu cores sets ``self.memory`` or
``self.cpu_cores``.

Remedies
~~~~~~~~

A remedy that changes the input text of a job is not passed to the adapter as a
string. A troubleshooter whose ESS has such remedies defines a subclass of
``ESSRemedies`` (``arc/job/trsh/base.py``): a frozen, keyword-only dataclass with
one field per remedy, each defaulting to no remedy, and sets it as
``remedies_class``. ``apply_remedies()`` sets ``self.remedies`` to an instance, and
``trsh_keyword`` of the result is ``{REMEDIES_KEY: remedies.as_dict()}``. The
scheduler stores that dictionary as ``args['trsh']`` of the next job, and it is
saved in ``restart.yml`` with the arguments of the job.

``ESSRemedies`` provides:

* the class variables ``software``, which is the tag written into the dictionary
  and equals the name of the job adapter (``base_test.py`` checks it for every
  registered troubleshooter), and ``display_name``, the name of the ESS in error
  messages;
* ``as_dict()``, which holds the tag and the fields that differ from their
  defaults, with lists in place of tuples, and ``as_trsh_keyword()``;
* ``from_dict()``, which raises a ``ValueError`` if its argument is not a
  dictionary tagged with ``software``, for an unknown key, and for a scalar where
  a field that defaults to a tuple needs a list. It reads each value with the
  class method ``read_field()``, which a subclass overrides to coerce a field, and
  then calls the constructor;
* ``check_types()``, which a subclass calls in ``__post_init__`` to raise a
  ``ValueError`` naming the field for a value of the wrong type: a list of
  strings, a bool, an int or ``None``, a number or ``None``, or a string or
  ``None``. A bool is never accepted as an int or a number.

The adapter reads the remedies when it writes the input file with
``read_remedies(args['trsh'], <Remedies class>, upgrade_legacy)``. A dictionary
that holds ``REMEDIES_KEY`` is read by ``from_dict()``, and any other ``args['trsh']``
(or ``None``) goes to ``upgrade_legacy``, a pure function of the adapter module that
returns the remedies that the arguments of an earlier version of ARC stand for, so
that a ``restart.yml`` written before the change keeps rendering. Neither modifies
the arguments of the job. Remedies tagged with another software are a
``ValueError``: remedies are never translated between ESSs, so code that changes the
software of a job drops its ``args['trsh']``.

An ESS whose only remedies are the job memory and the cpu cores, which are not input
text and travel as ``TrshResult.memory`` and ``TrshResult.cpu_cores``, has no
remedies class: ``remedies_class`` stays ``None`` and ``trsh_keyword`` is ``''``.
Orca and TeraChem are such ESSs. A remedies class there would make ``args['trsh']``
non-empty and change ``restart.yml`` without changing an input.

To add a remedy to an ESS with a remedies class, add a field, set it in a branch
of ``apply_remedies()``, and render it in the adapter. To give another ESS remedies,
define its class, set ``remedies_class``, render it in the adapter with
``read_remedies()``, add the tag to the tests of ``base_test.py``, and, if
``restart.yml`` files with text remedies exist, write the legacy upgrade.

Q-Chem remedies
~~~~~~~~~~~~~~~

``QChemRemedies`` (``arc/job/trsh/qchem.py``) has the fields ``geom_opt_max_cycles``,
``scf_algorithm`` (stored in upper case), ``max_scf_cycles``, ``scf_guess``,
``incdft``, ``thresh``, ``geom_opt_initial_hessian``,
``geom_opt_recompute_hessian_cycles``, ``geom_opt_coordinates`` and
``ignore_symmetry``. The integers must be positive, ``thresh`` at most 14, and the
strings single words; the initial Hessian and the coordinates must be options of
Q-Chem 6.1.

The remedies accumulate. Every rung that was attempted is recorded as a marker in
``ess_trsh_methods``, and ``get_qchem_history_remedies()`` rebuilds the remedies
of all of them on every pass, so a rung for one failure persists across the rungs
for another, and the cycle limits of the rungs only go up. An ``SCF`` failure
takes the next rung of the SCF ladder, a ``MaxOptCycles`` failure the next rung of
the geometry ladder:

* ``SCF``, in order: ``SCF_ALGORITHM DIIS_GDM`` with ``MAX_SCF_CYCLES 200``;
  ``ADIIS_DIIS``; ``LS_DIIS``; ``DIIS_GDM`` with ``SCF_GUESS SAP``; and
  ``THRESH 14`` together with ``INCDFT FALSE`` (``INCDFT`` for a DFT method only).
  The algorithm is that of the last rung that sets one. The ``SAP`` guess needs
  ``GEN_SCFMAN``, which is on by default.
* ``MaxOptCycles``, in order: ``GEOM_OPT_MAX_CYCLES 200`` together with ``$geom_opt``
  ``MAXITER 200`` (the LIBOPT3 optimizer reads its limit from ``MAXITER``, which is
  50 by default); an exact initial Hessian that is recomputed every 5 cycles,
  ``$geom_opt`` ``INITIAL_HESSIAN EXACT``, ``RECOMPUTE_HESSIAN RECOMPUTE`` and
  ``RECOMPUTE_HESSIAN_CYCLES 5``, for a method that has an analytic Hessian in
  Q-Chem 6.1 (Hartree-Fock and the density functionals, VV10 functionals included,
  but not the ``-NL`` functionals and the double hybrids, XYG3 and XYGJ-OS among
  them); and ``$geom_opt`` ``COORDINATES CARTESIAN``.
* A rung is recorded only if its remedies change the input of the job, compared with
  the input of every earlier pass (the job as it first failed, and after each marker of the
  history), and not only with the one before it. The
  troubleshooter reads the ``keyword`` and ``block`` arguments of the failed job
  (``job_args`` of the context) and whether it has constraints, and moves on to
  the next rung if the user sets the variables of the rung, if the job has
  constraints or sets ``GEOM_OPT_DRIVER OPTIMIZE`` (the ``$geom_opt`` rungs), or
  if the user sets ``GEN_SCFMAN`` (the ``SAP`` guess). The troubleshooting ends if
  no rung remains.
* A ``MaxOptCycles`` failure of an ``opt``, ``conf_opt`` or ``optfreq`` job of a
  transition state restarts from the last geometry of the job instead of taking a rung
  if the maximum gradient there is at most 10 times the convergence limit that the
  output prints next to it, the atoms are those of the original guess, none collide, and
  the geometry is in one piece (``Scheduler.get_qchem_restart_xyz``). It is not in one
  piece if the widest gap between its atoms is more than 2 times the sum of their
  covalent radii, more than 3 Angstroms, and wider than in the original guess
  (``is_held_together``). The restarted job has the cycle limit and the
  exact Hessian of the geometry ladder, as far as they apply to the job, in addition to
  the remedies of the history. The restart is recorded as ``restart=last_geometry``, not
  as rungs, at most twice per history. A restarted job that fails with ``Memory`` or
  ``SCF`` is resubmitted from the geometry it started from, with the remedies of the
  restart and the new one (``Scheduler.keeps_input_geometry``), and does not count as
  another restart. A ``MaxOptCycles`` failure whose last geometry does not qualify goes
  back to the original guess and the next rung of its ladder, without the remedies of
  the restart.
* ``Memory``: the job memory is doubled, up to 95% of the node memory of the server
  (the ``job_max_server_node_memory_allocation`` setting). The adapter writes
  ``MEM_TOTAL`` as 90% of the job memory, in MB, so the Q-Chem memory follows the
  job memory. A failure that reports ``Memory requested is too high`` lowers the
  memory instead, once per job: to 4.5 times the memory the report says was used,
  or to half the job memory if no used amount is given or 4.5 times it is not
  lower, but to no less than 2 GB. The job is not troubleshooted if the new memory
  would not be lower than the job memory or not exceed the used amount, or if the
  failure repeats.
* An ``InputError`` (``Illegal rem input``) is refused, since resubmitting the input
  repeats it. An ``Unknown`` failure, and an ``SCF`` or ``MaxOptCycles`` failure
  whose ladder is exhausted, end the troubleshooting.

The Q-Chem adapter writes the fields of ``$rem`` as ``NAME VALUE`` lines of the first
``$rem`` section, in the order ``MEM_TOTAL``, the remedies, the keywords of the user:
``GEOM_OPT_MAX_CYCLES``, ``SCF_ALGORITHM``, ``MAX_SCF_CYCLES``, ``SCF_GUESS``,
``INCDFT``, ``THRESH`` and ``POINT_GROUP_SYMMETRY FALSE``. Every ``$rem`` variable
is on its own line, whatever the user wrote, and each line of a keyword entry is one
variable. The ``$geom_opt`` fields (``MAXITER`` first) are written in a ``$geom_opt``
section after the ``$rem`` section, which is skipped, with a warning, for a job with
constraints and for ``GEOM_OPT_DRIVER OPTIMIZE``. If the user has a ``$geom_opt``
section, the remedies are merged into it and the variables of the user win. The
constraints are written in an ``$opt`` section (``CONSTRAINT`` to ``ENDCONSTRAINT``),
one line each; the value of a torsion is written in the range -180 to 180 degrees.
An ``optfreq`` job writes its frequency job as a second job after ``@@@``, with
``SCF_GUESS read`` and everything of the first job that defines the surface and the
resources: the method and basis set, the keywords and blocks of the user, the
``XC_GRID``, the dispersion, solvation and ECP settings, ``MEM_TOTAL`` and the
SCF remedies. Left out are ``JOBTYPE``, the geometry optimization tolerances and
remedies, and what the user wrote for the geometry optimization alone: the
``GEOM_OPT_*`` variables and the ``$geom_opt`` and ``$opt`` sections. A remedy for a ``$rem`` variable that
the user sets in the ``keyword`` or ``block`` arguments, as ``NAME VALUE`` or
``NAME=VALUE``, is not written, and a warning names the variable, so the value of the
user wins and no variable is written twice. ``MEM_TOTAL`` is not written if the user
sets it. Every job of an ``opt``, ``conf_opt``, ``optfreq``, ``orbitals``, ``freq`` and
``scan`` job, of a stable species or of a transition state, is written with
``SYM_IGNORE TRUE``, so that Q-Chem neither reorients the molecule into its standard
orientation nor symmetrizes it: the geometries and the Hessian of the output are in the
frame of the input geometry, and the constrained optimization of a symmetric molecule
reaches the scanned dihedral (otherwise it keeps the symmetric dihedral, runs out of
optimization cycles, or reports a point at a dihedral that it does not have).
``SYM_IGNORE TRUE`` is not written if the user sets ``SYM_IGNORE`` or
``POINT_GROUP_SYMMETRY`` in the ``keyword`` or ``block`` arguments, or if a remedy sets
``POINT_GROUP_SYMMETRY``; the setting of the user or of the remedy is then the only
symmetry variable of the job. It is not written either for a linear species, in any of
these job types but ``scan``: a species that is not a transition state is linear if its
molecular graph is (a diatomic, a molecule of double bonds only, or a chain of alternating
single and triple bonds), whatever its geometry, and a transition state or a species
without a molecular graph is linear if every angle of three consecutive atoms of its
geometry is within 0.1 degrees of 180 or of 0 degrees. ``sp``, ``conf_sp`` and ``irc``
jobs are written without it.
A ``scan`` job is written as ``JOBTYPE pes_scan`` with a
``$scan`` section of one ``tors`` line per torsion, from -180 to 180 degrees in steps of
the scan resolution, with the atoms numbered from one. The grid is the same whatever the
dihedral of the job's geometry, so that its first and last rows are the same dihedral.
The Arkane input of a Q-Chem rotor points at a ``ScanLog`` text file, written next to
the species file, of the scan that the Q-Chem parser returns, which starts at the
optimized conformer. The Arkane input of a Gaussian rotor points at the scan log.
``pes_scan`` ignores the constraints of an ``$opt`` section, so a scan whose rotor scan
troubleshooting freezes other internal coordinates is written as a chain of ``JOBTYPE opt``
jobs separated by ``@@@`` instead, one per point of the same grid and in its order. The
``$opt`` ``CONSTRAINT`` section of each job holds the scanned torsion at the value of its
point, then the frozen internal coordinates at their values in the geometry of the scan,
then the constraints of the job. Every job has the ``$rem`` section of the ``pes_scan`` job,
with ``GEOM_OPT_DRIVER optimize`` (LIBOPT3 does not optimize with constraints) unless the
user sets ``GEOM_OPT_DRIVER``, and every job but the first reads the geometry and the
orbitals of the previous one (``$molecule read`` and ``SCF_GUESS read``). The Q-Chem parser
reads such a chain as the same scan, from the constraint, the final energy and the
converged geometry of each job, only if every job ran and converged its optimization, and
the job is ``done`` only then: Q-Chem runs the next job after a job that failed, and a
chain with an optimization that did not converge is a ``MaxOptCycles`` failure. The
adapter refuses these jobs when it is constructed (``NotImplementedError``): a scan of
more than two variables (``$scan`` takes at most two), a scan of two torsions that freezes
other internal coordinates, and the scan of a transition state
(``pes_scan`` minimizes the energy at every point under constraints). The Scheduler marks
the rotor of a refused ESS scan as failed,
with the reason as its invalidation reason, and the run continues. The same refusal
at a restart, for a running scan that the adapter refuses, marks the rotor as failed and
does not restore the job.

A ``freq`` job, and the frequency job of an ``optfreq`` job, is written with ``VIBMAN_PRINT 4``
unless the user sets ``VIBMAN_PRINT``: Q-Chem 6.1 prints the Cartesian Hessian, which Arkane
needs to project out the internal rotors, only as the ``Mass-Weighted Hessian Matrix`` of
such a job. The Q-Chem parser reads that matrix, or the ``Hessian of the SCF Energy`` block
of Q-Chem 5, as the packed lower triangle in hartree/bohr^2: the mass-weighted matrix is
multiplied by the square roots of the masses that the ``Atom Element Has Mass`` lines of the
log report, and the geometry of the Hessian is the last ``Standard Nuclear Orientation``
table before it. For a Q-Chem frequency log without the ``Hessian of the SCF Energy`` block,
the Arkane input of a species with rotors points its ``geometry`` and ``frequencies`` at a
copy of the log, written next to the species file, with that block appended in the layout of
Q-Chem 5; if the Hessian is not in the frame of the last orientation table of the log, the log
is not copied and a warning says so.

An ``irc`` job of the Q-Chem adapter is written as a ``freq`` job followed, after ``@@@``, by an
``rpath`` job that reads the geometry and the orbitals of the first, with ``RPATH_COORDS 0``
(the path is followed in mass-weighted Cartesian coordinates), ``RPATH_MAX_CYCLES 100``
and the same level, keywords, blocks and remedies as the job, unless the user sets those
variables. One ``rpath`` job traces both directions, and ``RPATH_DIRECTION`` is the one it traces
first; both jobs print the same two paths, labelled ``FORWARD RXN PATH (direction = +1)`` and
``BACKWARD RXN PATH (direction = -1)`` in the final printout. The ``forward`` job has
``RPATH_DIRECTION -1`` and is read for the path that Q-Chem labels FORWARD, and the ``reverse``
job has ``RPATH_DIRECTION 1`` and is read for the path that Q-Chem labels BACKWARD. The parser
takes that path, from the transition state outward, as the trajectory, and its last point as the
geometry. The output of an ``rpath`` job (one that echoes ``JOBTYPE rpath``) whose final printout
is absent or incomplete raises ``ValueError`` for the geometry, which the Scheduler records as a
failed IRC. An output of an input of more than one job is ``done`` only if the closing banner is
the one of its last job, so an ``irc`` or ``optfreq`` output that stops after its first job is not
``done``. An IRC runs in Q-Chem when the software of its level is Q-Chem, named or deduced, in ORCA
when it is ORCA (see :ref:`advanced`), and in Gaussian otherwise.

Every Q-Chem job of a density functional method, of any job type and including the
frequency job of an ``optfreq`` job, is written with ``XC_GRID 3`` (SG-3), unless the
user sets ``XC_GRID``: the default grid of Q-Chem 6.1 depends on the functional (SG-1 for
LDA and most GGAs and hybrids, SG-2 for meta-GGAs and B95- and B97-based functionals,
which include wB97X-D, and SG-3 for the Minnesota functionals), and a frequency job on
SG-1 gave two imaginary frequencies for a minimum. A job of a method that is not a
density functional has no ``XC_GRID``. ``fine`` only adds the ``GEOM_OPT_TOL_*``
tolerances.

``POINT_GROUP_SYMMETRY FALSE`` controls the use of symmetry throughout all modules:
it sets the point group to C1 and leaves the coordinates as they are in the input.
No rung of the ladder sets it; it is written for ``ignore_symmetry`` only, which the
markers of earlier versions of ARC stand for (``SYM_IGNORE`` with 250 SCF cycles,
``DIIS_GDM`` with 1000 SCF cycles and ``max_cycles`` with 250 optimization cycles;
the cycle limits never decrease).
``$rem`` text under
``args['trsh']['trsh']``, as an older ``restart.yml`` holds it, is read into the
remedies (``SYM_IGNORE True`` as ``ignore_symmetry``), and any other line is dropped
with a warning.

The status of a Q-Chem job is ``MaxOptCycles`` for an ``opt``, ``conf_opt`` or
``optfreq`` job whose output ends normally without the block that its optimizer
prints on success: ``OPTIMIZATION CONVERGED`` for a minimization and
``TRANSITION STATE CONVERGED`` or ``OPTIMIZATION CONVERGED`` for a transition state
search (job type ``ts``, or an output that echoes ``JOBTYPE ts``, in any case, with or
without ``=`` and with a trailing ``!`` comment): LIBOPT3 prints the first, and the
earlier optimizer, which Q-Chem 6.1 still uses for a constrained optimization and for
``GEOM_OPT_DRIVER OPTIMIZE``, the second. A search that ends normally with neither is
``MaxOptCycles``, with the last ``Final energy is`` line as its parsed line. The two limit messages,
``MAXIMUM OPTIMIZATION CYCLES REACHED`` of the earlier optimizer, which a ``scan`` job
reaches at a scan point, and the ``Optimization reached max iterations`` error of LIBOPT3,
which exits without the closing banner, are ``MaxOptCycles`` for every job that optimizes
and for a ``scan``, even if the closing banner follows them. The
``GEOM_OPT_MAX_CYCLES`` of ``$rem`` and the ``MAXITER`` of ``$geom_opt`` both set the
limit that LIBOPT3 honours (a job with either limit of 2 stopped after 2 cycles), and
the adapter writes both. The scan job has only the rung that raises the cycle limit.
The status is ``SCF`` for ``SCF failed``, ``InputError`` for an ``Illegal rem input``,
and ``Unknown`` for any other line that mentions an error.

The Q-Chem parser reads the energies of a one-dimensional scan from the
``PES scan, value`` lines. The scan is read only if it ended normally with every point of
its grid and each point's optimized geometry has the dihedral that is reported for it,
and is otherwise ``(None, None)``, which makes the Scheduler invalidate the rotor.
The points are rotated to start at the grid point nearest to the geometry that the scan
started from (at most half a step from the optimized conformer, as the quality check of the
scan expects its first point), turn by a full rotation, and end at a copy of the first
point. The energies are in kJ/mol relative to the lowest point and the angles are the
displacement from the first point, as for Gaussian. The coordinates are in the same order.
Because the closing point is a copy, the start and end consistency check of the scan
quality check reads the two computed ends of the grid, ``-180`` and ``180`` degrees, from
``parse_1d_scan_end_energies()``, which an adapter that does not define it leaves to the
first and last energies, and compares them to the same ``inconsistency_az`` threshold.
The ``parse_geometry()`` of a Q-Chem output is the last ``Standard Nuclear Orientation``
table that is closed by its dashed line (an output that is cut off inside its last table
gives the table before it): the final geometry of an optimization, and the frame of the
normal modes of the frequency job of an output that has two jobs.

Molpro remedies
~~~~~~~~~~~~~~~

``MolproRemedies`` (``arc/job/trsh/molpro.py``) has the fields ``shift_closed`` and
``shift_open`` (set together, stored as floats), ``hf_so_sci``, ``hf_maxdis``,
``hf_iptyp``, ``hf_nitord``, ``memory_mw_per_process`` and ``optg_numhess``. ARC
runs the Hartree-Fock program as restricted, and as restricted open-shell for a
species with unpaired electrons, so its two shifts are those of the closed-shell
orbitals (``SHIFTA``) and the open-shell orbitals (``SHIFTB``); alpha and beta shifts
belong to unrestricted Hartree-Fock only. The adapter writes the options after
``{hf``, and the shift as ``shift,<closed>,<open>;`` directly after it.

The failure is classified by the program that failed, which Molpro names in the
trailer (``The problem occurs in <module>``, with or without the leading ``?``) of the
error block that was matched, or in the closest ``Program *`` banner (any case, any
of the 2021 to 2026 banners): ``HFUnconverged`` (Restricted or Unrestricted
Hartree-Fock, ``RHF-SCF``, ``UHF-SCF``), ``KSUnconverged`` (``KS-SCF``, Kohn-Sham),
``MCSCFUnconverged``, ``CCUnconverged`` (a coupled-cluster program name, not
``frequencies``, and the random-phase approximation drivers ``RPA``, ``DIRPA`` and
``KSRPA``), ``VibUnconverged`` (``VSCF``, ``VCI``, ``VPT2``), ``OptUnconverged``, and ``Unconverged`` for an unrecognized
program, which takes the Hartree-Fock ladder. ``No convergence`` is matched in any
case. The remedies accumulate: every rung is
recorded as a marker in ``ess_trsh_methods``, and ``get_molpro_history_remedies()``
rebuilds the remedies of all of them on every pass, so a level shift persists across
a memory pass, and the memory persists across the next level shift pass. The
Hartree-Fock ladder and the memory ladder have their own markers and do not use one
another up.

* ``HFUnconverged``, in order: ``shift,-1.0,-0.5;`` (``MOLPRO_TRSH_LEVEL_SHIFT``);
  the second-order SO-SCI algorithm (``{hf,so-sci;``, which excludes the shift and
  the DIIS options, so it replaces the shift); DIIS with ``maxdis=30``,
  ``iptyp='DIIS'`` and ``nitord=20`` together with the shift; and KAIN with
  ``maxdis=10``, ``iptyp='KAIN'`` and ``nitord=10`` together with the shift.
* ``KSUnconverged`` takes the Hartree-Fock ladder, without the SO-SCI rung, which
  the manual documents for the Hartree-Fock program only. The rungs are rendered
  into the Kohn-Sham command, ``{rks,<functional>,maxdis=30,iptyp='DIIS',nitord=20;
  maxit,999;shift,-1.0,-0.5;}`` (``uks`` for an open-shell species), which always
  carries the ``maxit,999;`` that the Hartree-Fock block has. The adapter writes a DFT
  level as that manual form, ``ks``, ``rks`` or ``uks`` followed by the functional.
  The options of the Kohn-Sham program are those of the Hartree-Fock program, as the
  manual states; ARC has not run them.
* ``OptUnconverged``, for the optimization of a species that is not a TS with a
  Hartree-Fock, DFT or MP2 method, or a density-fitted MP2-F12 method that has
  analytic gradients: ``numhess=5`` on the ``optg`` command. A method that does
  not have analytic gradients (the other F12 methods) is not given it. A Molpro
  program that ARC labels as a density functional (``dcsd``, ``mp4``, ``rs2c``,
  ``sapt``, ``mppt`` and the like) is not a functional and is not given it either.
* ``Memory``: Molpro reports memory per process, in megawords, as the memory it asks
  to increase to, the memory it requires (also in the single line ``insufficient
  memory available - require N have M``), or the stack in use plus the array it
  failed to allocate. The stack per process is set to that amount (or to more than
  the current stack, if that is not larger), rounded up to the next 100 MW, and to
  three times the current stack if no amount is reported. The job memory is what the
  processes need, with 300 MW per process for the program itself. If that exceeds
  what a job may request on the server (``get_declared_max_job_memory_gb``), the number of
  processes is reduced to the number that fits, and the job is not troubleshooted if
  not even one process fits. If the server defines no node memory, the memory of the
  failed job is the limit. A failure that reports ``Memory requested is too high``
  lowers the memory instead, as for Q-Chem, but to no less than what one process
  needs with 100 MW of stack, or with the stack per process of an earlier
  increase if that is larger. The number of processes only goes down across passes.
* The first submission of a Molpro job never requests more than the job memory. The
  adapter writes ``memory,<stack>,m;``, the stack per process, which is what the job
  memory allows after the 300 MW per process, at least 100 MW
  (``MOLPRO_MIN_STACK_MW``); if less than that is left, the job runs on fewer
  processes, and on one at least. The adapter never raises the job memory itself,
  only the memory troubleshooting does, with one exception: if the job memory
  (below about 3 GB) cannot hold even one process with ``MOLPRO_MIN_STACK_MW``, the
  input has that stack on one process and the job memory is raised, with a
  warning, to what that process needs.
* ``MCSCFUnconverged`` (MULTI allows at most 40 iterations, and the adapter writes
  ``maxiter,40;`` for it, ``maxit,999;`` for any other program), ``CCUnconverged``,
  ``VibUnconverged``, ``UnreasonableNorm``, and an ``OptUnconverged`` that ``numhess`` does not apply to,
  are not troubleshooted. The SO-SCI rung writes ``maxit,40;``.

There is no retry at another basis set: the adapter always writes the basis set of
the level of theory. A ``vdz`` marker in ``ess_trsh_methods`` is skipped, a ``vdz``
text in ``args['trsh']`` of an older ``restart.yml`` is ignored with a warning, the
``shift`` marker is read as the first Hartree-Fock rung, and ``args['shift']`` of an
older ``restart.yml`` is read as the shift. The adapter writes no
``ORBITAL,IGNORE_ERROR;`` directive, which Molpro warns can lead to meaningless
results.

Gaussian remedies
~~~~~~~~~~~~~~~~~

``GaussianRemedies`` (``arc/job/trsh/gaussian.py``) is a frozen dataclass of what
the Gaussian retry changes: the ``opt``, ``scf`` and ``irc``
option groups, ``opt_max_cycles``, ``opt_tight``, ``xqc_allowed``, ``guess``,
``two_electron_accuracy``, ``integration_grid``, ``cc_max_cycles``, ``nosymm`` and
``extra_keywords``. The option groups are normalised (split on commas, stripped,
de-duplicated and sorted).

Its tag is ``gaussian``. ``read_field()`` reads the integration grid as a string.
The constructor raises a ``ValueError`` for a field of the wrong type, an option group (or
``extra_keywords``) that is not a list or tuple of strings, a ``maxcycle=N`` option
of ``opt`` (in any letter case) whose ``N`` is not plain decimal digits, and a
``maxcycle=N`` option of ``opt`` that differs from ``opt_max_cycles``.

The Gaussian adapter renders the remedies when it writes the input file. Route text
under a ``trsh`` key is read into the remedies that stand for it by
``upgrade_legacy_gaussian_trsh_args()``. In route text, only a
``maxcycle=N`` option of an ``opt`` keyword is the cycle limit of the
optimization; a ``maxcycle`` of an ``scf`` or ``irc`` keyword is not. The
integration grid, the coupled-cluster iteration limit, ``no_tight`` and ``no_xqc``
are read from ``ess_trsh_methods`` by ``get_gaussian_history_remedies()``. The
memory headroom markers stay in the history, and the adapter reads them from
there.

``GaussianTroubleshooter`` has one ``remedy_*`` method per failure class
(``remedy_checkfile``, ``remedy_scf``, ``remedy_cartesian``, ``remedy_loose_disp``,
``remedy_memory``, and others), and a method may hold a whole ladder:
``remedy_scf`` has five rungs, ``remedy_cc_maxcyc`` walks ``CC_MAXCYC_LADDER``,
and ``remedy_opt_maxcycles`` adds several ``opt=(...)`` rungs. A rung of an
existing ladder is one more branch in that method; a failure class that has no
method needs its own method. ``remedy_loose_disp`` is the shortest example:

.. code-block:: python

   def remedy_loose_disp(self) -> None:
       if 'DispUnconverged' in self.context.job_status['keywords'] and 'no_tight' not in self.ess_trsh_methods:
           self.ess_trsh_methods.append('no_tight')
           self.couldnt_trsh = False

A remedy method acts on the state of the instance. It reads
``self.context.job_status['keywords']`` and ``self.ess_trsh_methods``, and sets
the remedy fields of the pass (``self.opt_options`` through ``emit_opt_options()``,
``self.scf_options`` through ``add_scf_options()``, ``self.irc_options`` through
``add_irc_options()``, ``self.guess``, ``self.two_electron_accuracy`` and
``self.nosymm``), ``self.memory``, ``self.cpu_cores``, ``self.remove_checkfile`` or
``self.output_errors``. It returns nothing. To add a
Gaussian remedy, set one of these fields. A remedy that none of the existing fields
can express needs a new field on ``GaussianRemedies``, which ``apply_remedies()``
passes to the constructor, and the rendering of that field in the adapter.
``extra_keywords`` holds keywords that are read from route text and has no setter in
the troubleshooter. ``apply_remedies()`` builds the ``GaussianRemedies`` from the
fields after the last remedy ran. Use one
marker per rung (``cc_maxcyc=<N>``, ``memory_headroom_<fraction>``, ``opt=(...)``).

In ``GaussianTroubleshooter.apply_remedies()``:

* ``couldnt_trsh`` is set to ``True`` first. Each remedy that applies sets it to
  ``False``, and the remedies that find nothing left to do set it to ``True``
  (``remedy_memory_headroom`` when its fraction ladder is exhausted,
  ``remedy_memory`` when Gaussian requires more memory than the node-memory cap,
  or when no memory within the cap raises the job's ``%mem``). The remedies run in
  a fixed order, so the last one that sets it decides the outcome.
* The remedies of the pass are rebuilt from empty on every pass, and the
  scheduler replaces the ``trsh`` argument of the next job with the remedies of
  this pass. A remedy that must stay in the input of later retries therefore has
  to set its field again on every pass for as long as its marker is in the
  history. ``remedy_cartesian`` and ``remedy_nosymm`` do this with an ``elif``
  branch, and ``remedy_int_accuracy`` with an ``else`` branch, for a marker that is
  already present,
  ``remedy_scf`` rebuilds its ``scf`` options from the history on every pass, and
  ``remedy_opt_maxcycles`` sets the opt options of every rung that is recorded in
  the history, except that a method without an analytic Hessian (see
  ``gaussian_method_has_analytic_hessian``) never gets the ``calcfc``, ``recalcfc``
  or ``calcall`` rungs, and those already recorded in the history are left out of
  its opt options. A field that is set only on the pass that records its marker is
  absent from the next retry.
* ``apply_remedies()`` builds ``logger_info`` phrases, mostly from the markers
  anywhere in the history, so a remedy recorded on an earlier pass is logged
  again. The ``opt=cartesian`` phrase is built from the opt options of the pass, and the
  checkfile phrase from ``remove_checkfile``. ``remedy_memory`` and
  ``remedy_memory_headroom`` have no phrase and log their own lines. A remedy with
  neither, as the ``int=grid=300590`` and ``guess=INDO`` rungs of
  ``remedy_inaccurate_quadrature``, is not logged.
  When the pass ends with ``all_attempted`` the phrases are not logged. An info
  line says that all possible troubleshooting methods were already attempted, and
  ``report_couldnt_trsh()`` logs an error, ``Could not troubleshoot ...``, that
  names the methods tried.

A marker that the adapter acts on is read in the adapter, as the Gaussian adapter
does for ``no_tight`` and ``cc_maxcyc=<N>``.

Testing
~~~~~~~

Build a ``TrshContext``, call ``troubleshoot_ess_job()``, and assert on the
fields of the returned ``TrshResult`` by name. The examples below use
``troubleshoot_ess_job`` from ``arc.job.trsh`` and ``unittest.mock.patch``, and
``make_context()`` in
``arc/job/trsh/base_test.py`` builds a context from defaults and overrides, and
``_run_gaussian_ladder()`` in ``arc/job/trsh/gaussian_test.py`` drives a ladder by
feeding ``ess_trsh_methods`` back into the next call, as the scheduler does. A
test of a remedy covers the first application, a repeated call, and failures that
must not trigger it.

.. code-block:: python

   def test_displacement_only_failure_drops_tight_once(self):
       methods = list()
       context = make_context(software='gaussian',
                              job_status={'keywords': ['DispUnconverged'], 'error': ''},
                              ess_trsh_methods=methods)
       result = troubleshoot_ess_job(context)
       self.assertFalse(result.couldnt_trsh)
       self.assertIn('no_tight', result.ess_trsh_methods)
       self.assertIs(result.ess_trsh_methods, methods)

       result = troubleshoot_ess_job(context)
       self.assertTrue(result.couldnt_trsh)
       self.assertEqual(result.ess_trsh_methods.count('no_tight'), 1)
       self.assertIn('all_attempted', result.ess_trsh_methods)

The same helper tests the troubleshooter of an ESS, e.g.
``make_context(software='fictionalc', job_status={'keywords': ['Memory'], 'error': ''},
memory_gb=16)``, whose result has ``memory == 32`` and ``ess_trsh_methods ==
['memory']``.

Patching
~~~~~~~~

``mock.patch`` rebinds a name in the namespace it is given. A function looks up
the module-level names it uses in the module that defines it, at call time, so
patch a module-level name in the module that uses it, not in the package
``arc.job.trsh``, which holds a second reference to the same object. A dictionary
patched in place with ``patch.dict`` and a class attribute or method patched on
the class are seen through any reference, since the object is shared.

``GaussianTroubleshooter.remedy_memory`` calls ``get_gaussian_requested_memory_gb``
and reads ``servers``, both names of ``arc.job.trsh.gaussian``:

.. code-block:: python

   status = {'keywords': ['Memory'], 'error': 'Insufficient job memory.'}
   with patch.dict('arc.job.trsh.gaussian.servers', {'test_server': {'memory': 128}}), \
           patch('arc.job.trsh.gaussian.get_gaussian_requested_memory_gb', return_value=40):
       result = troubleshoot_ess_job(make_context(software='gaussian', server='test_server', job_status=status))
   self.assertEqual(result.memory, 40)

Patching ``arc.job.trsh.get_gaussian_requested_memory_gb`` instead has no effect
on this call, and ``result.memory`` is ``32``. The tests of the queue and node
troubleshooting patch ``arc.job.trsh.server.execute_command`` in the same way.
