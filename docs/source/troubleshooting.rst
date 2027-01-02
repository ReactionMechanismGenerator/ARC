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

1. ``set_default_server_memory()``. If the context names a server whose entry in
   the ``servers`` setting has no ``memory`` key, the entry is set to 64 GB and a
   warning is logged. The memory remedies of Molpro and Gaussian read this
   value.
2. ``refuse_unfixable_failure()``. A ``DiskSpace`` keyword is refused, and so is
   a ``BasisSet`` keyword whose error text contains ``Unrecognized basis set`` or
   ``is not appropriate for the this chemistry``. A refusal appends an error to
   ``output_errors`` and sets ``couldnt_trsh``.
3. ``refuse()``, a hook for failures specific to the ESS. It returns ``False`` by
   default. Gaussian uses it for the failures that
   ``get_gaussian_non_retryable_keyword()`` reports.
4. ``apply_remedies()``, which runs only if neither refusal fired. It changes the
   state of the instance and sets ``couldnt_trsh`` when no remedy is left. It may
   raise: the Orca troubleshooter raises ``TrshError`` for a DLPNO method with a
   single-electron species.
5. ``report_couldnt_trsh()``, which runs if ``couldnt_trsh`` is set, whether by a
   refusal or by ``apply_remedies()``. It logs an error and appends
   ``Error: Could not troubleshoot <job_type> for <label>! ...`` to
   ``output_errors``, naming the methods that were tried. ``trsh_attempt``
   entries of ``ess_trsh_methods`` are counted in the message and left out of the
   list of methods. A refusal therefore produces two ``output_errors`` entries,
   its own message and this report.
6. ``result()``, which collects the state of the instance into a ``TrshResult``.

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
``trsh_keyword``        The keyword(s) for the next input: a string, or a list of
                        strings for Gaussian. A Gaussian job refused before
                        ``apply_remedies()`` returns ``''``.
``memory``              The memory for the next job, in GB.
``shift``               The level shift (used by Molpro).
``cpu_cores``           The number of cpu cores for the next job.
``couldnt_trsh``        ``True`` if no remedy was found.
======================  ========================================================

The other fields are the attributes of the same name on the troubleshooter
instance, which start as: ``output_errors`` an empty list, ``remove_checkfile``
and ``couldnt_trsh`` ``False``, ``trsh_keyword`` and ``shift`` empty strings, and
``memory`` and ``cpu_cores`` the values of the context.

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
* The Molpro ``Memory`` branch, the Orca ``Memory`` and ``cpu`` branches, and
  the Gaussian ``remedy_memory`` apply on every pass whether or not their marker
  is in the list. The Molpro ``Memory`` branch appends ``memory`` each time and
  never sets ``couldnt_trsh``; the number of passes is bounded by
  ``max_ess_trsh``.
* ``remedy_cartesian``, ``remedy_int_accuracy`` and ``remedy_nosymm`` in Gaussian
  have an ``elif`` that re-adds their keyword and clears ``couldnt_trsh`` when the
  marker is already in the list (see `Adding a remedy`_).

Where the result goes
~~~~~~~~~~~~~~~~~~~~~

``Scheduler.troubleshoot_ess`` unpacks the result. It appends each entry of
``output_errors`` to the errors of the species, clears the ``checkfile`` of the
species when ``remove_checkfile`` is set, and assigns ``ess_trsh_methods`` back to
the job. Unless ``couldnt_trsh`` is set, it then calls ``Scheduler.run_job``, which
builds the next job:
a non-empty ``trsh_keyword`` becomes ``args['trsh'] = {'trsh': trsh_keyword}`` of
the job, a non-empty ``shift`` becomes ``args['shift']``, ``memory`` becomes ``job_memory_gb``, and
``cpu_cores`` and ``ess_trsh_methods`` are passed to the adapter constructor. The
adapter of an ESS is responsible for writing these into its input file or
submit script.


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
     ``cpu_cores``, ``trsh_keyword``, ``shift``, ``remove_checkfile``,
     ``output_errors``). It sets ``self.couldnt_trsh = True`` when no remedy
     applies. The TeraChem troubleshooter does only that.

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

4. At the bottom of the module, register the class under the job adapter name
   with ``register_ess_troubleshooter('<job adapter name>', <Class>)``. It raises
   ``TypeError`` for a class that is not a subclass of ``ESSTroubleshooter``.
5. Import the class in ``arc/job/trsh/__init__.py`` and add it to ``__all__``.
   The import runs the registration, and its position among the other ESS imports
   sets the precedence of substring matching.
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

   from arc.job.trsh.base import ESSTroubleshooter, register_ess_troubleshooter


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


   class FictionalCTroubleshooter(ESSTroubleshooter):
       """
       Determine the status of a failed fictionalc job and troubleshoot it.
       """

       conformer_trsh_levels = ('b3lyp/def2-svp',)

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
               self.trsh_keyword = 'scf_damping 0.5'
           else:
               self.couldnt_trsh = True


   register_ess_troubleshooter('fictionalc', FictionalCTroubleshooter)


Adding a remedy
---------------

In the Q-Chem, Orca and Molpro troubleshooters, ``apply_remedies()`` is a single
``if``/``elif`` chain that ends in ``else: self.couldnt_trsh = True``. A remedy is
a branch of that chain, guarded by its marker.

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
``self.trsh_keyword``, ``self.memory``, ``self.cpu_cores``, ``self.shift``,
``self.remove_checkfile`` or ``self.output_errors``. It returns nothing. Use one
marker per rung (``cc_maxcyc=<N>``, ``memory_headroom_<fraction>``, ``opt=(...)``).

In ``GaussianTroubleshooter.apply_remedies()``:

* ``couldnt_trsh`` is set to ``True`` first. Each remedy that applies sets it to
  ``False``, and the remedies that find nothing left to do set it to ``True``
  (``remedy_memory_headroom`` when its fraction ladder is exhausted,
  ``remedy_memory`` when Gaussian requires more memory than the node-memory cap,
  or when no memory within the cap raises the job's ``%mem``). The remedies run in
  a fixed order, so the last one that sets it decides the outcome.
* ``trsh_keyword`` is a list that is reset to empty on every pass, and the
  scheduler replaces the ``trsh`` argument of the next job with the value of this
  pass. A route keyword that must stay in the input of later retries therefore has
  to be emitted again on every pass for as long as its marker is in the history.
  ``remedy_cartesian``, ``remedy_int_accuracy`` and ``remedy_nosymm`` do this with
  an ``elif`` branch for a marker that is already present, and ``remedy_scf``
  rebuilds its ``scf=(...)`` keyword from the history on every pass. A keyword that
  is appended only on the pass that records its marker is absent from the next
  retry.
* ``apply_remedies()`` builds ``logger_info`` phrases, mostly from the markers
  anywhere in the history, so a remedy recorded on an earlier pass is logged
  again. The ``opt=(cartesian)`` phrase is built from ``trsh_keyword``, and the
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
