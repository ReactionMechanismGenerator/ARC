"""
The ARC troubleshooting ("trsh") package.
``ess`` determines the status of an ESS job and troubleshoots it, delegating to one module per ESS
(``gaussian``, ``qchem``, ``orca``, ``molpro``, ``terachem``). ``scan`` and ``freq`` troubleshoot rotor scans and
negative frequencies; ``server`` troubleshoots queues and nodes.
Each ESS has a troubleshooter class registered under the name of its job adapter, see ``base``. The per-ESS modules
are imported in the order gaussian, qchem, orca, molpro, terachem, which is the precedence of matching a software name
by substring.
The dispatchers, troubleshooters, helpers and constants listed in ``__all__`` are importable from this package.
"""

from arc.job.trsh.base import (ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING,
                               ESSTroubleshooter,
                               TrshContext,
                               TrshResult,
                               UnsupportedESSTroubleshooter,
                               get_ess_troubleshooter,
                               get_registered_ess_troubleshooters,
                               register_ess_troubleshooter
                               )
from arc.job.trsh.ess import (determine_ess_status,
                              determine_ess_status_from_yaml,
                              determine_job_log_memory_issues,
                              trsh_conformer_isomorphism,
                              trsh_ess_job,
                              troubleshoot_ess_job
                              )
from arc.job.trsh.freq import trsh_negative_freq
from arc.job.trsh.gaussian import (CC_MAXCYC_LADDER,
                                   GAUSSIAN_CARTESIAN_JOB_TYPES,
                                   GAUSSIAN_CC_METHOD_PATTERN,
                                   GAUSSIAN_COMPOSITE_CC_STEPS,
                                   GAUSSIAN_COMPOSITE_METHODS_WITH_ANALYTIC_HESSIAN,
                                   GAUSSIAN_COMPOSITE_METHODS_WITHOUT_ANALYTIC_HESSIAN,
                                   GAUSSIAN_CORRELATED_METHOD_PATTERN,
                                   GAUSSIAN_DFT_PATTERN_WITH_WAVEFUNCTION_MARKERS,
                                   GAUSSIAN_DOUBLE_HYBRID_ANALYTIC_HESSIAN_PATTERN,
                                   GAUSSIAN_DOUBLE_HYBRIDS_WITHOUT_ANALYTIC_HESSIAN,
                                   GAUSSIAN_NON_RETRYABLE_KEYWORDS,
                                   GAUSSIAN_OPT_JOB_TYPES,
                                   GAUSSIAN_PROJECTION_FAILURES,
                                   GAUSSIAN_SCF_FAILURE_KEYWORDS,
                                   GAUSSIAN_SEMIEMPIRICAL_METHODS,
                                   GAUSSIAN_SEMIEMPIRICAL_METHODS_WITH_ANALYTIC_HESSIAN,
                                   GAUSSIAN_WAVEFUNCTION_ANALYTIC_HESSIAN_PATTERN,
                                   MEGAWORD_MIB,
                                   GaussianTroubleshooter,
                                   gaussian_memory_raises_input_memory,
                                   gaussian_method_has_analytic_hessian,
                                   get_gaussian_cc_maxcyc_rungs,
                                   get_gaussian_cc_maxcyc_target,
                                   get_gaussian_method_maxcyc,
                                   get_gaussian_non_retryable_keyword,
                                   get_gaussian_opt_steps,
                                   get_gaussian_requested_memory_gb,
                                   get_gaussian_restart_xyz,
                                   get_scf_route_parameters,
                                   prioritize_opt_methods,
                                   select_gaussian_restart_step,
                                   split_gaussian_maxcyc_options,
                                   split_gaussian_method_options,
                                   )
from arc.job.trsh.qchem import QChemTroubleshooter
from arc.job.trsh.orca import OrcaTroubleshooter
from arc.job.trsh.molpro import MolproTroubleshooter
from arc.job.trsh.terachem import TeraChemTroubleshooter
from arc.job.trsh.scan import scan_quality_check, trsh_scan_job, trsh_special_rotor
from arc.job.trsh.server import trsh_job_on_server, trsh_job_queue

__all__ = ['ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING',
           'CC_MAXCYC_LADDER',
           'ESSTroubleshooter',
           'GAUSSIAN_CARTESIAN_JOB_TYPES',
           'GAUSSIAN_CC_METHOD_PATTERN',
           'GAUSSIAN_COMPOSITE_CC_STEPS',
           'GAUSSIAN_COMPOSITE_METHODS_WITH_ANALYTIC_HESSIAN',
           'GAUSSIAN_COMPOSITE_METHODS_WITHOUT_ANALYTIC_HESSIAN',
           'GAUSSIAN_CORRELATED_METHOD_PATTERN',
           'GAUSSIAN_DFT_PATTERN_WITH_WAVEFUNCTION_MARKERS',
           'GAUSSIAN_DOUBLE_HYBRID_ANALYTIC_HESSIAN_PATTERN',
           'GAUSSIAN_DOUBLE_HYBRIDS_WITHOUT_ANALYTIC_HESSIAN',
           'GAUSSIAN_NON_RETRYABLE_KEYWORDS',
           'GAUSSIAN_OPT_JOB_TYPES',
           'GAUSSIAN_PROJECTION_FAILURES',
           'GAUSSIAN_SCF_FAILURE_KEYWORDS',
           'GAUSSIAN_SEMIEMPIRICAL_METHODS',
           'GAUSSIAN_SEMIEMPIRICAL_METHODS_WITH_ANALYTIC_HESSIAN',
           'GAUSSIAN_WAVEFUNCTION_ANALYTIC_HESSIAN_PATTERN',
           'GaussianTroubleshooter',
           'MEGAWORD_MIB',
           'MolproTroubleshooter',
           'OrcaTroubleshooter',
           'QChemTroubleshooter',
           'TeraChemTroubleshooter',
           'TrshContext',
           'TrshResult',
           'UnsupportedESSTroubleshooter',
           'determine_ess_status',
           'determine_ess_status_from_yaml',
           'determine_job_log_memory_issues',
           'gaussian_memory_raises_input_memory',
           'gaussian_method_has_analytic_hessian',
           'get_ess_troubleshooter',
           'get_gaussian_cc_maxcyc_rungs',
           'get_gaussian_cc_maxcyc_target',
           'get_gaussian_method_maxcyc',
           'get_gaussian_non_retryable_keyword',
           'get_gaussian_opt_steps',
           'get_gaussian_requested_memory_gb',
           'get_gaussian_restart_xyz',
           'get_registered_ess_troubleshooters',
           'get_scf_route_parameters',
           'prioritize_opt_methods',
           'register_ess_troubleshooter',
           'scan_quality_check',
           'select_gaussian_restart_step',
           'split_gaussian_maxcyc_options',
           'split_gaussian_method_options',
           'troubleshoot_ess_job',
           'trsh_conformer_isomorphism',
           'trsh_ess_job',
           'trsh_job_on_server',
           'trsh_job_queue',
           'trsh_negative_freq',
           'trsh_scan_job',
           'trsh_special_rotor']
