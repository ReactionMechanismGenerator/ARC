"""
The troubleshooter of an ESS: the context of a failed job, the result of troubleshooting it, the abstract
troubleshooter that each ESS implements, and the registry that maps a job adapter name to its troubleshooter.

Adding troubleshooting for an ESS:

1. Subclass ``ESSTroubleshooter`` in ``arc/job/trsh/<ess>.py``, implementing ``determine_status`` and
   ``apply_remedies``, and optionally ``refuse``, ``conformer_trsh_levels`` and ``match_software_by_substring``.
2. Call ``register_ess_troubleshooter('<job adapter name>', <Class>)`` at the bottom of that module.
3. Import the class in ``arc/job/trsh/__init__.py``.

A job adapter without ESS troubleshooting is instead listed in ``ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING``.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

from arc.common import get_logger
from arc.imports import settings
from arc.level import Level

logger = get_logger()

servers = settings['servers']

ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING = frozenset({'ase', 'autotst', 'cfour', 'crest', 'gcn', 'goflow', 'heuristics',
                                                  'kinbot', 'linear', 'mockter', 'openbabel', 'psi4', 'pyscf', 'rits',
                                                  'torchani', 'xtb', 'xtb_gsm'})

_registered_ess_troubleshooters = dict()


@dataclass(frozen=True, kw_only=True)
class TrshContext:
    """
    The failed job a troubleshooting pass works on.

    ``ess_trsh_methods`` is the caller's list, which the pass appends to in place.
    """
    label: str
    level_of_theory: Level
    server: str | None
    job_status: dict
    job_type: str
    software: str
    fine: bool
    memory_gb: float
    num_heavy_atoms: int
    cpu_cores: int
    ess_trsh_methods: list
    is_h: bool = False
    is_monoatomic: bool = False
    is_ts: bool = False


class TrshResult(NamedTuple):
    """
    The outcome of a troubleshooting pass, in the order of the tuple ``trsh_ess_job`` returns.
    """
    output_errors: list[str]
    ess_trsh_methods: list
    remove_checkfile: bool
    level_of_theory: Level
    software: str
    job_type: str
    fine: bool
    trsh_keyword: str | list[str]
    memory: float
    shift: str
    cpu_cores: int
    couldnt_trsh: bool


class ESSTroubleshooter(ABC):
    """
    Determine the status of a failed job of one ESS and troubleshoot it.

    A pass first applies the default server memory, then refuses failures that no remedy can fix, and otherwise
    applies the remedies of the ESS. The state of the pass is kept on the instance, and ``ess_trsh_methods`` is the
    list of the context itself, never a copy.

    Attributes:
        match_software_by_substring (bool): Whether a software name that contains the name this troubleshooter is
                                            registered under (e.g., ``orca_neb``) resolves to it.
        conformer_trsh_levels (tuple[str, ...] | None): The levels of theory to troubleshoot a conformer
                                                         isomorphism failure at, or ``None`` if there are none.
    """

    match_software_by_substring: ClassVar[bool] = False
    conformer_trsh_levels: ClassVar[tuple[str, ...] | None] = None

    def __init__(self, context: TrshContext) -> None:
        self.context = context
        self.output_errors = list()
        self.ess_trsh_methods = context.ess_trsh_methods
        self.remove_checkfile = False
        self.couldnt_trsh = False
        self.trsh_keyword = ''
        self.memory = context.memory_gb
        self.shift = ''
        self.cpu_cores = context.cpu_cores

    @classmethod
    @abstractmethod
    def determine_status(cls,
                         *,
                         lines: list[str],
                         forward_lines: tuple[str, ...],
                         reverse_lines: tuple[str, ...],
                         species_label: str,
                         job_type: str,
                         ) -> tuple[str, list[str], str, str]:
        """
        Determine the status of a job from the lines of its output file.

        Args:
            lines (list[str]): The lines of the ESS output file, in file order.
            forward_lines (tuple[str, ...]): The lines of the ESS output file, in file order.
            reverse_lines (tuple[str, ...]): The lines of the ESS output file, in reverse order.
            species_label (str): The species label.
            job_type (str): The job type (e.g., 'opt, 'freq', 'ts', 'sp').

        Returns: tuple[str, list[str], str, str]
            - The status. Either 'done' or 'errored'.
            - The standardized error keywords.
            - A description of the error.
            - The parsed line from the ESS output file indicating the error.
        """

    @classmethod
    def next_conformer_trsh_level(cls, ess_trsh_methods: list) -> str | None:
        """
        Pick the first level in ``conformer_trsh_levels`` that was not yet tried, and record it as tried.

        Args:
            ess_trsh_methods (list): The troubleshooting methods tried for this job. Appended to in place.

        Returns: str | None
            The level of theory to troubleshoot at, or ``None`` if every level was already tried.
        """
        for method in cls.conformer_trsh_levels:
            if 'conformer ' + method in ess_trsh_methods:
                continue
            ess_trsh_methods.append('conformer ' + method)
            return method
        return None

    def troubleshoot(self) -> TrshResult:
        """
        Run one troubleshooting pass.

        Returns: TrshResult
            The outcome of the pass.
        """
        self.set_default_server_memory()
        if not self.refuse_unfixable_failure() and not self.refuse():
            self.apply_remedies()
        if self.couldnt_trsh:
            self.report_couldnt_trsh()
        return self.result()

    def set_default_server_memory(self) -> None:
        """
        Set the maximum node memory of the server to 64 GB, with a warning, if the server does not define one.
        """
        server = self.context.server
        if server is not None and 'memory' not in servers[server]:
            servers[server]['memory'] = 64
            logger.warning(f'A "memory" key (relating to the *maximum* physical node memory) was not defined '
                           f'for server {server}. Setting it to 64 GB (as a guess). This will affect job '
                           f'troubleshooting methods which attempt to increase the job memory. This value should be '
                           f'specified in the servers dictionary in settings.py')

    def refuse_unfixable_failure(self) -> bool:
        """
        Refuse a job that ran out of disc space, or that failed on a basis set that is not recognized or not
        appropriate for the chemistry. No ESS remedy can fix either.

        Returns:
            bool: Whether the failure was refused.
        """
        context = self.context
        job_status = context.job_status
        if 'DiskSpace' in job_status['keywords']:
            self.output_errors.append(f'Error: Could not troubleshoot {context.job_type} for {context.label}! '
                                      f'The job ran out of disc space on {context.server}; ')
            logger.error(f'Could not troubleshoot {context.job_type} for {context.label}! '
                         f'The job ran out of disc space on {context.server}')
            self.couldnt_trsh = True
            return True
        if 'BasisSet' in job_status['keywords'] \
                and ('Unrecognized basis set' in job_status['error']
                     or 'is not appropriate for the this chemistry' in job_status['error']):
            self.output_errors.append(f'Error: Could not recognize basis set {job_status["error"].split()[-1]} '
                                      f'in {context.software}; ')
            self.couldnt_trsh = True
            logger.error(f'Could not troubleshoot {context.job_type} job in {context.software} for {context.label}: '
                         f'the basis set is not recognized or is not appropriate for this chemistry.')
            return True
        return False

    def refuse(self) -> bool:
        """
        Refuse a failure that is specific to this ESS and that no remedy can fix. Refuses nothing by default.

        Returns:
            bool: Whether the failure was refused.
        """
        return False

    @abstractmethod
    def apply_remedies(self) -> None:
        """
        Apply the remedy of the ESS to the state of the pass.
        """

    def report_couldnt_trsh(self) -> None:
        """
        Log and record that the job could not be troubleshooted, naming the methods that were tried.
        """
        context = self.context
        trsh_attempt_count = self.ess_trsh_methods.count('trsh_attempt')
        filtered_methods = [method for method in self.ess_trsh_methods if method != 'trsh_attempt']
        if trsh_attempt_count > 0:
            if filtered_methods:
                message = f'Tried troubleshooting {trsh_attempt_count} time(s), ' \
                          f'with the following methods: {filtered_methods}'
            else:
                message = f'Tried troubleshooting {trsh_attempt_count} time(s); ' \
                          f'No applicable troubleshooting methods found'
        else:
            if filtered_methods:
                message = f'Tried troubleshooting with the following methods: {filtered_methods}'
            else:
                message = 'No applicable troubleshooting methods found'
        logger.error(f'Could not troubleshoot {context.job_type} for {context.label}! '
                     f'{message}')
        self.output_errors.append(f'Error: Could not troubleshoot {context.job_type} for {context.label}! '
                                  f'{message}; ')

    def result(self) -> TrshResult:
        """
        Collect the state of the pass.

        Returns: TrshResult
            The outcome of the pass.
        """
        return TrshResult(output_errors=self.output_errors,
                          ess_trsh_methods=self.ess_trsh_methods,
                          remove_checkfile=self.remove_checkfile,
                          level_of_theory=self.context.level_of_theory,
                          software=self.context.software,
                          job_type=self.context.job_type,
                          fine=self.context.fine,
                          trsh_keyword=self.trsh_keyword,
                          memory=self.memory,
                          shift=self.shift,
                          cpu_cores=self.cpu_cores,
                          couldnt_trsh=self.couldnt_trsh,
                          )


class UnsupportedESSTroubleshooter(ESSTroubleshooter):
    """
    The troubleshooter of a software without troubleshooting. It reports an empty status and cannot troubleshoot.
    """

    @classmethod
    def determine_status(cls,
                         *,
                         lines: list[str],
                         forward_lines: tuple[str, ...],
                         reverse_lines: tuple[str, ...],
                         species_label: str,
                         job_type: str,
                         ) -> tuple[str, list[str], str, str]:
        """
        Report an empty status.
        """
        return '', list(), '', ''

    def apply_remedies(self) -> None:
        """
        Log that troubleshooting is not implemented for the software, and mark the job as not troubleshooted.
        """
        logger.error(f'Troubleshooting methods are not implemented for {self.context.software}')
        self.couldnt_trsh = True


def register_ess_troubleshooter(software: str,
                                troubleshooter_class: type[ESSTroubleshooter],
                                ) -> None:
    """
    A register for ESS troubleshooters.

    Args:
        software (str): The name of the job adapter the troubleshooter belongs to, case-sensitive.
        troubleshooter_class (type[ESSTroubleshooter]): The troubleshooter class (a child of ESSTroubleshooter).

    Raises:
        TypeError: If ``troubleshooter_class`` is not a subclass of ESSTroubleshooter.
    """
    if not issubclass(troubleshooter_class, ESSTroubleshooter):
        raise TypeError(f'Troubleshooter class {troubleshooter_class} is not a subclass of ESSTroubleshooter.')
    _registered_ess_troubleshooters[software] = troubleshooter_class


def get_registered_ess_troubleshooters() -> dict[str, type[ESSTroubleshooter]]:
    """
    Get the registry of currently registered ESS troubleshooters.

    Returns:
        dict[str, type[ESSTroubleshooter]]: A mapping of software names to their troubleshooter classes, in the
                                            order of registration.
    """
    return _registered_ess_troubleshooters


def get_ess_troubleshooter(software: str,
                           match_substring: bool = False,
                           ) -> type[ESSTroubleshooter] | None:
    """
    Find the troubleshooter of a software.

    Args:
        software (str): The software name.
        match_substring (bool, optional): Whether to fall back, if no troubleshooter is registered under the exact
                                          name, to the first registered troubleshooter that matches by substring
                                          and whose name is contained in ``software`` (e.g., ``orca_neb``).

    Returns:
        type[ESSTroubleshooter] | None: The troubleshooter class, or ``None`` if there is none.
    """
    troubleshooter_class = _registered_ess_troubleshooters.get(software)
    if troubleshooter_class is None and match_substring:
        troubleshooter_class = next((registered for name, registered in _registered_ess_troubleshooters.items()
                                     if registered.match_software_by_substring and name in software), None)
    return troubleshooter_class
