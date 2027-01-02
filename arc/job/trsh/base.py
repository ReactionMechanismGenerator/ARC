"""
The troubleshooter of an ESS: the context of a failed job, the result of troubleshooting it, the abstract
troubleshooter that each ESS implements, and the registry that maps a job adapter name to its troubleshooter.

Adding troubleshooting for an ESS:

1. Subclass ``ESSTroubleshooter`` in ``arc/job/trsh/<ess>.py``, implementing ``determine_status`` and
   ``apply_remedies``, and optionally ``refuse``, ``conformer_trsh_levels`` and ``match_software_by_substring``.
2. If the ESS has remedies that change its input text, subclass ``ESSRemedies`` with one field per remedy, set it as
   ``remedies_class`` of the troubleshooter, and have ``apply_remedies`` set ``self.remedies``. The job adapter reads
   them back with ``read_remedies``.
3. Call ``register_ess_troubleshooter('<job adapter name>', <Class>)`` at the bottom of that module.
4. Import the classes in ``arc/job/trsh/__init__.py``.

A job adapter without ESS troubleshooting is instead listed in ``ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING``.
"""

import dataclasses
import re
from abc import ABC, abstractmethod
from typing import Callable, ClassVar, NamedTuple

from arc.common import get_logger
from arc.imports import settings
from arc.level import Level

logger = get_logger()

servers = settings['servers']
default_job_settings = settings['default_job_settings']

REMEDIES_KEY = 'remedies'

ADAPTERS_WITHOUT_ESS_TROUBLESHOOTING = frozenset({'ase', 'autotst', 'cfour', 'crest', 'gcn', 'goflow', 'heuristics',
                                                  'kinbot', 'linear', 'mockter', 'openbabel', 'psi4', 'pyscf', 'qst2',
                                                  'rits', 'torchani', 'xtb', 'xtb_gsm'})

_registered_ess_troubleshooters = dict()


DEFAULT_SERVER_NODE_MEMORY_GB = 64
MEMORY_LOWERED_MARKER = 'memory_lowered'
JOB_MEMORY_PER_USED_MEMORY = 4.5
USED_MEMORY_PATTERN = re.compile(r'used only ([\d.]+) GB')


def get_declared_max_job_memory_gb(server: str | None) -> float | None:
    """
    Get the largest job memory a server accepts according to the node memory that the ``servers`` setting declares for
    it, which is the fraction of that memory that a job may request. A server that declares none has no limit here,
    unlike ``ESSTroubleshooter.get_max_job_memory_gb``, which assumes ``DEFAULT_SERVER_NODE_MEMORY_GB`` for it.

    Args:
        server (str | None): The server name.

    Returns:
        float | None: The memory in GB, or ``None`` if the server is unknown or does not define its node memory.
    """
    if server is None or server not in servers or 'memory' not in servers[server]:
        return None
    return servers[server]['memory'] * default_job_settings.get('job_max_server_node_memory_allocation', 0.95)


@dataclasses.dataclass(frozen=True, kw_only=True)
class TrshContext:
    """
    The failed job a troubleshooting pass works on.

    ``ess_trsh_methods`` is the caller's list, which the pass appends to in place. ``job_args`` is the ``args`` of the
    failed job, which holds the keywords and blocks of the user, and ``has_constraints`` is whether the job had
    constraints. ``has_restart_geometry`` is whether the caller has a geometry of the failed job that the next job can
    start from.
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
    job_args: dict | None = None
    has_constraints: bool = False
    has_restart_geometry: bool = False


class TrshResult(NamedTuple):
    """
    The outcome of a troubleshooting pass, in the order of the tuple ``trsh_ess_job`` returns.

    ``trsh_keyword`` is an empty string if the pass has no remedies that change the input, and otherwise a dictionary
    that holds the remedies under ``REMEDIES_KEY``, which becomes the ``args['trsh']`` of the next job. ``shift`` is
    always an empty string.
    """
    output_errors: list[str]
    ess_trsh_methods: list
    remove_checkfile: bool
    level_of_theory: Level
    software: str
    job_type: str
    fine: bool
    trsh_keyword: str | dict
    memory: float
    shift: str
    cpu_cores: int
    couldnt_trsh: bool


@dataclasses.dataclass(frozen=True, kw_only=True)
class ESSRemedies:
    """
    The remedies of a troubleshooting pass that change the input of a job, in the form the job adapter renders them.

    A subclass declares one field per remedy, with a default that requests no remedy, and sets ``software`` to the name
    of the job adapter that renders it and ``display_name`` to the name of the ESS in error messages. A field whose
    default is a tuple holds a list of strings.
    """
    software: ClassVar[str] = ''
    display_name: ClassVar[str] = ''

    def as_dict(self) -> dict:
        """
        Represent the remedies as a dictionary of plain types, which a YAML file stores.

        Returns:
            dict: The ``software`` tag and the fields that differ from their defaults, with tuples as lists.
        """
        content = {'software': self.software}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value != field.default:
                content[field.name] = list(value) if isinstance(value, tuple) else value
        return content

    def as_trsh_keyword(self) -> dict:
        """
        Represent the remedies as the ``trsh_keyword`` of a troubleshooting result.

        Returns:
            dict: The dictionary representation of the remedies under ``REMEDIES_KEY``.
        """
        return {REMEDIES_KEY: self.as_dict()}

    @classmethod
    def from_dict(cls, content: dict) -> 'ESSRemedies':
        """
        Rebuild the remedies from their dictionary representation, see ``as_dict``.

        Args:
            content (dict): The dictionary representation.

        Raises:
            ValueError: If ``content`` is not a dictionary tagged with ``software``, if a key is not a field, if a
                        field that takes a list is not given one, or for any reason the constructor raises.

        Returns:
            ESSRemedies: The remedies.
        """
        if not isinstance(content, dict) or content.get('software') != cls.software:
            raise ValueError(f'The remedies must be a dictionary tagged with software "{cls.software}", '
                             f'got {content}.')
        names = {field.name for field in dataclasses.fields(cls)}
        unknown = sorted(set(content) - names - {'software'})
        if unknown:
            raise ValueError(f'Unknown {cls.display_name} remedies: {unknown}.')
        return cls(**{name: cls.read_field(name, value) for name, value in content.items() if name != 'software'})

    @classmethod
    def read_field(cls, name: str, value):
        """
        Read the value of a field from its dictionary representation.

        Args:
            name (str): The field name.
            value: The stored value.

        Raises:
            ValueError: If the field takes a list and ``value`` is not a list or a tuple.

        Returns:
            The value for the constructor, a tuple for a field that takes a list.
        """
        field = next(field for field in dataclasses.fields(cls) if field.name == name)
        if isinstance(field.default, tuple):
            if not isinstance(value, (list, tuple)):
                raise ValueError(f'The {cls.display_name} remedy "{name}" must be a list, got {value}.')
            return tuple(value)
        return value

    def check_types(self,
                    *,
                    string_tuples: tuple[str, ...] = (),
                    bools: tuple[str, ...] = (),
                    ints: tuple[str, ...] = (),
                    floats: tuple[str, ...] = (),
                    strings: tuple[str, ...] = (),
                    ) -> None:
        """
        Check the types of the fields, naming the fields of each type. A bool is never an int or a float.

        Args:
            string_tuples (tuple[str, ...], optional): Fields that hold a list or tuple of strings.
            bools (tuple[str, ...], optional): Fields that hold a bool.
            ints (tuple[str, ...], optional): Fields that hold an int or ``None``.
            floats (tuple[str, ...], optional): Fields that hold an int, a float or ``None``.
            strings (tuple[str, ...], optional): Fields that hold a string or ``None``.

        Raises:
            ValueError: If a field has the wrong type.
        """
        prefix = f'The {self.display_name} remedy'
        for name in string_tuples:
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
                raise ValueError(f'{prefix} "{name}" must be a list of strings, got {value!r}.')
        for name in bools:
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{prefix} "{name}" must be a bool, got {getattr(self, name)!r}.')
        for name in ints:
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(f'{prefix} "{name}" must be an int or None, got {value!r}.')
        for name in strings:
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f'{prefix} "{name}" must be a string or None, got {value!r}.')
        for name in floats:
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)):
                raise ValueError(f'{prefix} "{name}" must be a number or None, got {value!r}.')


def read_remedies(trsh_args: dict | None,
                  remedies_class: type[ESSRemedies],
                  upgrade_legacy: Callable[[dict], ESSRemedies],
                  ) -> ESSRemedies:
    """
    Read the remedies of a job from its ``args['trsh']``.

    Args:
        trsh_args (dict | None): The ``args['trsh']`` of the job. Structured remedies are read from its
                                 ``REMEDIES_KEY`` entry. Without one, ``upgrade_legacy`` reads the arguments.
        remedies_class (type[ESSRemedies]): The remedies class of the ESS of the job.
        upgrade_legacy (Callable[[dict], ESSRemedies]): Reads the remedies of arguments that an earlier version of
                                                         ARC wrote. It is called with an empty dictionary if
                                                         ``trsh_args`` is not a dictionary.

    Raises:
        ValueError: If the structured remedies are not tagged with the software of ``remedies_class``, or are invalid.

    Returns:
        ESSRemedies: The remedies.
    """
    if isinstance(trsh_args, dict) and REMEDIES_KEY in trsh_args:
        return remedies_class.from_dict(trsh_args[REMEDIES_KEY])
    return upgrade_legacy(trsh_args if isinstance(trsh_args, dict) else dict())


class ESSTroubleshooter(ABC):
    """
    Determine the status of a failed job of one ESS and troubleshoot it.

    A pass first warns if the server does not define its node memory, then refuses a job that finished without an
    error and the failures that no remedy can fix, and otherwise applies the remedies of the ESS. The state of the
    pass is kept on the instance, and ``ess_trsh_methods`` is the list of the context itself, never a copy.

    Attributes:
        match_software_by_substring (bool): Whether a software name that contains the name this troubleshooter is
                                            registered under (e.g., ``orca_neb``) resolves to it.
        conformer_trsh_levels (tuple[str, ...] | None): The levels of theory to troubleshoot a conformer
                                                         isomorphism failure at, or ``None`` if there are none.
        remedies_class (type[ESSRemedies] | None): The class of the remedies that change the input of the ESS, or
                                                    ``None`` if the ESS has none.
        remedies (ESSRemedies | None): The remedies of the pass, or ``None`` if it has none.
        level_of_theory (Level): The level of theory of the next job, the level of the failed job unless a remedy
                                 changes it.
    """

    match_software_by_substring: ClassVar[bool] = False
    conformer_trsh_levels: ClassVar[tuple[str, ...] | None] = None
    remedies_class: ClassVar[type[ESSRemedies] | None] = None

    def __init__(self, context: TrshContext) -> None:
        self.context = context
        self.output_errors = list()
        self.ess_trsh_methods = context.ess_trsh_methods
        self.remove_checkfile = False
        self.couldnt_trsh = False
        self.remedies = None
        self.level_of_theory = context.level_of_theory
        self.memory = context.memory_gb
        self.cpu_cores = context.cpu_cores
        self.node_memory_gb = DEFAULT_SERVER_NODE_MEMORY_GB
        if context.server is not None:
            self.node_memory_gb = servers.get(context.server, dict()).get('memory', DEFAULT_SERVER_NODE_MEMORY_GB)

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
        self.warn_default_server_memory()
        if self.refuse_finished_job():
            return self.result()
        if not self.refuse_unfixable_failure() and not self.refuse():
            self.apply_remedies()
        if self.couldnt_trsh:
            self.report_couldnt_trsh()
        return self.result()

    def warn_default_server_memory(self) -> None:
        """
        Warn, if the server does not define its maximum node memory, that the troubleshooting of this pass assumes
        ``DEFAULT_SERVER_NODE_MEMORY_GB``. The ``servers`` dictionary is not changed.
        """
        server = self.context.server
        if server is not None and 'memory' not in servers.get(server, dict()):
            logger.warning(f'The "memory" key (the maximum physical node memory) is not defined for server '
                           f'{server} in the servers dictionary of settings.py. Troubleshooting this job assumes a '
                           f'node memory of {DEFAULT_SERVER_NODE_MEMORY_GB} GB when it raises the job memory or '
                           f'estimates the memory a job needs. The servers dictionary is not changed; add the '
                           f'"memory" key to it to set the node memory.')

    def get_max_job_memory_gb(self) -> float | None:
        """
        Get the largest job memory that the server of the job accepts, which is the fraction of its node memory that
        a job may request. A server that does not define its node memory has ``DEFAULT_SERVER_NODE_MEMORY_GB``.

        Returns:
            float | None: The memory in GB, or ``None`` if the context has no server or the server is unknown.
        """
        server = self.context.server
        if server is None or server not in servers:
            return None
        return self.node_memory_gb * default_job_settings.get('job_max_server_node_memory_allocation', 0.95)

    def lower_memory(self, min_memory_gb: float = 0) -> bool:
        """
        Lower the job memory after a failure that reports that the requested memory is too high, once per
        troubleshooting history. The new memory is ``JOB_MEMORY_PER_USED_MEMORY`` times the memory the report says
        was used, if that lowers the job memory, and half the job memory otherwise, but not less than
        ``min_memory_gb``. It has to be lower than the job memory and stay above the used memory.

        Args:
            min_memory_gb (float, optional): The least job memory in GB the ESS can run with.

        Returns:
            bool: Whether the memory was lowered.
        """
        context = self.context
        match = USED_MEMORY_PATTERN.search(context.job_status['error'])
        used = float(match.group(1)) if match is not None else None
        memory = context.memory_gb / 2
        if used is not None and JOB_MEMORY_PER_USED_MEMORY * used < context.memory_gb:
            memory = JOB_MEMORY_PER_USED_MEMORY * used
        memory = max(memory, min_memory_gb)
        if MEMORY_LOWERED_MARKER in self.ess_trsh_methods or memory >= context.memory_gb \
                or (used is not None and memory <= used):
            logger.error(f'Not lowering the {context.memory_gb} GB of memory of the {context.job_type} job of '
                         f'{context.label} again or further, although it was reported as too high.')
            return False
        self.ess_trsh_methods.append(MEMORY_LOWERED_MARKER)
        self.memory = memory
        logger.info(f'Troubleshooting {context.job_type} job in {context.software} for {context.label} '
                    f'using memory: {memory:.2f} GB instead of {context.memory_gb} GB')
        return True

    def refuse_finished_job(self) -> bool:
        """
        Refuse a job that finished without an error, whichever the ESS. The job did not fail in the ESS (a check of
        its results rejected it, e.g., the negative frequency of a stable species), so a remedy of the ESS does not
        address why, and the job is neither resubmitted nor recorded as an error here.

        Returns:
            bool: Whether the job was refused.
        """
        job_status = self.context.job_status
        if job_status.get('status') != 'done' or job_status['keywords']:
            return False
        logger.warning(f'The {self.context.job_type} job of {self.context.label} finished normally in '
                       f'{self.context.software} with no error, so no {self.context.software} remedy applies to it. '
                       f'Not resubmitting the job.')
        self.couldnt_trsh = True
        return True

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
        trsh_keyword = self.remedies.as_trsh_keyword() if self.remedies is not None else ''
        return TrshResult(output_errors=self.output_errors,
                          ess_trsh_methods=self.ess_trsh_methods,
                          remove_checkfile=self.remove_checkfile,
                          level_of_theory=self.level_of_theory,
                          software=self.context.software,
                          job_type=self.context.job_type,
                          fine=self.context.fine,
                          trsh_keyword=trsh_keyword,
                          memory=self.memory,
                          shift='',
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
