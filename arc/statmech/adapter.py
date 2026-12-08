"""
A module for the abstract StatmechAdapter class
"""

import re
from abc import ABC, abstractmethod
from enum import Enum


THERMO_NOT_COMPUTED_MESSAGE = 'Error: thermo was not computed; '
THERMO_NOT_COMPUTED_PATTERN = re.compile(re.escape(THERMO_NOT_COMPUTED_MESSAGE)
                                         + r'(?:\S+ reported: (?:(?!; ).)*; )?')


def clear_thermo_not_computed(output_dict: dict,
                              label: str,
                              ) -> None:
    """
    Remove every thermo-not-computed message from a species' ``errors`` entry in the output dictionary.

    Other messages in the entry are kept, and a label missing from ``output_dict`` is ignored.

    Args:
        output_dict (dict): Keys are labels, values are the species output dictionaries the Scheduler keeps.
        label (str): The species label.
    """
    entry = output_dict.get(label)
    if entry is None or not entry.get('errors'):
        return
    entry['errors'] = THERMO_NOT_COMPUTED_PATTERN.sub('', entry['errors'])


def record_thermo_not_computed(output_dict: dict,
                               label: str,
                               reported_by: str = '',
                               reported_line: str = '',
                               ) -> None:
    """
    Record in a species' ``errors`` entry of the output dictionary that its requested thermo was not computed.

    Any thermo-not-computed message already in the entry is replaced. The message is
    ``THERMO_NOT_COMPUTED_MESSAGE``, followed by ``'<reported_by> reported: <reported_line>; '`` when both are
    given, with each ``'; '`` inside ``reported_line`` written as ``', '``. The ``convergence`` entry is left
    unchanged, and a label missing from ``output_dict`` is ignored.

    Args:
        output_dict (dict): Keys are labels, values are the species output dictionaries the Scheduler keeps.
        label (str): The species label.
        reported_by (str, optional): The software that reported ``reported_line``, a single word.
        reported_line (str, optional): An error line the software reported during the run.
    """
    entry = output_dict.get(label)
    if entry is None:
        return
    clear_thermo_not_computed(output_dict=output_dict, label=label)
    message = THERMO_NOT_COMPUTED_MESSAGE
    if reported_by and reported_line:
        message += f"{reported_by} reported: {reported_line.replace('; ', ', ')}; "
    entry['errors'] = (entry.get('errors') or '') + message


class StatmechEnum(str, Enum):
    """
    The supported statmech software adapters.
    The available adapters are a finite set.
    """
    arkane = 'arkane'
    # mesmer = 'mesmer'
    # mess = 'mess'


class StatmechAdapter(ABC):
    """
    An abstract class for statmech adapters.
    """

    @abstractmethod
    def compute_thermo(self,
                       e0_only: bool = False,
                       skip_rotors: bool = False,
                       ) -> None:
        """
        Generate thermodynamic data for a species.

        Args:
            e0_only (bool, optional): Whether to only run statmech (w/o thermo) to compute E0.
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
        """
        pass

    @abstractmethod
    def compute_high_p_rate_coefficient(self,
                                        skip_rotors: bool = False,
                                        estimate_dh_rxn: bool = False,
                                        require_ts_convergence: bool = True,
                                        verbose: bool = True,
                                        ) -> None:
        """
        Generate a high pressure rate coefficient for a reaction.
        Populates the reaction.kinetics attribute.

        Args:
            skip_rotors (bool, optional): Whether to skip internal rotor consideration. Default: ``False``.
            estimate_dh_rxn (bool, optional): Whether to estimate DH reaction instead of computing it. Default: ``False``.
                                              Useful for checking that the reaction could in principle be computed even
                                              when thermodynamic properties of reactants and products were still not computed.
            require_ts_convergence (bool, optional): Whether to attempt computing a rate only for converged TS species.
            verbose (bool, optional): Whether to log messages. Default: ``True``.
        """
        pass
