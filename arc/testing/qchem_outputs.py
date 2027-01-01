#!/usr/bin/env python3
# encoding: utf-8

"""
Q-Chem outputs made for the unit tests from the real outputs under ``ARC_TESTING_PATH``: outputs cut where a node
fault, a kill or a crash could have cut them, and the output of a ``pes_scan`` job written as the output of a chain of
constrained ``opt`` jobs.
"""

import os

from arc.common import ARC_TESTING_PATH


def qchem_irc_truncations(path: str) -> dict[str, list[str]]:
    """
    Cut a real Q-Chem IRC output (two jobs, ``freq`` and ``rpath``) where a node fault, a kill or a crash could have
    cut it.

    Args:
        path (str): The path to the complete output.

    Returns:
        dict[str, list[str]]: The lines of each truncation, by where it ends.
    """
    with open(path) as f:
        lines = f.readlines()
    second_job = next(i for i, line in enumerate(lines) if line.startswith('Running Job 2 of 2'))
    starts = [i for i, line in enumerate(lines) if 'Starting direction for rxn path' in line]
    forward = next(i for i, line in enumerate(lines) if 'FORWARD RXN PATH' in line)
    backward = next(i for i, line in enumerate(lines) if 'BACKWARD RXN PATH' in line)
    return {'after the first job': lines[:second_job],
            'at the start of the second job': lines[:second_job + 2],
            'in the first direction': lines[:starts[0] + 400],
            'in the second direction': lines[:starts[1] + 400],
            'before the final printout': lines[:forward - 1],
            'in the first block of the final printout': lines[:forward + 20],
            'in the second block of the final printout': lines[:backward + 20],
            'before the closing banner': lines[:-8]}


QCHEM_CHAIN_SCAN = os.path.join(ARC_TESTING_PATH, 'rotor_scans', 'QChem_butane_chain', 'opt_chain.out')


def qchem_chain_failures(path: str) -> dict[str, list[str]]:
    """
    Cut a real Q-Chem output of a scan that ran as a chain of two constrained ``opt`` jobs where a node fault, a kill
    or a crash could have cut it, and make its first optimization fail without stopping the chain, which Q-Chem
    continues past a failed job.

    Args:
        path (str): The path to the complete output.

    Returns:
        dict[str, list[str]]: The lines of each failure, by where it happened.
    """
    with open(path) as f:
        lines = f.readlines()
    second_job = next(i for i, line in enumerate(lines) if line.startswith('Running Job 2 of 2'))
    converged = [i for i, line in enumerate(lines) if 'OPTIMIZATION CONVERGED' in line]
    table = next(i for i in range(converged[1], len(lines)) if 'Coordinates (Angstroms)' in lines[i])
    return {'after the first job': lines[:second_job],
            'at the start of the second job': lines[:second_job + 2],
            'in the optimization of the second job': lines[:converged[1] - 10],
            'in the converged geometry of the second job': lines[:table + 5],
            'with a first job that did not converge': lines[:converged[0] - 1] + lines[converged[0] + 2:]}


def qchem_scan_as_chain(lines: list[str]) -> list[str]:
    """
    Write the points of the output of a Q-Chem ``pes_scan`` job as the output of a chain of constrained ``opt`` jobs,
    one per point and in its order, each with the scanned torsion at the value of its point, the energy and the
    converged geometry of the point, and the input geometry of the scan as the input of the first job.

    Args:
        lines (list[str]): The lines of the ``pes_scan`` output.

    Returns:
        list[str]: The lines of the chain output.
    """
    start = next(i for i, line in enumerate(lines) if line.strip() == '$molecule')
    end = next(i for i in range(start, len(lines)) if lines[i].strip() == '$end')
    molecule = lines[start + 1:end]
    torsion = next(line.split()[1:5] for line in lines if line.startswith('tors '))
    ends = [i for i, line in enumerate(lines) if line.startswith('PES scan, value:')]
    dashes = '-' * 62
    chain, previous = list(), 0
    for index, point in enumerate(ends):
        tokens = lines[point].split()
        table = max(i for i in range(previous, point) if 'Coordinates (Angstroms)' in lines[i])
        chain += [f'Running Job {index + 1} of {len(ends)} chain.in', f'qchem chain.in_1.{index} /scratch/qchem/ 1',
                  dashes, 'User input:', dashes, '$molecule']
        chain += (molecule if not index else ['read']) + ['$end', '$rem', 'JOBTYPE         opt', '$end', '$opt',
                                                          'CONSTRAINT', f"tors {' '.join(torsion)} {tokens[3]}",
                                                          'ENDCONSTRAINT', '$end', dashes]
        chain += [f' Final energy is   {tokens[5]}', ' **  OPTIMIZATION CONVERGED  **', '']
        chain += lines[table:table + 1 + len(molecule)] + ['']
        chain += [' *  Thank you very much for using Q-Chem.  Have a nice day.  *', '']
        previous = point + 1
    return chain
