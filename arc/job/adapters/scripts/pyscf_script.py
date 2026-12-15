#!/usr/bin/env python3
# encoding: utf-8

"""
A standalone script to run PySCF electronic-structure jobs (sp, opt, freq, optfreq).

Executed inside the dedicated ``pyscf_env`` conda environment (isolated from ARC's env).
Reads an ``input.yml`` in ARC's internal format and writes an ``output.yml`` in the
in-core ESS schema (``SCHEMA_VERSION``) that ARC's ``YAMLParser`` re-parses, together with
PySCF's own log, ``pyscf.log``, in the same directory.

The log is written at PySCF's ``INFO`` verbosity: the system and version banner and the
``[INPUT]`` summary of the molecule (PySCF's input summary without the copy of this script it
would otherwise start with), the SCF settings and grids, every SCF iteration and its
convergence, the nuclear gradients and the geomeTRIC optimization steps, the latter without
ANSI colour codes. Orbital energies and MO coefficients, which PySCF prints from ``DEBUG`` on,
are left out. The SCFs of the displaced geometries of a numerical Hessian are logged at
``WARN`` only, each summarized on one line, so the log does not grow with every gradient they
need. The log is written for a failed job too, and ends with the traceback when the job raised.

``output.yml`` states the PySCF version, the device the SCF ran on, the raw total energy in
Hartree, whether the SCF the energy came from converged and in how many cycles, the
functional, basis set and grid levels used, and the name of the log. An optimization also
states whether it converged. A job whose SCF, optimization, or CPU SCF for an analytic Hessian
did not converge is recorded as failed, with the reason in ``error``.

Level of theory is taken from the input (ARC routes wb97m-v/def2-tzvp here). Closed-shell
species use RKS with an analytic Hessian for frequencies; open-shell species use UKS with a
numerical Hessian (central finite difference of analytic gradients), because PySCF has no
analytic Hessian for NLC (VV10) functionals in the unrestricted case.

Setting ``device: gpu`` runs the SCF, the gradients and the geometry optimization on an NVIDIA
GPU through gpu4pyscf. Closed-shell analytic Hessians always fall back to the CPU, since
gpu4pyscf's Hessian is currently broken (it is not NLC-specific: plain hybrids fail too).
Open-shell numerical Hessians stay on the GPU, as they only need SCF energies and gradients.
"""

import argparse
import contextlib
import logging
import os
import re
import sys
import tempfile
import traceback

import numpy as np
import yaml

from pyscf import __version__ as PYSCF_VERSION, dft, gto, lib
from pyscf.hessian import thermo
from pyscf.lib import logger

try:
    from gpu4pyscf import dft as gpu_dft
except ImportError:
    gpu_dft = None

# Physical constants (CODATA 2018), hard-coded so this script needs no ARC imports.
HARTREE2KJMOL = 2625.4996394798254
BOHR2ANG = 0.52917721090380
CM2KJMOL = 0.0119626565  # kJ/mol per cm^-1 (= h*c*N_A*100/1000)

# Numerical Hessian finite-difference step (Angstrom), used for open-shell (UKS) freqs.
NUM_HESS_DISP_ANG = 0.005

# XC grid level for a "fine" job: the closest PySCF match to Gaussian's UltraFine grid.
FINE_GRIDS_LEVEL = 4

SCHEMA_VERSION = 2

LOG_FILE_NAME = 'pyscf.log'
LOG_VERBOSITY = logger.INFO
DISPLACED_GEOMETRY_VERBOSITY = logger.WARN

DEFAULT_OPT_MAX_STEPS = 250

ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;]*m')
GEOMETRIC_LOG_INI = """[loggers]
keys=root

[handlers]
keys=null

[formatters]
keys=

[logger_root]
level=INFO
handlers=null

[handler_null]
class=NullHandler
args=()
"""


class JobFailure(Exception):
    """
    A job that ran but whose result is not usable, such as an SCF or an optimization that did not
    converge. The message is the ``error`` that ``output.yml`` records.
    """


class AnsiStrippingStreamHandler(logging.StreamHandler):
    """
    A logging handler that writes each record to a stream without its ANSI colour codes, and,
    like geomeTRIC's own handler, without adding a line terminator.
    """
    terminator = ''

    def format(self, record):
        """
        Format a record and remove its ANSI escape sequences.

        Args:
            record (logging.LogRecord): The record.

        Returns:
            str: The formatted message without ANSI escape sequences.
        """
        return ANSI_ESCAPE.sub('', super().format(record))


def read_yaml_file(path):
    """
    Read a YAML file.

    Args:
        path (str): The file path.

    Returns:
        The parsed content.
    """
    with open(path, 'r') as f:
        return yaml.load(stream=f, Loader=yaml.FullLoader)


def save_yaml_file(path, content):
    """
    Save a dictionary as a YAML file.

    Args:
        path (str): The file path.
        content (dict): The content to dump.
    """
    with open(path, 'w') as f:
        f.write(yaml.dump(data=content, default_flow_style=False))


def to_numpy(array):
    """
    Return a NumPy view of an array that may live on the GPU.

    Args:
        array: A NumPy or CuPy array.

    Returns:
        np.ndarray: The array as a NumPy array.
    """
    return np.asarray(array.get() if hasattr(array, 'get') else array)


def normalize_basis(basis):
    """
    Normalize an ARC basis-set string to a name PySCF recognizes.

    ARC stores def2 basis sets without a hyphen (e.g. ``def2tzvp``) while PySCF expects
    ``def2-tzvp``. Unknown names are passed through lower-cased.

    Args:
        basis (str): The ARC basis-set string.

    Returns:
        str: A PySCF-compatible basis-set string.
    """
    if not basis:
        return 'def2-tzvp'
    b = basis.lower().strip()
    mapping = {'def2svp': 'def2-svp', 'def2svpd': 'def2-svpd',
               'def2tzvp': 'def2-tzvp', 'def2tzvpp': 'def2-tzvpp', 'def2tzvpd': 'def2-tzvpd',
               'def2qzvp': 'def2-qzvp', 'def2qzvpp': 'def2-qzvpp'}
    return mapping.get(b, b)


def build_mol(xyz, charge, multiplicity, basis, memory_mb=None, stdout=None, verbose=logger.QUIET):
    """
    Build a PySCF ``Mole`` from an ARC xyz dictionary.

    Every mean-field object, gradient and copy made from the molecule writes its log to the
    molecule's ``stdout`` at the molecule's ``verbose`` level.

    Args:
        xyz (dict): ARC xyz dict with ``symbols`` and ``coords`` (Angstrom).
        charge (int): The net molecular charge.
        multiplicity (int): The spin multiplicity (2S+1).
        basis (str): The basis-set name.
        memory_mb (int, optional): Max memory in MB.
        stdout (file, optional): The open stream PySCF logs to, standard output if not given.
        verbose (int, optional): PySCF's verbosity level, ``QUIET`` if not given.

    Returns:
        gto.Mole: The built molecule.
    """
    atoms = [[sym, tuple(coord)] for sym, coord in zip(xyz['symbols'], xyz['coords'])]
    mol = gto.Mole()
    mol.atom = atoms
    mol.unit = 'Angstrom'
    mol.charge = int(charge)
    mol.spin = int(multiplicity) - 1  # number of unpaired electrons (2S)
    mol.basis = normalize_basis(basis)
    if memory_mb:
        mol.max_memory = float(memory_mb)
    if stdout is not None:
        mol.stdout = stdout
    mol.verbose = int(verbose)
    mol.build(dump_input=False)
    if mol.verbose > logger.NOTE:
        write_input_summary(mol)
    return mol


def write_input_summary(mol):
    """
    Write PySCF's input summary to the molecule's log: the system and version banner, the
    ``[INPUT]`` block and the basis summary of ``Mole.dump_input``, without the copy of the
    running script that ``Mole.dump_input`` writes first whenever ``__main__`` has a ``__file__``.
    ``__main__.__file__`` is hidden while the summary is written and restored afterwards.

    Args:
        mol (gto.Mole): A built molecule.
    """
    main = sys.modules.get('__main__')
    script = main.__dict__.pop('__file__', None) if main is not None else None
    try:
        mol.dump_input()
    finally:
        if script is not None:
            main.__file__ = script


def resolve_device(settings=None):
    """
    Determine the device the SCF runs on.

    Args:
        settings (dict, optional): The job settings, whose ``device`` requests ``gpu`` (or ``cuda``) or ``cpu``.

    Returns:
        str: ``'gpu'`` when the GPU is requested and gpu4pyscf is importable, ``'cpu'`` otherwise.
    """
    requested = str((settings or dict()).get('device', 'cpu')).lower()
    return 'gpu' if requested in ('gpu', 'cuda') and gpu_dft is not None else 'cpu'


def make_mf(mol, xc, multiplicity, settings=None):
    """
    Construct a DFT mean-field object (RKS for closed-shell, UKS for open-shell).

    Numerical knobs (integration-grid levels, SCF convergence) default to PySCF's own defaults
    and are only overridden when explicitly requested, so results stay reproducible.

    A ``fine`` job raises the XC grid to level 4, the closest PySCF analogue of the
    ``integral=(grid=ultrafine)`` grid ARC's Gaussian adapter requests for fine jobs:
    level 4 is (90, 590) radial x angular points for a second-row atom vs. Gaussian
    UltraFine's (99, 590), while PySCF's own default level 3 is (75, 302), matching
    Gaussian's plain FineGrid. Level 5 would overshoot UltraFine by ~1.5x in grid points.
    The NLC (VV10) grid is left at PySCF's default level 3, since the nonlocal correlation
    kernel is smooth and conventionally integrated on a coarser grid than the XC term.

    The object runs on the device ``resolve_device`` names and logs at the molecule's verbosity.

    Args:
        mol (gto.Mole): The molecule.
        xc (str): The exchange-correlation functional.
        multiplicity (int): The spin multiplicity.
        settings (dict, optional): Optional numerical settings (``fine``, ``grids_level``,
                                   ``nlcgrids_level``, ``conv_tol``, ``max_cycle``).

    Returns:
        The configured PySCF mean-field object.
    """
    settings = settings or dict()
    module = gpu_dft if resolve_device(settings) == 'gpu' else dft
    mf = module.UKS(mol) if int(multiplicity) > 1 else module.RKS(mol)
    mf.xc = xc.lower()
    fine = bool(settings.get('fine', False))
    grids_level = settings.get('grids_level', FINE_GRIDS_LEVEL if fine else None)
    nlcgrids_level = settings.get('nlcgrids_level')
    if grids_level is not None:
        mf.grids.level = int(grids_level)
    if nlcgrids_level is not None and mf.do_nlc():
        mf.nlcgrids.level = int(nlcgrids_level)
    if settings.get('conv_tol') is not None:
        mf.conv_tol = float(settings['conv_tol'])
    if settings.get('max_cycle') is not None:
        mf.max_cycle = int(settings['max_cycle'])
    return mf


def describe_mean_field(mf):
    """
    Describe the state of a mean-field object after its SCF ran.

    ``scf_cycles`` is the number of SCF iterations PySCF records in ``mf.cycles``, and ``None``
    where it records none. ``nlcgrids_level`` is ``None`` for a functional without nonlocal
    correlation.

    Args:
        mf: A mean-field object whose ``kernel`` ran.

    Returns:
        dict: Keys ``e_tot_hartree``, ``scf_converged``, ``scf_cycles``, ``xc``, ``basis``,
              ``grids_level`` and ``nlcgrids_level``.
    """
    cycles = getattr(mf, 'cycles', None)
    basis = mf.mol.basis
    return {'e_tot_hartree': float(mf.e_tot),
            'scf_converged': bool(mf.converged),
            'scf_cycles': int(cycles) if isinstance(cycles, (int, np.integer)) and cycles > 0 else None,
            'xc': str(mf.xc),
            'basis': basis if isinstance(basis, str) else str(basis),
            'grids_level': int(mf.grids.level),
            'nlcgrids_level': int(mf.nlcgrids.level) if mf.do_nlc() else None}


def mol_to_xyz_dict(mol, xyz_in):
    """
    Convert an optimized ``Mole`` geometry to an ARC xyz dict, preserving isotopes.

    Args:
        mol (gto.Mole): The molecule (geometry in Bohr internally).
        xyz_in (dict): The input ARC xyz dict (for symbols and isotopes).

    Returns:
        dict: An ARC xyz dict with Angstrom coordinates.
    """
    coords = mol.atom_coords(unit='ANG')
    symbols = tuple(xyz_in['symbols'])
    isotopes = tuple(xyz_in.get('isotopes')) if xyz_in.get('isotopes') else tuple([None] * len(symbols))
    return {'symbols': symbols,
            'isotopes': isotopes,
            'coords': tuple(tuple(float(x) for x in row) for row in coords)}


def get_dipole_debye(mf):
    """
    Compute the dipole-moment magnitude in Debye.

    Args:
        mf: A converged mean-field object.

    Returns:
        float: The dipole magnitude in Debye.
    """
    dip = to_numpy(mf.dip_moment(unit='Debye', verbose=0))
    return float(np.linalg.norm(np.asarray(dip, dtype=float)))


def write_geometric_constraints(constraints, path):
    """
    Write ARC internal-coordinate constraints to a geomeTRIC ``$set`` constraints file.

    ARC constraints are (indices, value) tuples with 1-indexed atoms; a 2/3/4-atom index list
    denotes a bond (Angstrom) / angle (degrees) / dihedral (degrees). geomeTRIC atom indices
    are 1-indexed, matching ARC.

    Args:
        constraints (list): The ARC constraints.
        path (str): The output constraints-file path.

    Returns:
        str: The constraints-file path.
    """
    lines = ['$set']
    for indices, value in constraints:
        atoms = ' '.join(str(int(i)) for i in indices)
        kind = {2: 'distance', 3: 'angle', 4: 'dihedral'}[len(indices)]
        lines.append(f'{kind} {atoms} {float(value)}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return path


@contextlib.contextmanager
def geometric_log(stream, work_dir):
    """
    Send geomeTRIC's log to ``stream`` for the duration of the context.

    geomeTRIC configures Python logging from an ini file at the start of each optimization. The
    ini file this context writes in ``work_dir`` gives the root logger a null handler only, and
    geomeTRIC's records reach ``stream`` through an ``AnsiStrippingStreamHandler`` on the
    ``geometric`` logger. The handler and the ini file are removed on exit.

    Args:
        stream (file): The open log stream, or ``None`` to leave geomeTRIC's own logging in place.
        work_dir (str): The directory the ini file is written to.

    Yields:
        str: The path of the ini file to pass to geomeTRIC as ``logIni``, ``None`` if ``stream`` is ``None``.
    """
    if stream is None:
        yield None
        return
    handler = AnsiStrippingStreamHandler(stream)
    geometric_logger = logging.getLogger('geometric')
    descriptor, ini_path = tempfile.mkstemp(prefix='geometric_log_', suffix='.ini', dir=work_dir)
    with os.fdopen(descriptor, 'w') as f:
        f.write(GEOMETRIC_LOG_INI)
    geometric_logger.addHandler(handler)
    try:
        yield ini_path
    finally:
        geometric_logger.removeHandler(handler)
        os.remove(ini_path)


def run_opt(mf, xyz_in, multiplicity, is_ts=False, constraints=None, work_dir='.', settings=None,
            log_stream=None):
    """
    Run a geomeTRIC geometry optimization and rerun the SCF at its last geometry.

    Transition-state searches use tightened trust radii, which are more robust for saddle-point
    optimization than geomeTRIC's minimization defaults. The optimization stops after
    ``settings['maxsteps']`` steps (``DEFAULT_OPT_MAX_STEPS`` if not given). geomeTRIC's log goes
    to ``log_stream`` (see ``geometric_log``).

    Args:
        mf: The starting mean-field object.
        xyz_in (dict): The input ARC xyz dict.
        multiplicity (int): The spin multiplicity.
        is_ts (bool): Whether to search for a first-order saddle point (TS).
        constraints (list, optional): ARC internal-coordinate constraints.
        work_dir (str): Directory for the geomeTRIC constraints file.
        settings (dict, optional): Numerical settings forwarded to the mean-field builder.
        log_stream (file, optional): The open log stream for geomeTRIC's log.

    Returns:
        tuple: ``(mf_opt, opt_xyz_dict, opt_converged)``: the mean-field whose SCF ran at the last
               geometry, converged or not, that geometry, and whether the optimization converged.
    """
    settings = settings or dict()
    params = {}
    if is_ts:
        params.update({'transition': True, 'trust': 0.02, 'tmax': 0.06})
    if constraints:
        params['constraints'] = write_geometric_constraints(
            constraints, os.path.join(work_dir, 'constraints.txt'))
    from pyscf.geomopt.geometric_solver import kernel as geometric_kernel
    with geometric_log(log_stream, work_dir) as log_ini:
        if log_ini is not None:
            params['logIni'] = log_ini
        opt_converged, mol_eq = geometric_kernel(mf, maxsteps=opt_max_steps(settings), **params)
    mf_opt = make_mf(mol_eq, mf.xc, multiplicity, settings=settings)
    mf_opt.kernel()
    return mf_opt, mol_to_xyz_dict(mol_eq, xyz_in), bool(opt_converged)


def opt_max_steps(settings=None):
    """
    The maximal number of geometry optimization steps.

    Args:
        settings (dict, optional): The job settings, whose ``maxsteps`` overrides ``DEFAULT_OPT_MAX_STEPS``.

    Returns:
        int: The maximal number of steps.
    """
    return int((settings or dict()).get('maxsteps', DEFAULT_OPT_MAX_STEPS))


def numerical_hessian(mf, disp_ang=NUM_HESS_DISP_ANG, settings=None):
    """
    Compute a numerical Hessian by central finite difference of analytic nuclear gradients.

    Used for open-shell (UKS) NLC functionals, for which PySCF has no analytic Hessian.

    The SCF and gradient of each displaced geometry log at ``DISPLACED_GEOMETRY_VERBOSITY``,
    and each displacement is summarized on one ``INFO`` line of the molecule's log.

    Args:
        mf: A converged mean-field object.
        disp_ang (float): The displacement step in Angstrom.
        settings (dict, optional): Numerical settings forwarded to the mean-field builder.

    Returns:
        np.ndarray: The Hessian, shape (natm, natm, 3, 3), in Hartree/Bohr^2.
    """
    settings = settings or dict()
    mol = mf.mol
    natm = mol.natm
    coords0 = mol.atom_coords()  # Bohr
    d = disp_ang / BOHR2ANG
    hess = np.zeros((natm, natm, 3, 3))
    for a in range(natm):
        for x in range(3):
            grads = {}
            for sign in (1, -1):
                c = coords0.copy()
                c[a, x] += sign * d
                m = mol.copy()
                m.verbose = min(mol.verbose, DISPLACED_GEOMETRY_VERBOSITY)
                m.unit = 'Bohr'
                m.set_geom_(c, unit='Bohr')
                m.build(False, False)
                mf_d = make_mf(m, mf.xc, mol.spin + 1, settings=settings)
                mf_d.kernel()
                grads[sign] = to_numpy(mf_d.nuc_grad_method().kernel())
                logger.info(mol, 'Numerical Hessian: atom %d axis %s displaced by %+.4f Angstrom, '
                                 'E = %.12f Eh, SCF converged = %s, cycles = %s',
                            a + 1, 'xyz'[x], sign * disp_ang, float(mf_d.e_tot), bool(mf_d.converged),
                            getattr(mf_d, 'cycles', None))
            hess[a, :, x, :] = (grads[1] - grads[-1]) / (2 * d)
    return 0.5 * (hess + hess.transpose(1, 0, 3, 2))


def run_freq(mf, multiplicity, settings=None):
    """
    Compute harmonic frequencies, normal modes, and ZPE at the current geometry.

    Closed-shell species use the analytic Hessian; open-shell species use a numerical Hessian.
    Imaginary frequencies are returned as negative reals (ARC convention).

    The analytic Hessian always runs on the CPU: gpu4pyscf's Hessian raises an assertion error
    for both NLC functionals and plain hybrids. It is built from ``mf`` itself when ``mf`` ran on
    the CPU, and from an SCF rerun on the CPU otherwise, which must converge. The numerical
    Hessian only needs SCF energies and gradients, so it stays on whichever device was requested.

    Args:
        mf: A converged mean-field object.
        multiplicity (int): The spin multiplicity.
        settings (dict, optional): Numerical settings forwarded to the mean-field builder.

    The normal modes are Cartesian displacements rescaled to a unit Euclidean norm, Gaussian's
    convention and the one ARC's YAML parser expects of a file stamped with schema version
    ``SCHEMA_VERSION``. A species with no vibrational modes yields an empty list.

    Raises:
        JobFailure: If the SCF rerun on the CPU for the analytic Hessian did not converge.

    Returns:
        dict: Keys ``freqs`` (cm^-1), ``modes``, ``zpe`` (kJ/mol), and ``hessian_device``, the
              device the Hessian was computed on.
    """
    settings = settings or dict()
    if int(multiplicity) > 1:
        hess = numerical_hessian(mf, settings=settings)
        hessian_device = resolve_device(settings)
    else:
        hessian_device = 'cpu'
        mf_cpu = mf
        if resolve_device(settings) != 'cpu':
            mf_cpu = make_mf(mf.mol, mf.xc, multiplicity, settings=dict(settings, device='cpu'))
            mf_cpu.kernel()
            if not mf_cpu.converged:
                raise JobFailure('SCF on the CPU for the analytic Hessian did not converge')
        hess = mf_cpu.Hessian().kernel()
    hess = to_numpy(hess)
    results = thermo.harmonic_analysis(mf.mol, hess)
    raw = np.asarray(results['freq_wavenumber'], dtype=complex)
    freqs = [float(f.real) if abs(f.imag) < 1e-6 else -float(abs(f.imag)) for f in raw]
    modes = np.asarray(results['norm_mode'], dtype=float)
    if modes.size:
        mode_norms = np.linalg.norm(modes.reshape(modes.shape[0], -1), axis=1)[:, None, None]
        modes = np.divide(modes, mode_norms, out=np.zeros_like(modes), where=mode_norms > 0).tolist()
    else:
        modes = list()
    zpe = 0.5 * sum(f for f in freqs if f > 0) * CM2KJMOL
    return {'freqs': freqs, 'modes': modes, 'zpe': float(zpe), 'hessian_device': hessian_device}


def initial_output():
    """
    Start the output dictionary with the fields every job writes, the failed ones included.

    Returns:
        dict: The schema version, the adapter, ``success`` and ``error``, the PySCF version,
              and the name of the PySCF log relative to the job directory.
    """
    return {'schema_version': SCHEMA_VERSION, 'adapter': 'pyscf', 'success': True, 'error': None,
            'pyscf_version': str(PYSCF_VERSION), 'log_file': LOG_FILE_NAME}


def run_job(input_dict, work_dir, log_stream=None, output=None):
    """
    Run the requested PySCF job and assemble the output dictionary.

    ``output`` is filled in place, so a caller that catches an exception keeps every field gathered
    before it. The device is recorded before the first SCF, and the state of the SCF the reported
    energy comes from (``describe_mean_field``) is recorded whether or not it converged. A job whose
    first SCF, optimization, SCF at the optimized geometry, or CPU SCF for an analytic Hessian did
    not converge is returned with ``success`` false and the reason in ``error``.

    Args:
        input_dict (dict): The parsed ``input.yml`` content.
        work_dir (str): The working directory (for scratch files).
        log_stream (file, optional): The open stream PySCF logs to at ``LOG_VERBOSITY``. PySCF is
                                     silent if it is not given.
        output (dict, optional): The output dictionary to fill, a new ``initial_output()`` if not given.

    Returns:
        dict: The output dictionary, stamped with ``SCHEMA_VERSION``.
    """
    output = initial_output() if output is None else output
    try:
        run_job_steps(input_dict, work_dir, log_stream, output)
    except JobFailure as failure:
        output['success'] = False
        output['error'] = str(failure)
    return output


def run_job_steps(input_dict, work_dir, log_stream, output):
    """
    Run the steps of a PySCF job, recording their results in ``output`` as they are reached.

    Args:
        input_dict (dict): The parsed ``input.yml`` content.
        work_dir (str): The working directory (for scratch files).
        log_stream (file): The open stream PySCF logs to, or ``None``.
        output (dict): The output dictionary to fill.

    Raises:
        JobFailure: If an SCF or the optimization did not converge.
    """
    job_type = input_dict.get('job_type')
    xyz = input_dict.get('xyz')
    charge = input_dict.get('charge', 0)
    multiplicity = input_dict.get('multiplicity', 1)
    is_ts = input_dict.get('is_ts', False)
    constraints = input_dict.get('constraints') or list()
    settings = input_dict.get('settings') or dict()
    xc = settings.get('method', 'wb97m-v')
    basis = settings.get('basis', 'def2-tzvp')
    memory_mb = settings.get('memory_mb')

    device = resolve_device(settings)
    output['device'] = device

    if settings.get('cpu_cores'):
        lib.num_threads(int(settings['cpu_cores']))

    mol = build_mol(xyz, charge, multiplicity, basis, memory_mb=memory_mb, stdout=log_stream,
                    verbose=LOG_VERBOSITY if log_stream is not None else logger.QUIET)
    if device == 'cpu' and str(settings.get('device', 'cpu')).lower() in ('gpu', 'cuda'):
        logger.warn(mol, 'Requested device "gpu" but gpu4pyscf is not installed; falling back to the CPU.')
    mf = make_mf(mol, xc, multiplicity, settings=settings)
    mf.kernel()
    output.update(describe_mean_field(mf))
    if not mf.converged:
        output['xyz'] = mol_to_xyz_dict(mol, xyz)
        raise JobFailure('SCF did not converge')

    do_opt = job_type in ('opt', 'conf_opt', 'optfreq')
    do_freq = job_type in ('freq', 'optfreq')

    if do_opt:
        mf, opt_xyz, opt_converged = run_opt(mf, xyz, multiplicity, is_ts=is_ts, constraints=constraints,
                                             work_dir=work_dir, settings=settings, log_stream=log_stream)
        output['opt_xyz'] = opt_xyz
        output['opt_converged'] = opt_converged
        output.update(describe_mean_field(mf))
        if not opt_converged:
            raise JobFailure(f'Geometry optimization did not converge in {opt_max_steps(settings)} steps')
        if not mf.converged:
            raise JobFailure('SCF did not converge at the optimized geometry')
    else:
        output['xyz'] = mol_to_xyz_dict(mol, xyz)

    output['sp'] = float(mf.e_tot) * HARTREE2KJMOL
    output['dipole'] = get_dipole_debye(mf)

    if do_freq:
        output.update(run_freq(mf, multiplicity, settings=settings))


def main():
    """
    Parse the input path, run the job, and write ``output.yml`` and the PySCF log (always, even on failure).

    A job that raised is recorded as failed, with the exception in ``error``, the fields gathered
    before it, and its traceback at the end of the log.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--yml_path', type=str, default='input.yml')
    args = parser.parse_args()

    input_path = os.path.abspath(args.yml_path)
    if os.path.isdir(input_path):
        input_path = os.path.join(input_path, 'input.yml')
    work_dir = os.path.dirname(input_path)

    output = initial_output()
    with open(os.path.join(work_dir, LOG_FILE_NAME), 'w', encoding='utf-8') as log_stream:
        try:
            input_dict = read_yaml_file(input_path)
            run_job(input_dict, work_dir, log_stream=log_stream, output=output)
        except Exception as exc:
            output['success'] = False
            output['error'] = f'{type(exc).__name__}: {exc}'
            log_stream.write(traceback.format_exc())

    save_yaml_file(os.path.join(work_dir, 'output.yml'), output)


if __name__ == '__main__':
    main()
