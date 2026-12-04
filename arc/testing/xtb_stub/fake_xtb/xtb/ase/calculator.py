"""
A stand-in for ``xtb.ase.calculator`` of xtb-python 22.1, for tests that run without xtb.

The class name, the constructor signature, ``implemented_properties`` and ``default_parameters``
match xtb-python 22.1. Like the real class, ``XTB`` stores but never reads ``charge=`` or
``uhf=``: xtb-python 22.1 takes the total charge and the number of unpaired electrons only from
the atoms' initial charges and initial magnetic moments. ``calculate`` runs the two read lines of
22.1's ``XTB._create_api_calculator`` verbatim and records the totals to a JSON file
(``xtb_stub_record.json`` in the working directory, or the path in ``$XTB_STUB_RECORD``).
"""

import json
import os

import numpy as np
from ase.calculators import calculator as ase_calc


class XTB(ase_calc.Calculator):
    """A recording stand-in for xtb-python 22.1's ASE calculator."""

    implemented_properties = [
        "energy",
        "forces",
        "charges",
        "dipole",
        "stress",
    ]

    default_parameters = {
        "method": "GFN2-xTB",
        "accuracy": 1.0,
        "max_iterations": 250,
        "electronic_temperature": 300.0,
        "solvent": "None",
        "cache_api": True,
    }

    def __init__(self, atoms=None, **kwargs):
        """
        Construct the stand-in calculator.

        Args:
            atoms (ase.Atoms, optional): The atoms to attach.
            **kwargs: Calculator parameters, stored as the real class stores them.
        """
        ase_calc.Calculator.__init__(self, atoms=atoms, **kwargs)

    def calculate(self, atoms=None, properties=None, system_changes=ase_calc.all_changes):
        """
        Record the totals xtb-python 22.1 would hand to libxtb, and return zero energy and forces.

        Args:
            atoms (ase.Atoms, optional): The atoms.
            properties (list, optional): The requested properties.
            system_changes (list, optional): What changed since the last call.
        """
        if not properties:
            properties = ["energy"]
        ase_calc.Calculator.calculate(self, atoms, properties, system_changes)
        _charge = self.atoms.get_initial_charges().sum()
        _uhf = int(self.atoms.get_initial_magnetic_moments().sum().round())
        ignored = sorted(key for key in ("charge", "uhf") if key in self.parameters)
        record = {"charge": float(_charge), "uhf": _uhf, "ignored_kwargs": ignored}
        with open(os.environ.get("XTB_STUB_RECORD", "xtb_stub_record.json"), "w") as f:
            json.dump(record, f)
        charges = np.array(self.atoms.get_initial_charges(), dtype=float)
        charges[0] += float(os.environ.get("XTB_STUB_CHARGE_SHIFT", 0.0))
        self.results["energy"] = 0.0
        self.results["free_energy"] = 0.0
        self.results["forces"] = np.zeros((len(self.atoms), 3))
        self.results["dipole"] = np.zeros(3)
        self.results["charges"] = charges
