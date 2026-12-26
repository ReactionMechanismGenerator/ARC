"""
Record the total charge and number of unpaired electrons that xtb-python 22.1 hands to libxtb.

Put this folder on ``PYTHONPATH`` in an environment that has real xtb. At start-up it replaces
``xtb.ase.calculator.Calculator`` (the libxtb API class, which ``XTB`` looks up at call time) with
a subclass that writes the ``charge`` and ``uhf`` arguments of each construction to
``xtb_spy_record.json`` in the working directory. Without xtb it does nothing.
"""

import json

try:
    import xtb.ase.calculator as _xtb_ase_calculator
except ImportError:
    _xtb_ase_calculator = None

if _xtb_ase_calculator is not None:
    _ApiCalculator = _xtb_ase_calculator.Calculator

    class SpyCalculator(_ApiCalculator):
        """The libxtb API calculator, recording the totals it is built with."""

        def __init__(self, method, numbers, positions, charge=None, uhf=None, *args, **kwargs):
            """
            Args:
                method: The xtb method.
                numbers: The atomic numbers.
                positions: The positions in Bohr.
                charge (float, optional): The total charge.
                uhf (int, optional): The number of unpaired electrons.
                *args: Passed on.
                **kwargs: Passed on.
            """
            with open('xtb_spy_record.json', 'w') as f:
                json.dump({'charge': float(charge), 'uhf': int(uhf)}, f)
            super().__init__(method, numbers, positions, charge, uhf, *args, **kwargs)

    _xtb_ase_calculator.Calculator = SpyCalculator
