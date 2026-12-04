"""
A stand-in for ``sella.Sella`` that runs one single point instead of a saddle-point search.

``run`` writes a two-line log in Sella's format, so ARC's Sella runner parses its energy as usual.
"""


class Sella:
    """A single-point stand-in for the Sella optimizer."""

    def __init__(self, atoms, logfile=None, trajectory=None, **kwargs):
        """
        Args:
            atoms (ase.Atoms): The atoms, with a calculator attached.
            logfile (str, optional): The path of the log to write.
            trajectory (str, optional): Accepted and ignored.
            **kwargs: Accepted and ignored.
        """
        self.atoms = atoms
        self.logfile = logfile

    def run(self, fmax=0.05, steps=None):
        """
        Compute one single point and write it to the log.

        Args:
            fmax (float, optional): Accepted and ignored.
            steps (int, optional): Accepted and ignored.

        Returns:
            bool: ``True``.
        """
        energy = self.atoms.get_potential_energy()
        if self.logfile:
            with open(self.logfile, 'w') as f:
                f.write('     Step     Time          Energy         fmax         cmax       rtrust          rho\n')
                f.write(f'Sella   0 00:00:00 {energy:15.6f}       0.0000       0.0000       0.1000       1.0000\n')
        return True
