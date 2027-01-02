#!/usr/bin/env python3
# encoding: utf-8

"""
This module contains unit tests for the arc.statmech.bac_report module
"""

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from rdkit import Chem
from rdkit.Chem import AllChem

from arc.molecule.molecule import Molecule
from arc.output import EnergyCorrections, write_output_yml
from arc.reaction.reaction import get_stereo_geometry
from arc.species.converter import str_to_xyz
from arc.species.species import ARCSpecies, ThermoData
from arc.statmech import bac_report

LOGGER = 'arc'
UNCERTAINTY_NOTE = 'The uncertainty of a reference is as its source gives it (a 95% confidence interval for ATcT).'
PARAMETERS = {'C-C': -0.008543746007425343, 'C-H': -0.08017305273944866, 'C-O': -0.13764526344273006,
              'C=C': -0.35527223034098027, 'H-O': -0.17273460791217013, 'O-O': -1.5577087944484471}
BONDS = {'R1': {'C-C': 1, 'C-H': 5, 'C-O': 1, 'O-O': 1}, 'P1': {'C-H': 4, 'C=C': 1}, 'P2': {'H-O': 1, 'O-O': 1}}
H298 = {'gaussian': {'R1': (-28.241073825965064, -19.434717662445063),
                     'P1': (51.11629400716011, 53.94454480268009),
                     'P2': (6.076162047898798, 13.3163377497228)},
        'orca': {'R1': (-27.997880176779166, -19.191524013259162),
                 'P1': (51.15794677090981, 53.98619756642981),
                 'P2': (6.125415735298561, 13.365591437122559)}}


def get_isomer_xyz(smiles: str) -> dict:
    """Get a geometry of a stereoisomer from its isomeric SMILES."""
    rd_mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(rd_mol, randomSeed=1)
    return str_to_xyz(Chem.MolToXYZBlock(rd_mol).split('\n', 2)[2])


def get_bac_block(bonds: dict[str, int], parameters: dict[str, float]) -> dict:
    """Get a Petersson BAC as the correction script of ARC gives it. A bond without a parameter has no contribution."""
    components = [{'component_kind': 'bond', 'key': bond, 'multiplicity': count,
                   'parameter_value': parameters.get(bond), 'parameter_unit': 'kcal_mol',
                   'contribution_value': count * parameters[bond] if bond in parameters else None}
                  for bond, count in bonds.items()]
    return {'value': sum(component['contribution_value'] or 0.0 for component in components),
            'value_unit': 'kcal_mol', 'components': components}


def get_record(label: str, h298: float | None, bac_block: dict | None = None, **kwargs) -> dict:
    """Get the needed part of an ``output.yml`` species entry."""
    corrections = list()
    if bac_block is not None:
        corrections.append({'correction_type': 'bond_additivity',
                            'total': {'value': bac_block['value'], 'unit': bac_block['value_unit']}, **kwargs})
    return {'label': label, 'thermo': {'h298_kj_mol': h298} if h298 is not None else None,
            'energy_corrections': corrections}


def get_reference_text(label: str, smiles: str, multiplicity: int, data: dict[str, tuple]) -> str:
    """Get the content of a reference species file. The values of ``data`` are (H298, uncertainty) in kJ/mol."""
    mol = Molecule(smiles=smiles)
    adjlist = '\n'.join(f'  {line}' for line in mol.to_adjacency_list().splitlines() if line[:1].isdigit())
    text = (f'adjacency_list: |\n{adjlist}\ncalculated_data:\n  ? LevelOfTheory(method=\'x\')\n  : thermo_data: '
            f'[not, closed\ncharge: 0\nformula: {mol.get_formula()}\nlabel: {label}\n'
            f'multiplicity: {multiplicity}\nreference_data:\n')
    for source, (h298, uncertainty) in data.items():
        text += f'  {source}:\n    thermo_data:\n      H298:\n        units: kJ/mol\n        value: {h298}\n'
        if uncertainty is not None:
            text += f'        uncertainty: {uncertainty}\n'
    return text


class TestBACReport(unittest.TestCase):
    """
    Contains unit tests for the BAC report
    """

    def setUp(self):
        """
        A method that is run before each unit test in this class
        """
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.path = os.path.join(self.directory, bac_report.BAC_REPORT_FILENAME)
        self.references = os.path.join(self.directory, 'references')
        os.makedirs(self.references)
        patcher = patch('arc.statmech.bac_report.get_rmg_db_subpath', return_value=self.references)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.add_reference('HO2', '[O]O', 2, {'ATcT': (12.21, 0.15)})
        self.add_reference('ethylene', 'C=C', 1, {'ATcT': (52.39, 0.12)})
        self.species = {'R1': ARCSpecies(label='R1', smiles='CCO[O]'),
                        'P1': ARCSpecies(label='P1', smiles='C=C'),
                        'P2': ARCSpecies(label='P2', smiles='[O]O')}

    def add_reference(self, label: str, smiles: str, multiplicity: int, data: dict[str, tuple]) -> None:
        """Write a reference species file."""
        with open(os.path.join(self.references, f'{label}.yml'), 'w') as f:
            f.write(get_reference_text(label, smiles, multiplicity, data))

    def get_reference_of(self, spc: ARCSpecies) -> tuple:
        """Read the references with the formula of a species and look for the one of the species."""
        return bac_report.find_reference(spc, bac_report.read_reference_texts())

    def get_rows(self, table: list[str]) -> dict[str, list[str]]:
        """Get the cells of each row of a table by the label."""
        rows = [[cell.strip() for cell in line.split('  ') if cell.strip()] for line in table[2:]]
        return {row[0]: row[1:] for row in rows}

    def test_h298_without_bac_equals_a_run_without_bac(self):
        """Test a real reaction that was run with and without BAC in two programs"""
        for program, values in H298.items():
            with self.subTest(program=program):
                blocks = {label: get_bac_block(bonds, PARAMETERS) for label, bonds in BONDS.items()}
                for label, (with_bac, without_bac) in values.items():
                    total = bac_report.to_kj_mol(blocks[label]['value'], 'kcal_mol')
                    self.assertAlmostEqual(with_bac - total, without_bac, places=3)
                table, notes = bac_report.get_bac_report(
                    species_dict=self.species,
                    species_records=[get_record(label, values[label][0], blocks[label]) for label in values],
                    species_corrections={label: {'bac': block} for label, block in blocks.items()},
                    bac_type='p')
                rows = self.get_rows(table)
                self.assertEqual(rows['P2'], [f'{values["P2"][0]:.2f}', f'{values["P2"][1]:.2f}', 'O-O, -6.52',
                                              '12.21 +/- 0.15 (ATcT)', 'uncertain'])
                self.assertEqual(rows['P1'], [f'{values["P1"][0]:.2f}', f'{values["P1"][1]:.2f}', 'C=C, -1.49',
                                              '52.39 +/- 0.12 (ATcT)'])
                self.assertEqual(rows['R1'][2:], ['O-O, -6.52', '-', 'uncertain'])
                self.assertEqual(notes, [
                    'R1: uncertain: H298 of a radical with a BAC this large (-8.81) is uncertain, '
                    'both with and without BAC.',
                    'P2: uncertain: H298 of a radical with a BAC this large (-7.24) is uncertain, '
                    'both with and without BAC.',
                    UNCERTAINTY_NOTE])

    def test_no_number_is_invented_without_a_recorded_bac(self):
        """Test the species for which there is no BAC, or for which ARC does not know it"""
        record = get_record('P2', 13.32)
        table, notes = bac_report.get_bac_report(self.species, [record], dict(), None)
        self.assertEqual(self.get_rows(table)['P2'], ['no BAC', '13.32', '-', '12.21 +/- 0.15 (ATcT)'])
        self.assertEqual(notes, [UNCERTAINTY_NOTE])

        record['energy_correction_failures'] = [{'correction_type': 'bond_additivity', 'scope': 'batch',
                                                 'error': 'the script failed'}]
        table, notes = bac_report.get_bac_report(self.species, [record], dict(), 'p')
        self.assertEqual(self.get_rows(table)['P2'][:3], ['not known', 'not known', '-'])
        self.assertEqual(notes[0], 'P2: H298 is 13.32, but the BAC in it is not known: the script failed')

        record['thermo'] = None
        table, notes = bac_report.get_bac_report(self.species, [record], dict(), 'p')
        self.assertEqual(table, [])
        self.assertEqual(notes, ['P2: no H298, and no BAC: the script failed'])

        self.species['P2'].yml_path = 'P2.yml'
        for bac_type in (None, 'p'):
            table, notes = bac_report.get_bac_report(self.species, [get_record('P2', 13.32)], dict(), bac_type)
            self.assertEqual(self.get_rows(table)['P2'][:2], ['not known', 'not known'])
            self.assertIn('loaded from an Arkane file', notes[0])

    def test_bonds_without_a_parameter_are_named(self):
        """Test that the applied part of a BAC is given, with the bonds that got no correction"""
        block = get_bac_block(BONDS['P2'], {'H-O': PARAMETERS['H-O']})
        record = get_record('P2', 12.0, block, unparameterized_bonds=['O-O'])
        table, notes = bac_report.get_bac_report(self.species, [record], {'P2': {'bac': block}}, 'p')
        self.assertEqual(self.get_rows(table)['P2'][:3], ['12.00', '12.72', 'H-O, -0.72'])
        self.assertEqual(notes, ['P2: no BAC parameter for these bonds, they got no correction: O-O', UNCERTAINTY_NOTE])

    def test_melius_bac_has_no_bond_column(self):
        """Test a BAC with no bond components"""
        block = {'value': -2.0, 'value_unit': 'kcal_mol'}
        table, _ = bac_report.get_bac_report(
            self.species, [get_record('P2', 6.0, block)], {'P2': {'bac': block}}, 'm')
        self.assertEqual(self.get_rows(table)['P2'], ['6.00', '14.37', '-', '12.21 +/- 0.15 (ATcT)', 'uncertain'])

    def test_largest_bond_type(self):
        """Test that the contribution of a bond type is the sum over its bonds, compared by size"""
        block = get_bac_block({'C-H': 5, 'C=C': 1, 'C-O': 1}, {'C-H': -0.1, 'C=C': -0.4, 'C-O': 0.45})
        self.assertEqual(bac_report.get_largest_bond_type(block), 'C-H, -2.09')
        block = get_bac_block({'C-H': 1, 'C-O': 1}, {'C-H': -0.1, 'C-O': 0.45})
        self.assertEqual(bac_report.get_largest_bond_type(block), 'C-O, 1.88')
        self.assertEqual(bac_report.get_largest_bond_type(None), '-')

    def test_get_uncertainty_reason(self):
        """Test which values are marked as uncertain"""
        for multiplicity, total, expected in [(3, -0.5, 'unsuitable for a multiplicity of 3'),
                                              (4, 0.5, 'unsuitable for a multiplicity of 4'),
                                              (2, -4.1, 'both with and without BAC'),
                                              (2, 4.1, 'both with and without BAC'),
                                              (3, 0.0, None), (2, -4.0, None), (2, 4.0, None), (1, -9.0, None)]:
            with self.subTest(multiplicity=multiplicity, total=total):
                reason = bac_report.get_uncertainty_reason(multiplicity, total)
                if expected is None:
                    self.assertIsNone(reason)
                else:
                    self.assertIn(expected, reason)

    def test_parse_reference(self):
        """Test the text of a reference value, and that its source is the one that gives the value"""
        for data, expected in [({'CCCBDB': (3.0, 0.5)}, '3.00 +/- 0.50 (CCCBDB)'),
                               ({'CATCH': (1.0, None)}, '1.00 (CATCH)')]:
            reference = bac_report.parse_reference(get_reference_text('methane', 'C', 1, data))
            self.assertEqual(bac_report.format_reference(reference), expected)
        text = get_reference_text('methane', 'C', 1, {'ATcT': (-74.5, 0.1)})
        text = text.replace('reference_data:\n', 'reference_data:\n  CCCBDB:\n    zpe: 1.0\n')
        self.assertEqual(bac_report.format_reference(bac_report.parse_reference(text)), '-74.50 +/- 0.10 (ATcT)')
        self.assertIsNone(bac_report.parse_reference(get_reference_text('methane', 'C', 1, {}) + '  {}\n'))

    def test_only_files_with_the_formula_are_parsed(self):
        """Test the formula filter"""
        self.assertEqual({formula: len(texts) for formula, texts in bac_report.read_reference_texts().items()},
                         {'HO2': 1, 'C2H4': 1})
        with patch('arc.statmech.bac_report.parse_reference', wraps=bac_report.parse_reference) as parse:
            self.assertEqual(self.get_reference_of(self.species['P2'])[0].label, 'HO2')
            self.assertEqual(parse.call_count, 1)
            self.assertEqual(self.get_reference_of(self.species['R1']), (None, ''))
            self.assertEqual(parse.call_count, 1)

    def test_an_odd_species_loses_only_its_row(self):
        """Test a record that cannot be read, a species with no structure, and a failed search for a reference"""
        odd = get_record('R1', -28.0)
        odd['thermo'] = {'s298_j_mol_k': 1.0}
        records = [odd, get_record('unknown', 1.0), get_record('P1', 53.9), get_record('P2', 13.3)]
        self.species['P1'].mol = None
        table, notes = bac_report.get_bac_report(self.species, records, dict(), None)
        self.assertEqual(self.get_rows(table), {'P1': ['no BAC', '53.90', '-', '-'],
                                                'P2': ['no BAC', '13.30', '-', '12.21 +/- 0.15 (ATcT)']})
        self.assertTrue(notes[0].startswith('R1: left out'))
        self.assertTrue(notes[1].startswith('unknown: left out'))
        with patch('arc.statmech.bac_report.check_isomorphism', side_effect=ValueError('broken')), \
                self.assertLogs(LOGGER, level='DEBUG') as logs:
            table, _ = bac_report.get_bac_report(self.species, records[3:], dict(), None)
        self.assertEqual(self.get_rows(table), {'P2': ['no BAC', '13.30', '-', '-']})
        self.assertIn('Cannot look for a reference of P2: ValueError: broken', logs.output[-1])

    def test_reference_is_matched_by_structure(self):
        """Test matching by resonance structure, multiplicity, and charge"""
        self.add_reference('vinoxy', '[CH2]C=O', 2, {'ATcT': (13.0, 0.8)})
        self.assertEqual(self.get_reference_of(ARCSpecies(label='s', smiles='C=C[O]'))[0].label, 'vinoxy')
        self.assertEqual(self.get_reference_of(ARCSpecies(label='s', smiles='C[C]=O')), (None, ''))
        self.add_reference('methylene', '[CH2]', 3, {'ATcT': (391.0, 0.1)})
        triplet = ARCSpecies(label='t', smiles='[CH2]', multiplicity=3)
        self.assertEqual(self.get_reference_of(triplet)[0].label, 'methylene')
        triplet.multiplicity = 1
        self.assertEqual(self.get_reference_of(triplet), (None, ''))
        triplet.multiplicity, triplet.charge = 3, 1
        self.assertEqual(self.get_reference_of(triplet), (None, ''))

    def test_an_ambiguous_reference_is_not_given(self):
        """Test several references with one structure, and a species with diastereomers"""
        self.add_reference('HO2_b', '[O]O', 2, {'CATCH': (10.0, 1.0)})
        reference, note = self.get_reference_of(self.species['P2'])
        self.assertIsNone(reference)
        self.assertIn('HO2, HO2_b', note)

        _, notes = bac_report.get_bac_report(self.species, [get_record('P2', 13.3)], dict(), None)
        self.assertEqual(notes, [f'P2: {note}'])

    def test_a_species_with_diastereomers_gets_no_reference(self):
        """Test both isomers of E/Z pairs with and without a geometry, and a species that only has an enantiomer"""
        for smiles, isomers in [('CC=CC', ('C/C=C/C', 'C/C=C\\C')), ('CC=CCC', ('C/C=C/CC', 'C/C=C\\CC')),
                                ('ClC=CCl', ('Cl/C=C/Cl', 'Cl/C=C\\Cl')), ('N=N', ('[H]/N=N/[H]', '[H]/N=N\\[H]'))]:
            self.add_reference('one isomer', smiles, 1, {'ATcT': (1.0, 0.3)})
            for isomer in isomers:
                spc = ARCSpecies(label='s', smiles=smiles, xyz=get_isomer_xyz(isomer))
                with self.subTest(isomer=isomer):
                    reference, note = self.get_reference_of(spc)
                    self.assertIsNone(reference)
                    self.assertIn('one isomer', note)
            spc = ARCSpecies(label='s', smiles=smiles)
            self.assertIsNone(get_stereo_geometry(spc))
            with self.subTest(smiles=smiles):
                self.assertIsNone(self.get_reference_of(spc)[0])
        self.add_reference('2-Butanol', 'CCC(C)O', 1, {'CCCBDB': (-292.8, 1.0)})
        butanol = ARCSpecies(label='butanol', smiles='CCC(C)O', xyz=get_isomer_xyz('CC[C@H](C)O'))
        self.assertEqual(self.get_reference_of(butanol)[0].label, '2-Butanol')

    def test_unreadable_references(self):
        """Test that a bad file, a missing folder, and no database give no reference and no error"""
        with open(os.path.join(self.references, 'A bad file.yml'), 'w') as f:
            f.write('adjacency_list: [\nformula: HO2\n')
        with open(os.path.join(self.references, 'B bad file.yml'), 'wb') as f:
            f.write(b'\xff\xfe\xff')
        self.assertEqual(self.get_reference_of(self.species['P2'])[0].label, 'HO2')
        for kwargs in ({'return_value': os.path.join(self.directory, 'missing')},
                       {'side_effect': FileNotFoundError('not set')}):
            with patch('arc.statmech.bac_report.get_rmg_db_subpath', **kwargs):
                table, notes = bac_report.get_bac_report(self.species, [get_record('P2', 13.3)], dict(), None)
            self.assertEqual(self.get_rows(table)['P2'], ['no BAC', '13.30', '-', '-'])
            self.assertEqual(notes, ['There are no reference values: the reference_sets/main folder of the RMG '
                                     'database was not found.'])

    def test_write_bac_report(self):
        """Test the file, the log, and that an older report does not stay"""
        block = get_bac_block(BONDS['P2'], PARAMETERS)
        arguments = {'species_dict': self.species, 'species_corrections': {'P2': {'bac': block}},
                     'bac_type': 'p', 'output_directory': self.directory}
        with self.assertLogs(LOGGER, level='INFO') as logs:
            bac_report.write_bac_report(species_records=[get_record('P2', 6.076, block)], **arguments)
        with open(self.path) as f:
            content = f.read()
        self.assertIn('12.21 +/- 0.15 (ATcT)', content)
        self.assertEqual(content.count('P2: uncertain'), 1)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(content, logs.output[0])
        bac_report.write_bac_report(species_records=[get_record('P2', None)], **arguments)
        self.assertFalse(os.path.exists(self.path))

    def write_output(self) -> None:
        """Write the output files of a project with one converged species that has thermo."""
        spc = self.species['P2']
        spc.final_xyz, spc.e0 = spc.get_xyz(), 10.0
        spc.thermo = ThermoData(H298=6.076, S298=229.0)
        corrections = {'P2': {'aec': {'value': -0.1, 'value_unit': 'hartree', 'components': list()},
                              'bac': get_bac_block(BONDS['P2'], PARAMETERS)}}
        with patch('arc.output._compute_point_groups', return_value=dict()), \
                patch('arc.output._get_energy_corrections', return_value=EnergyCorrections(None, None, 'key', 'key')), \
                patch('arc.output._compute_species_corrections', return_value=corrections):
            write_output_yml(project='p', project_directory=self.directory, species_dict={'P2': spc}, reactions=list(),
                             output_dict={'P2': {'convergence': True, 'paths': dict(), 'job_types': dict()}},
                             bac_type='p')

    def test_the_report_is_written_with_output_yml(self):
        """Test that a run with thermo writes the report, and that a failed report leaves output.yml as it is"""
        output_directory = os.path.join(self.directory, 'output')
        path = os.path.join(output_directory, bac_report.BAC_REPORT_FILENAME)
        self.write_output()
        with open(path) as f:
            self.assertIn('O-O, -6.52', f.read())
        os.remove(os.path.join(output_directory, 'output.yml'))
        with patch('arc.statmech.bac_report.get_bac_report', side_effect=ValueError('broken')), \
                self.assertLogs(LOGGER, level='WARNING') as logs:
            self.write_output()
        self.assertIn('Could not write the BAC report: ValueError: broken', logs.output[-1])
        self.assertTrue(os.path.isfile(os.path.join(output_directory, 'output.yml')))
        self.assertFalse(os.path.exists(path))


if __name__ == '__main__':
    unittest.main()
