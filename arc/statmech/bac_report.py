"""
A report of H298 with and without the bond additivity correction (BAC), next to a reference value.

The report only reads results. It gives the corrections that are recorded for ``output.yml``, and the reference
values of the ``reference_sets/main`` folder of the RMG database.
"""

import os
import re
from typing import TYPE_CHECKING, NamedTuple

import yaml

from arc.common import EA_UNIT_CONVERSION, get_logger
from arc.family.family import get_rmg_db_subpath
from arc.molecule.molecule import Molecule
from arc.reaction.reaction import get_isomeric_smiles, has_potential_stereo_element
from arc.species.converter import check_isomorphism

if TYPE_CHECKING:
    from arc.species.species import ARCSpecies


logger = get_logger()

BAC_REPORT_FILENAME = 'BAC_report.txt'
LARGE_RADICAL_BAC_KJ_MOL = 4.0
FORMULA_REGEX = re.compile(r'''^formula: *['"]?(\w+)''', re.MULTILINE)
CALCULATED_DATA_REGEX = re.compile(r'^calculated_data:.*\n(?: .*\n)*', re.MULTILINE)
COLUMNS = ('Species', 'With BAC', 'Without BAC', 'Largest bond type', 'Reference', 'Check')


class Reference(NamedTuple):
    """A reference enthalpy of formation at 298 K, in kJ/mol. ``uncertainty`` is ``None`` if the file gives none."""
    label: str
    mol: Molecule
    multiplicity: int
    charge: int
    h298: float
    uncertainty: float | None
    source: str


def write_bac_report(species_dict: dict[str, 'ARCSpecies'],
                     species_records: list[dict],
                     species_corrections: dict[str, dict],
                     bac_type: str | None,
                     output_directory: str,
                     ) -> None:
    """
    Log the BAC report and save it in the output folder. A report of an earlier run is removed first.
    There is no report if there is nothing to list. A failure is logged and never raised.

    Args:
        species_dict (dict): Keys are labels, values are ARCSpecies objects.
        species_records (list[dict]): The ``species`` entries of ``output.yml``.
        species_corrections (dict[str, dict]): The corrections per label, with all their bond components.
        bac_type (str | None): The BAC type the run requested.
        output_directory (str): The path to the project's output folder.
    """
    path = os.path.join(output_directory, BAC_REPORT_FILENAME)
    try:
        if os.path.isfile(path):
            os.remove(path)
        table, notes = get_bac_report(species_dict, species_records, species_corrections, bac_type)
        if not table and not notes:
            return
        content = '\n'.join(['H298 with and without the bond additivity correction (BAC), in kJ/mol:', '']
                            + table + [''] + notes) + '\n'
        logger.info(f'\n\n{content}')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
    except Exception as e:
        logger.warning(f'Could not write the BAC report: {type(e).__name__}: {e}')


def get_bac_report(species_dict: dict[str, 'ARCSpecies'],
                   species_records: list[dict],
                   species_corrections: dict[str, dict],
                   bac_type: str | None,
                   ) -> tuple[list[str], list[str]]:
    """
    Get the lines of the BAC report. A species that cannot be reported gets a note in place of its row.

    Args:
        species_dict (dict): Keys are labels, values are ARCSpecies objects.
        species_records (list[dict]): The ``species`` entries of ``output.yml``.
        species_corrections (dict[str, dict]): The corrections per label, with all their bond components.
        bac_type (str | None): The BAC type the run requested.

    Returns:
        tuple[list[str], list[str]]: The table, and the notes, which include the reason for each marked value.
    """
    rows, notes = list(), list()
    reference_texts = read_reference_texts() if any(record.get('thermo') for record in species_records) else dict()
    for record in species_records:
        label = record.get('label')
        try:
            row, species_notes = get_species_row(species_dict[label], record, species_corrections.get(label) or dict(),
                                                 bac_type, reference_texts or dict())
        except Exception as e:
            row, species_notes = None, [f'{label}: left out, its results could not be read ({type(e).__name__}: {e})']
        if row is not None:
            rows.append(row)
        notes.extend(species_notes)
    if reference_texts is None:
        notes.append('There are no reference values: the reference_sets/main folder of the RMG database was not found.')
    if any('+/-' in row[COLUMNS.index('Reference')] for row in rows):
        notes.append('The uncertainty of a reference is as its source gives it (a 95% confidence interval for ATcT).')
    return format_table(rows), notes


def get_species_row(spc: 'ARCSpecies',
                    record: dict,
                    corrections: dict,
                    bac_type: str | None,
                    reference_texts: dict[str, list[str]],
                    ) -> tuple[tuple | None, list[str]]:
    """
    Get the row of a species in the BAC report.

    Args:
        spc (ARCSpecies): The species.
        record (dict): Its entry in ``output.yml``.
        corrections (dict): Its corrections, with all their bond components.
        bac_type (str | None): The BAC type the run requested.
        reference_texts (dict[str, list[str]]): The reference species files by formula.

    Returns:
        tuple[tuple | None, list[str]]: The cells, ``None`` for a species with no thermo, and the notes.
    """
    label, notes = record['label'], list()
    bac = next((correction for correction in record.get('energy_corrections') or list()
                if correction['correction_type'] == 'bond_additivity'), None)
    error = next((failure['error'] for failure in record.get('energy_correction_failures') or list()
                  if failure['correction_type'] == 'bond_additivity'), None)
    if not record.get('thermo'):
        return None, [f'{label}: no H298, and no BAC: {error}'] if error is not None else list()
    h298 = record['thermo']['h298_kj_mol']
    largest_bond_type, reason = '-', None
    if bac is not None:
        total = to_kj_mol(bac['total']['value'], bac['total']['unit'])
        with_bac, without_bac = f'{h298:.2f}', f'{h298 - total:.2f}'
        largest_bond_type = get_largest_bond_type(corrections.get('bac'))
        reason = get_uncertainty_reason(spc.multiplicity, total)
        if bac.get('unparameterized_bonds'):
            notes.append(f'{label}: no BAC parameter for these bonds, they got no correction: '
                         f'{", ".join(bac["unparameterized_bonds"])}')
    elif bac_type is None and not spc.yml_path:
        with_bac, without_bac = 'no BAC', f'{h298:.2f}'
    else:
        with_bac, without_bac = 'not known', 'not known'
        cause = error or ('the species was loaded from an Arkane file' if spc.yml_path else 'it is not recorded')
        notes.append(f'{label}: H298 is {h298:.2f}, but the BAC in it is not known: {cause}')
    reference, reference_note = find_reference(spc, reference_texts)
    if reference_note:
        notes.append(f'{label}: {reference_note}')
    if reason is not None:
        notes.append(f'{label}: {reason}')
    return (label, with_bac, without_bac, largest_bond_type, format_reference(reference),
            'uncertain' if reason is not None else ''), notes


def to_kj_mol(value: float, unit: str) -> float:
    """Convert an energy to kJ/mol from a unit as ``output.yml`` writes it, e.g., ``kcal_mol``."""
    return value * EA_UNIT_CONVERSION[unit.replace('_', '/')] / EA_UNIT_CONVERSION['kJ/mol']


def get_largest_bond_type(bac_block: dict | None) -> str:
    """
    Get the bond type with the largest contribution to a BAC in size, summed over all bonds of this type.

    Args:
        bac_block (dict | None): The ``bac`` entry of the corrections of a species.

    Returns:
        str: The bond type and its contribution in kJ/mol, e.g., ``O-O, -6.52``. ``-`` if there are no contributions
             per bond type, as in a Melius-type BAC.
    """
    contributions = [(component['key'], to_kj_mol(component['contribution_value'], component['parameter_unit']))
                     for component in (bac_block or dict()).get('components') or list()
                     if component.get('contribution_value') is not None]
    if not contributions:
        return '-'
    bond_type, contribution = max(contributions, key=lambda item: abs(item[1]))
    return f'{bond_type}, {contribution:.2f}'


def get_uncertainty_reason(multiplicity: int, total: float) -> str | None:
    """
    Get the reason to take an H298 value as uncertain because of the multiplicity of the species and its BAC.
    There is one for a multiplicity of 3 or higher with a BAC that is not zero, and for a doublet with a BAC above
    ``LARGE_RADICAL_BAC_KJ_MOL`` in size. It concerns both values, with and without BAC.

    Args:
        multiplicity (int): The spin multiplicity.
        total (float): The BAC in kJ/mol.

    Returns:
        str | None: The reason, ``None`` if there is none.
    """
    if multiplicity >= 3 and total:
        return f'uncertain: BAC parameters are often unsuitable for a multiplicity of {multiplicity}. ' \
               f'This does not make the value without BAC right.'
    if multiplicity == 2 and abs(total) > LARGE_RADICAL_BAC_KJ_MOL:
        return f'uncertain: H298 of a radical with a BAC this large ({total:.2f}) is uncertain, ' \
               f'both with and without BAC.'
    return None


def read_reference_texts() -> dict[str, list[str]] | None:
    """
    Read the reference species files of the RMG database, without parsing them.
    A file that cannot be read is left out with a debug message.

    Returns:
        dict[str, list[str]] | None: Keys are formulas, values are file contents. ``None`` if there is no such folder.
    """
    texts = dict()
    try:
        folder = get_rmg_db_subpath('reference_sets', 'main', must_exist=True)
        file_names = sorted(name for name in os.listdir(folder) if name.endswith('.yml'))
    except OSError as e:
        logger.debug(f'Cannot read the reference enthalpies of the RMG database: {e}')
        return None
    for file_name in file_names:
        try:
            with open(os.path.join(folder, file_name), 'r', encoding='utf-8') as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as e:
            logger.debug(f'Cannot read the reference species {file_name} in {folder}: {e}')
            continue
        match = FORMULA_REGEX.search(text)
        if match is not None:
            texts.setdefault(match.group(1), list()).append(text)
    return texts


def parse_reference(text: str) -> Reference | None:
    """
    Parse a reference species file. The calculated data, which is most of the file, is not parsed.

    Args:
        text (str): The content of the file.

    Returns:
        Reference | None: The reference with the first enthalpy of formation in the file, ``None`` if the file has none
                          or cannot be parsed.
    """
    try:
        content = yaml.safe_load(CALCULATED_DATA_REGEX.sub('', text))
        for source, entry in content['reference_data'].items():
            h298 = (entry.get('thermo_data') or dict()).get('H298')
            if h298:
                uncertainty = h298.get('uncertainty')
                return Reference(label=str(content['label']),
                                 mol=Molecule().from_adjacency_list(content['adjacency_list']),
                                 multiplicity=content['multiplicity'],
                                 charge=content['charge'],
                                 h298=to_kj_mol(h298['value'], h298['units']),
                                 uncertainty=to_kj_mol(uncertainty, h298['units']) if uncertainty else None,
                                 source=source)
    except Exception as e:
        logger.debug(f'Cannot parse a reference species: {type(e).__name__}: {e}')
    return None


def find_reference(spc: 'ARCSpecies', reference_texts: dict[str, list[str]]) -> tuple[Reference | None, str]:
    """
    Find the reference of a species by its graph, multiplicity, and charge, considering resonance structures.
    The reference files do not define the stereochemistry, so a species that has other stereoisomers
    (enantiomers excluded) gets no reference.

    Args:
        spc (ARCSpecies): The species.
        reference_texts (dict[str, list[str]]): The reference species files by formula.

    Returns:
        tuple[Reference | None, str]: The reference, and why a reference that was found is not given.
    """
    try:
        references = [parse_reference(text) for text in reference_texts.get(spc.mol.get_formula(), list())]
        matches = [reference for reference in references if reference is not None
                   and reference.multiplicity == spc.multiplicity and reference.charge == spc.charge
                   and check_isomorphism(spc.mol, reference.mol)]
        labels = ', '.join(reference.label for reference in matches)
        if len(matches) > 1:
            return None, f'no reference is given, several have this structure: {labels}'
        if matches and has_diastereomers(spc):
            return None, f'no reference is given, the stereoisomer of this one is not certain: {labels}'
    except Exception as e:
        logger.debug(f'Cannot look for a reference of {spc.label}: {type(e).__name__}: {e}')
        return None, ''
    return (matches[0], '') if matches else (None, '')


def has_diastereomers(spc: 'ARCSpecies') -> bool:
    """
    Determine whether a species has stereoisomers other than its mirror image: an E/Z double bond or more than one
    stereocenter in its geometry.

    Args:
        spc (ARCSpecies): The species.

    Returns:
        bool: Whether it has diastereomers. If the geometry cannot be used, whether the graph allows a stereo element.
    """
    smiles = get_isomeric_smiles(spc)
    if smiles is None:
        return has_potential_stereo_element(spc)
    return '/' in smiles or '\\' in smiles or len(re.findall('@+', smiles)) > 1


def format_reference(reference: Reference | None) -> str:
    """Get the text of a reference value, e.g., ``12.21 +/- 0.15 (ATcT)``."""
    if reference is None:
        return '-'
    uncertainty = f' +/- {reference.uncertainty:.2f}' if reference.uncertainty is not None else ''
    return f'{reference.h298:.2f}{uncertainty} ({reference.source})'


def format_table(rows: list[tuple]) -> list[str]:
    """Get the lines of the table with aligned columns, an empty list if there are no rows."""
    if not rows:
        return list()
    widths = [max(len(row[i]) for row in [COLUMNS] + rows) for i in range(len(COLUMNS))]
    return ['  '.join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
            for row in [COLUMNS, tuple('-' * width for width in widths)] + rows]
