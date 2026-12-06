"""
Drift tests for the ARC behaviour this package copies instead of importing.

The server mirrors three things from ARC: how ARC.py picks the project directory (the directory
of the input file), that ARC.py drops the ``tckdb`` block before validating, and ARC's YAML
loader. If ARC changes one of them, the matching test here fails.
"""

import re
from pathlib import Path

import yaml

from arc_mcp.tools import ArcYamlLoader
from conftest import DATA

ARC_ROOT = Path(__file__).resolve().parents[3]


def test_arc_py_project_dir_and_tckdb_contract():
    source = (ARC_ROOT / 'ARC.py').read_text()
    assert re.search(r'project_directory\s*=\s*os\.path\.abspath\(os\.path\.dirname\(args\.file\)\)', source)
    assert "input_dict.pop('tckdb'" in source
    assert "nargs=1" in source


def test_yaml_loader_matches_arc():
    from arc.common import ARCYAMLLoader, read_yaml_file
    for path in (DATA / 'finished_project' / 'restart.yml', DATA / 'finished_project' / 'output' / 'output.yml'):
        with open(path) as handle:
            assert yaml.load(handle, Loader=ArcYamlLoader) == read_yaml_file(str(path))
    sample = 'a: NO\nb: yes\nc: true\nd: Off\n'
    assert yaml.load(sample, Loader=ArcYamlLoader) == yaml.load(sample, Loader=ARCYAMLLoader)
