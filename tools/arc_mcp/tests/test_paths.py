"""Tests for resolving a tool's path argument."""

import os

import pytest

from arc_mcp.paths import ToolError, resolve_project, resolve_yml_file


@pytest.mark.parametrize('marker', ['input.yml', 'restart.yml', 'arc.log'])
def test_project_dir_with_marker_accepted(tmp_path, marker):
    (tmp_path / marker).write_text('x')
    assert resolve_project(str(tmp_path)) == tmp_path.resolve()


def test_empty_dir_refused(tmp_path):
    with pytest.raises(ToolError, match='not an ARC project directory'):
        resolve_project(str(tmp_path))


def test_yml_file_gives_its_dir(tmp_path):
    (tmp_path / 'my_input.yml').write_text('project: x')
    assert resolve_project(str(tmp_path / 'my_input.yml')) == tmp_path.resolve()


def test_non_yml_file_refused(tmp_path):
    (tmp_path / 'notes.txt').write_text('x')
    with pytest.raises(ToolError, match='not a .yml file'):
        resolve_project(str(tmp_path / 'notes.txt'))
    with pytest.raises(ToolError, match='not a .yml file'):
        resolve_yml_file(str(tmp_path / 'notes.txt'), 'input.yml')


def test_missing_path_refused(tmp_path):
    with pytest.raises(ToolError, match='does not exist'):
        resolve_project(str(tmp_path / 'nope'))
    with pytest.raises(ToolError, match='required'):
        resolve_project('')


def test_symlinked_project_resolves(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    (real / 'input.yml').write_text('project: x')
    os.symlink(real, tmp_path / 'link')
    assert resolve_project(str(tmp_path / 'link')) == real.resolve()
    assert resolve_yml_file(str(tmp_path / 'link'), 'input.yml') == (real / 'input.yml').resolve()


def test_dir_without_default_file_refused(tmp_path):
    (tmp_path / 'arc.log').write_text('x')
    with pytest.raises(ToolError, match='holds no restart.yml'):
        resolve_yml_file(str(tmp_path), 'restart.yml')
