"""Tests of the MCP server through a real MCP client, in-process and over stdio."""

import asyncio
import json
import os
import re
import subprocess
import textwrap
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from arc_mcp.bounds import MAX_REPLY_BYTES
from arc_mcp import server as server_module
from arc_mcp.server import DESCRIPTIONS, build_server
from arc_mcp.tools import ServerConfig
from conftest import DATA, make_project, wait_for

TOOL_PROPERTIES = {
    'arc_validate_input': {'path'},
    'arc_list_capabilities': set(),
    'arc_run_status': {'path', 'offset', 'limit', 'wait_seconds'},
    'arc_read_results': {'path', 'section', 'offset', 'limit', 'label'},
    'arc_log_tail': {'path', 'lines'},
    'arc_start_run': {'path'},
    'arc_restart_run': {'path'},
}
FORBIDDEN_INPUTS = {'command', 'cmd', 'args', 'argv', 'env', 'environment', 'shell', 'executable'}


def payload(result) -> dict:
    """Get the JSON reply of a tool call."""
    assert result.is_error is False, result.content
    return json.loads(result.content[0].text)


def test_tools_listed_with_exact_inputs_and_descriptions():
    async def session():
        async with Client(build_server(ServerConfig())) as client:
            return (await client.list_tools()).tools

    listed = asyncio.run(session())
    assert {tool.name for tool in listed} == set(TOOL_PROPERTIES)
    for tool in listed:
        properties = set(tool.input_schema.get('properties', {}))
        assert properties == TOOL_PROPERTIES[tool.name]
        assert not properties & FORBIDDEN_INPUTS
        assert tool.description == DESCRIPTIONS[tool.name]
        starts_compute = 'THIS STARTS COMPUTE' in tool.description
        assert starts_compute == (tool.name in ('arc_start_run', 'arc_restart_run'))
        if tool.name == 'arc_validate_input':
            assert 'input schema only' in tool.description and 'arc_run_status' in tool.description
        if not starts_compute:
            assert 'Starts no compute' in tool.description or 'starts no compute' in tool.description


def test_every_tool_through_the_client(finished_project, tmp_path, fake_arc_py, spawned):
    run_project = make_project(tmp_path, 'run', sleep=0, restart=True)
    cfg = ServerConfig(allow_runs=True, arc_py=fake_arc_py)

    async def session():
        out = {}
        async with Client(build_server(cfg)) as client:
            path = str(finished_project)
            out['validate'] = payload(await client.call_tool('arc_validate_input',
                                                             {'path': str(DATA / 'inputs' / 'bad_input.yml')}))
            out['caps'] = payload(await client.call_tool('arc_list_capabilities', {}))
            out['status'] = payload(await client.call_tool('arc_run_status', {'path': path}))
            out['results'] = payload(await client.call_tool('arc_read_results',
                                                            {'path': path, 'section': 'species', 'limit': 1}))
            out['log'] = payload(await client.call_tool('arc_log_tail', {'path': path, 'lines': 2}))
            out['start'] = payload(await client.call_tool('arc_start_run', {'path': str(run_project)}))
            spawned.append(out['start']['pid'])
            assert wait_for(lambda: not (run_project / '.arc_mcp.lock').exists())
            out['restart'] = payload(await client.call_tool('arc_restart_run', {'path': str(run_project)}))
            spawned.append(out['restart']['pid'])
            out['bad'] = await client.call_tool('arc_read_results', {'path': path, 'section': 'nope'})
        return out

    out = asyncio.run(session())
    assert out['validate']['valid'] is False
    assert 'ess_servers' in out['caps']
    assert out['status']['live_by'] == 'none'
    assert len(out['results']['items']) == 1
    assert out['log']['line_count'] == 2
    assert out['start']['started'] and out['restart']['kind'] == 'restart'
    assert out['bad'].is_error is True
    assert 'section must be one of' in out['bad'].content[0].text


def test_act_tool_refused_through_client_without_allow_runs(tmp_path, fake_arc_py):
    project = make_project(tmp_path, 'p')

    async def session():
        async with Client(build_server(ServerConfig(allow_runs=False, arc_py=fake_arc_py))) as client:
            return await client.call_tool('arc_start_run', {'path': str(project)})

    result = asyncio.run(session())
    assert result.is_error is True and '--allow-runs' in result.content[0].text


def test_error_text_is_cut_to_the_byte_cap(finished_project):
    async def session():
        async with Client(build_server(ServerConfig())) as client:
            return await client.call_tool('arc_read_results', {'path': str(finished_project), 'section': 'x' * 100_000})

    result = asyncio.run(session())
    assert result.is_error is True
    text = result.content[0].text.removeprefix('Error executing tool arc_read_results: ')
    assert len(json.dumps(text).encode('utf-8')) <= MAX_REPLY_BYTES
    assert text.startswith('section must be one of')
    assert re.search(r'\[error text cut: \d+ bytes dropped by the byte cap\]$', text)


def started_config(monkeypatch, argv: list[str]) -> ServerConfig:
    """Run main() with build_server replaced; return the configuration it was given."""
    configs = []

    class NoServer:
        def run(self, transport):
            pass

    monkeypatch.setattr(server_module, 'build_server', lambda cfg: configs.append(cfg) or NoServer())
    server_module.main(argv)
    return configs[0]


def test_relative_python_is_resolved_against_the_startup_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = started_config(monkeypatch, ['--python', './venv/bin/python'])
    assert cfg.python == str(tmp_path / 'venv' / 'bin' / 'python')


def test_bare_python_name_stays_for_path_lookup(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert started_config(monkeypatch, ['--python', 'python3']).python == 'python3'


def test_stdio_session(finished_project):
    params = StdioServerParameters(command=sys.executable, args=['-m', 'arc_mcp.server'], env=dict(os.environ))

    async def session():
        async with Client(params) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            status = payload(await client.call_tool('arc_run_status', {'path': str(finished_project)}))
            refused = await client.call_tool('arc_start_run', {'path': str(finished_project)})
            return names, status, refused

    names, status, refused = asyncio.run(session())
    assert names == set(TOOL_PROPERTIES)
    assert status['output_yml_exists'] is True
    assert refused.is_error is True and '--allow-runs' in refused.content[0].text


def test_server_import_loads_no_arc():
    code = 'import sys, arc_mcp.server, arc_mcp.tools; print(sorted(m for m in sys.modules if m == "arc" or m.startswith("arc.")))'
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == '[]'


def test_parallel_first_calls_that_import_arc_do_not_deadlock():
    """The SDK runs tools in worker threads; the first validate and capabilities calls in parallel both import arc."""
    code = textwrap.dedent(f'''
        import threading
        from arc_mcp import tools
        barrier = threading.Barrier(2)
        errors = []
        def call(function, *args):
            barrier.wait()
            try:
                function(*args)
            except Exception as error:
                errors.append(type(error).__name__)
        threads = [threading.Thread(target=call, args=(tools.validate_input, {str(DATA / 'inputs' / 'good_input.yml')!r})),
                   threading.Thread(target=call, args=(tools.list_capabilities,))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        print(errors)
        ''')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True, timeout=300)
    assert out.stdout.strip().splitlines()[-1] == '[]'
