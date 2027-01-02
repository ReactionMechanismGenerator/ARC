"""
The availability check of TS search adapters.

Many TS search adapters drive an external engine (a conda env, an executable, or an ESS server).
The Scheduler asks :func:`ts_adapter_unavailable_reason` about each adapter it is about to spawn
for a reaction, and drops an adapter whose engine is not installed or not configured. Each engine rule
is in its adapter's module (``engine_unavailable_reason()``), which the adapter's own execute-time guard
also calls.
"""

from arc.imports import settings
from arc.job.adapters.common import resolve_job_server
from arc.job.adapters.ts import autotst_ts, crest, gcn_ts, goflow_ts, kinbot_ts, rits_ts, xtb_gsm
from arc.job.factory import get_registered_job_adapters

global_ess_settings, servers = settings['global_ess_settings'], settings['servers']

ENGINE_FREE_TS_ADAPTERS = ('heuristics', 'linear')

ENGINE_REASON_FUNCTIONS = {'autotst': autotst_ts.engine_unavailable_reason,
                           'crest': crest.engine_unavailable_reason,
                           'gcn': gcn_ts.engine_unavailable_reason,
                           'goflow': goflow_ts.engine_unavailable_reason,
                           'kinbot': kinbot_ts.engine_unavailable_reason,
                           'rits': rits_ts.engine_unavailable_reason,
                           'xtb_gsm': xtb_gsm.engine_unavailable_reason,
                           }


def _ess_server_unavailable_reason(ess_settings: dict | None, ess: str, ess_name: str, adapter_name: str) -> str | None:
    """
    Report why a queue adapter that runs on the server of an ESS cannot run. Its job goes to the first server
    of the ESS settings' entry for that ESS. That server is looked up in the servers settings case-insensitively,
    as the input check does.
    Empty ESS settings fall back to ``global_ess_settings``, as the job itself does.

    Args:
        ess_settings (dict, optional): The run's ESS settings, mapping software to a server or a list of servers.
        ess (str): The ESS settings key, e.g., ``'orca'``.
        ess_name (str): The name of the ESS in the reason, e.g., ``'Orca'``.
        adapter_name (str): The name of the adapter in the reason, e.g., ``'Orca NEB'``.

    Returns:
        str | None: ``None`` if the adapter has a usable server, otherwise the reason.
    """
    effective_ess_settings = ess_settings or global_ess_settings or dict()
    server = resolve_job_server(effective_ess_settings, ess)
    if not isinstance(server, str) or not server:
        return (f"no server is set for {ess!r} in the ESS settings (got {effective_ess_settings.get(ess)!r}), "
                f"and {adapter_name} runs on the {ess_name} server; map {ess!r} to a server that runs {ess_name} "
                f"in global_ess_settings")
    if server.lower() not in {name.lower() for name in servers}:
        return f"the {ess!r} ESS settings name the server {server!r}, which is not defined in the servers settings"
    return None


def orca_neb_unavailable_reason(ess_settings: dict | None) -> str | None:
    """
    Report why Orca NEB, which runs on the Orca server, cannot run.

    Args:
        ess_settings (dict, optional): The run's ESS settings.

    Returns:
        str | None: ``None`` if Orca NEB has a usable server, otherwise the reason.
    """
    return _ess_server_unavailable_reason(ess_settings, ess='orca', ess_name='Orca', adapter_name='Orca NEB')


def qst2_unavailable_reason(ess_settings: dict | None) -> str | None:
    """
    Report why QST2, which runs on the Gaussian server, cannot run.

    Args:
        ess_settings (dict, optional): The run's ESS settings.

    Returns:
        str | None: ``None`` if QST2 has a usable server, otherwise the reason.
    """
    return _ess_server_unavailable_reason(ess_settings, ess='gaussian', ess_name='Gaussian', adapter_name='QST2')


SERVER_REASON_FUNCTIONS = {'orca_neb': orca_neb_unavailable_reason,
                           'qst2': qst2_unavailable_reason,
                           }


def ts_adapter_unavailable_reason(adapter: str, ess_settings: dict | None) -> str | None:
    """
    Report why a TS search adapter cannot run on this machine with these settings.

    Args:
        adapter (str): The TS adapter name, e.g., ``'kinbot'``.
        ess_settings (dict, optional): The run's ESS settings.

    Returns:
        str | None: ``None`` if the adapter can run, otherwise one sentence naming the missing
                    env, executable, or setting.
    """
    adapter = adapter.lower()
    if adapter not in get_registered_job_adapters():
        return f'no {adapter!r} adapter is registered in this ARC build, so it has no module to run'
    if adapter in ENGINE_FREE_TS_ADAPTERS or 'mock' in adapter:
        return None
    if adapter in SERVER_REASON_FUNCTIONS:
        return SERVER_REASON_FUNCTIONS[adapter](ess_settings)
    reason_function = ENGINE_REASON_FUNCTIONS.get(adapter)
    return reason_function() if reason_function is not None else None
