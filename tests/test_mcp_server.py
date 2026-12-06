"""
.. module:: test_mcp_server
   :synopsis: Tests for the petersburg FastMCP server (in-memory client, no stdio).

.. moduleauthor:: Will McGinnis <will@pedalwrencher.com>


"""

__author__ = "willmcginnis"

import asyncio
import sys

import pytest

if sys.version_info >= (3, 10):
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
else:  # pragma: no cover - exercised only on Python 3.9, where fastmcp cannot install
    pytest.skip("fastmcp requires Python >= 3.10", allow_module_level=True)

import petersburg.mcp_server as mcp_server
from petersburg.mcp_server import mcp

# String node ids throughout: MCP transports carry JSON, and JSON object keys are strings.
SPEC = {
    "start": {"payoff": 0, "after": []},
    "research": {
        "payoff": 5,
        "after": [{"node_id": "start", "cost": 1, "weight": 0.5}],
    },
    "launch": {
        "payoff": 12,
        "after": [{"node_id": "start", "cost": 2, "weight": 0.5}],
    },
}


def _run(coroutine):
    return asyncio.run(coroutine)


async def _call(client, tool, arguments):
    return await client.call_tool(tool, arguments)


@pytest.fixture(autouse=True)
def _clear_store():
    mcp_server._GRAPHS.clear()
    yield
    mcp_server._GRAPHS.clear()


async def _build(client, spec=None, **extra):
    result = await _call(client, "build_graph", {"graph_dict": spec or SPEC, **extra})
    return result.data["graph_id"]


def test_build_get_options_compare_end_to_end():
    async def scenario():
        async with Client(mcp) as client:
            graph_id = await _build(client)

            built = await _call(client, "build_graph", {"graph_dict": SPEC, "random_state": 7})
            echo = built.data["echo"]
            assert built.data["graph_id"] != graph_id
            assert echo["start"]["after"] == []

            options = await _call(
                client,
                "get_options",
                {"graph_id": graph_id, "iters": 50},
            )
            stats = options.data["research"]
            for key in ("mean", "std", "percentiles", "p_loss", "var_alpha", "cvar_alpha"):
                assert key in stats

            report = (
                await _call(
                    client,
                    "compare",
                    {"graph_id": graph_id, "alpha": 0.05, "iters": 100},
                )
            ).data
            assert report["mode"] in ("exact", "simulated")
            assert set(report["options"]) == {"research", "launch"}
            assert set(report["verdicts"]) == {"max_ev", "min_var"}

    _run(scenario())


def test_build_graph_maps_validation_error_to_clean_tool_error():
    async def scenario():
        async with Client(mcp) as client:
            with pytest.raises(ToolError) as excinfo:
                await _call(
                    client,
                    "build_graph",
                    {
                        "graph_dict": {
                            "a": {"payoff": 0, "after": [{"node_id": "ghost"}]},
                        }
                    },
                )
            message = str(excinfo.value)
            assert "Traceback" not in message
            assert "ghost" in message

    _run(scenario())


def test_unknown_graph_id_is_clean_error():
    async def scenario():
        async with Client(mcp) as client:
            with pytest.raises(ToolError) as excinfo:
                await _call(client, "get_options", {"graph_id": "no-such-graph"})
            assert "no-such-graph" in str(excinfo.value)
            assert "Traceback" not in str(excinfo.value)

    _run(scenario())


def test_get_options_filters_requested_ids_and_rejects_unknown():
    async def scenario():
        async with Client(mcp) as client:
            graph_id = await _build(client)

            filtered = (
                await _call(
                    client,
                    "get_options",
                    {"graph_id": graph_id, "option_node_ids": ["launch"], "iters": 50},
                )
            ).data
            assert list(filtered) == ["launch"]

            with pytest.raises(ToolError) as excinfo:
                await _call(
                    client,
                    "get_options",
                    {"graph_id": graph_id, "option_node_ids": ["bogus"]},
                )
            assert "bogus" in str(excinfo.value)
            assert "research" in str(excinfo.value)

    _run(scenario())


def test_seeded_get_options_is_reproducible():
    async def scenario():
        async with Client(mcp) as client:
            graph_id = await _build(client, random_state=7)
            args = {"graph_id": graph_id, "iters": 50, "random_state": 123}
            first = (await _call(client, "get_options", args)).data
            second = (await _call(client, "get_options", args)).data
            assert first == second

    _run(scenario())


def test_simulate_returns_numeric_outcome():
    async def scenario():
        async with Client(mcp) as client:
            graph_id = await _build(client)
            outcome = (
                await _call(
                    client,
                    "simulate",
                    {"graph_id": graph_id, "iterations": 10, "random_state": 3},
                )
            ).data["outcome"]
            assert isinstance(outcome, float)

    _run(scenario())


def test_sensitivity_tools_return_ranked_reports():
    async def scenario():
        async with Client(mcp) as client:
            graph_id = await _build(client)
            common = {"graph_id": graph_id, "num_simulations": 50, "max_params": 5}

            analysis = (await _call(client, "analyze_sensitivity", common)).data
            assert "baseline_ev" in analysis
            assert analysis["results"]

            critical = (await _call(client, "identify_critical_parameters", common)).data
            assert critical["top_parameters"]
            assert critical["total_parameters_analyzed"] > 0

    _run(scenario())


def test_export_mermaid_returns_mermaid_source():
    async def scenario():
        async with Client(mcp) as client:
            graph_id = await _build(client)
            mermaid = await _call(client, "export_mermaid", {"graph_id": graph_id})
            text = mermaid.data if isinstance(mermaid.data, str) else str(mermaid.data)
            assert "research" in text

    _run(scenario())
