"""
.. module:: mcp_server
   :platform: Unix, Windows
   :synopsis: FastMCP server exposing petersburg's decision-analysis API to MCP clients.

.. moduleauthor:: Will McGinnis <will@pedalwrencher.com>


"""

__author__ = "willmcginnis"

import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional, cast

import numpy as np
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from petersburg import PetersburgError
from petersburg.graph import Graph


@dataclass
class _GraphEntry:
    """One loaded graph in the server's in-memory store.

    ``spec`` is the exact dictionary ``build_graph`` validated; it is kept so a tool
    can honor a per-call ``random_state`` by rebuilding the graph under a fresh seed
    (the only public way to seed ``get_options``/``get_outcome``) without disturbing
    the stored instance's random stream.
    """

    graph: Graph
    spec: dict[str, Any] = field(default_factory=dict)


# Single-user stdio server: one process, one analyst, no concurrent edits.
_GRAPHS: dict[str, _GraphEntry] = {}

mcp = FastMCP(
    "petersburg",
    instructions=(
        "Decision-analysis tools built on the petersburg library. Build a probabilistic "
        "decision graph with build_graph, then compare options on value and risk, "
        "simulate outcomes, run sensitivity analysis, and export the graph as Mermaid."
    ),
)


@contextmanager
def _clean_errors() -> Iterator[None]:
    """Re-raise petersburg's validation failures as clean MCP tool errors."""
    try:
        yield
    except PetersburgError as err:
        raise ToolError(str(err)) from None


def _get_graph(graph_id: str) -> _GraphEntry:
    entry = _GRAPHS.get(graph_id)
    if entry is None:
        known = ", ".join(sorted(_GRAPHS)) if _GRAPHS else "none built yet"
        raise ToolError(f"Unknown graph_id {graph_id!r}; graphs on this server: {known}")
    return entry


def _reseeded(entry: _GraphEntry, random_state: Optional[int]) -> Graph:
    """Return the stored graph, or a fresh copy rebuilt under ``random_state``."""
    if random_state is None:
        return entry.graph
    with _clean_errors():
        # Graph.from_dict is untyped (returns Any); it returns the graph itself.
        reseeded: Graph = Graph(random_state=random_state)
        reseeded.from_dict(entry.spec)
        return reseeded


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays and tuple keys into JSON-safe equivalents."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    # Live petersburg objects (e.g. the Edge/Node references embedded in sensitivity
    # reports) stringify to compact descriptions; nothing else reaches a tool return.
    return str(value)


def _select_options(result: dict[Any, Any], requested: Optional[Sequence[Any]]) -> dict[str, Any]:
    """Filter ``get_options`` output down to the requested option ids.

    An option key is a node id, or ``(node_id, occurrence)`` when several of the start
    node's edges reach the same destination; requesting a plain node id matches every
    occurrence of it. Keys are stringified for JSON transport.
    """
    if not requested:
        return {str(key): _jsonable(value) for key, value in result.items()}

    wanted = {str(item) for item in requested}
    selected = {
        str(key): _jsonable(value)
        for key, value in result.items()
        if str(key) in wanted or (isinstance(key, tuple) and str(key[0]) in wanted)
    }
    if selected:
        return selected

    available = sorted({str(key) for key in result})
    raise ToolError(f"Unknown option_node_ids {sorted(wanted)}; available option ids: {available}")


@mcp.tool
def build_graph(graph_dict: dict[str, Any], random_state: Optional[int] = None) -> dict[str, Any]:
    """Build a petersburg decision graph from its dictionary specification.

    The graph is validated at build time; invalid specifications (cycles, unknown node
    references, missing or multiple start nodes, unrecognized node types) come back as
    a clean tool error naming the problem.

    :param graph_dict: Graph specification in ``Graph.from_dict`` format: node ids are
        keys, each value carries ``payoff`` (or a distributional node spec) and
        ``after``, the list of incoming edges with their ``cost`` and ``weight``. The
        single start node is the one with an empty ``after`` list.
    :param random_state: Optional seed for the graph's random draws (edge selection and
        stochastic payoffs), making later simulate/get_options calls reproducible.
    :return: ``{"graph_id": str, "echo": <to_dict() of the built graph>}``; pass
        ``graph_id`` to every other tool.
    """
    with _clean_errors():
        graph = Graph(random_state=random_state)
        graph.from_dict(graph_dict)

    graph_id = uuid.uuid4().hex
    _GRAPHS[graph_id] = _GraphEntry(graph=graph, spec=graph_dict)
    return {"graph_id": graph_id, "echo": _jsonable(graph.to_dict())}


@mcp.tool
def get_options(
    graph_id: str,
    option_node_ids: Optional[list[Any]] = None,
    distribution: bool = True,
    alpha: float = 0.05,
    iters: int = 100,
    random_state: Optional[int] = None,
) -> dict[str, Any]:
    """Expected value (or outcome-distribution statistics) for each of the graph's initial options.

    With ``distribution=True`` each option carries ``mean``, ``max``, ``min``, ``count``,
    ``std``, ``percentiles`` (p5/p25/p50/p75/p95), ``p_loss``, ``var_alpha`` and
    ``cvar_alpha``.

    :param graph_id: Id returned by build_graph.
    :param option_node_ids: Optional list of option node ids to report; omit it for all
        options. Parallel edges to the same destination are keyed ``(node_id,
        occurrence)`` and are matched by their node id here.
    :param distribution: When True, report per-option outcome-distribution statistics.
    :param alpha: Quantile level in [0, 1] for ``var_alpha``/``cvar_alpha``.
    :param iters: Monte Carlo iterations per option (at least 2 with distribution=True).
    :param random_state: Optional seed for this call; the stored graph's own stream is
        left untouched.
    :return: Option id -> statistics dictionary (ids stringified for JSON transport).
    """
    entry = _get_graph(graph_id)
    graph = _reseeded(entry, random_state)
    with _clean_errors():
        result = graph.get_options(iters=iters, distribution=distribution, alpha=alpha)
    return _select_options(result, option_node_ids)


@mcp.tool
def compare(
    graph_id: str,
    option_node_ids: Optional[list[Any]] = None,
    alpha: float = 0.05,
    iters: int = 10000,
    random_state: Optional[int] = None,
) -> dict[str, Any]:
    """Decision report comparing the graph's initial options on value and risk.

    :param graph_id: Id returned by build_graph.
    :param option_node_ids: Optional list of option node ids to compare; omit it for all
        options.
    :param alpha: Quantile level in [0, 1] for ``var_alpha``/``cvar_alpha``.
    :param iters: Iterations per option when the graph falls back to seeded simulation.
    :param random_state: Optional seed for the simulated fallback's dedicated stream.
    :return: ``{"mode": "exact"|"simulated", "options": {...}, "verdicts": {...}}``.
    """
    entry = _get_graph(graph_id)
    with _clean_errors():
        report = entry.graph.compare(
            option_node_ids=option_node_ids,
            alpha=alpha,
            iters=iters,
            random_state=random_state,
            format="dict",
        )
    return cast("dict[str, Any]", _jsonable(report))


@mcp.tool
def simulate(
    graph_id: str,
    iterations: int = 1,
    ruin: bool = False,
    starting_bank: float = 0.0,
    random_state: Optional[int] = None,
) -> dict[str, Any]:
    """Walk the graph ``iterations`` times and return the cumulative bank.

    Each walk samples the start node's payoff, then follows one edge (weighted choice)
    to a terminal node and samples its payoff minus the edge cost. With ``ruin=True``
    the walk stops early — returning 0 — the first time the bank drops to zero or below.

    :param graph_id: Id returned by build_graph.
    :param iterations: Number of walks to accumulate (1 returns a single walk's payoff).
    :param ruin: Stop and return 0 once the bank is exhausted.
    :param starting_bank: Starting value of the bank.
    :param random_state: Optional seed for this call; the stored graph's own stream is
        left untouched.
    :return: ``{"outcome": <cumulative bank after the walks>}``.
    """
    entry = _get_graph(graph_id)
    graph = _reseeded(entry, random_state)
    with _clean_errors():
        outcome = graph.get_outcome(iters=iterations, ruin=ruin, starting_bank=starting_bank)
    return {"outcome": float(outcome)}


@mcp.tool
def analyze_sensitivity(
    graph_id: str,
    parameter_type: str = "edge_weights",
    num_simulations: int = 1000,
    perturbation: float = 0.1,
    max_params: int = 10,
    analysis_seed: Optional[int] = None,
) -> dict[str, Any]:
    """Rank graph parameters by how much perturbing them moves the expected value.

    :param graph_id: Id returned by build_graph.
    :param parameter_type: One of ``edge_weights``, ``costs`` or ``payoffs``.
    :param num_simulations: Monte Carlo simulations per parameter value.
    :param perturbation: Relative perturbation, strictly between 0 and 1 (0.1 = ±10%).
    :param max_params: Maximum number of parameters to analyze.
    :param analysis_seed: Optional seed making the analysis repeatable.
    :return: Report with ``baseline_ev`` and a ranked ``results`` list of per-parameter
        elasticities.
    """
    entry = _get_graph(graph_id)
    with _clean_errors():
        report = entry.graph.analyze_sensitivity(
            parameter_type=parameter_type,
            num_simulations=num_simulations,
            perturbation=perturbation,
            max_params=max_params,
            analysis_seed=analysis_seed,
        )
    return cast("dict[str, Any]", _jsonable(report))


@mcp.tool
def identify_critical_parameters(
    graph_id: str,
    num_simulations: int = 1000,
    perturbation: float = 0.1,
    top_n: int = 5,
    max_params: int = 10,
) -> dict[str, Any]:
    """Identify the most critical parameters across all parameter types.

    :param graph_id: Id returned by build_graph.
    :param num_simulations: Monte Carlo simulations per parameter value.
    :param perturbation: Relative perturbation, strictly between 0 and 1 (0.1 = ±10%).
    :param top_n: Number of top parameters to return.
    :param max_params: Maximum parameters analyzed per parameter type.
    :return: Report with ``baseline_ev`` and ``top_parameters`` ranked by sensitivity.
    """
    entry = _get_graph(graph_id)
    with _clean_errors():
        report = entry.graph.identify_critical_parameters(
            num_simulations=num_simulations,
            perturbation=perturbation,
            top_n=top_n,
            max_params=max_params,
        )
    return cast("dict[str, Any]", _jsonable(report))


@mcp.tool
def export_mermaid(graph_id: str, orientation: str = "LR", max_nodes: int = 50) -> str:
    """Export the graph as a Mermaid flowchart definition.

    :param graph_id: Id returned by build_graph.
    :param orientation: Mermaid direction, e.g. ``LR`` or ``TD``.
    :param max_nodes: Cap on rendered nodes; larger graphs are summarized.
    :return: Mermaid source text for the graph.
    """
    entry = _get_graph(graph_id)
    with _clean_errors():
        mermaid: str = entry.graph.to_mermaid(orientation=orientation, max_nodes=max_nodes)
    return mermaid


def main() -> None:
    """Entry point for the ``petersburg-mcp`` console script (stdio transport)."""
    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    main()
