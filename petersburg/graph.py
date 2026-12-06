"""
.. module:: graph
   :platform: Unix, Windows
   :synopsis:

.. moduleauthor:: Will McGinnis <will@pedalwrencher.com>


"""

import copy
import json
import math
import numbers
import re
from contextlib import contextmanager

import numpy as np

from petersburg.edges import Edge
from petersburg.exceptions import SpecValidationError, ValidationError
from petersburg.nodes import (
    GaussianNode,
    LogNormalNode,
    Node,
    PowerLawNode,
    UniformNode,
    _validate_transition_weights,
    is_numeric_weight,
)

__author__ = "willmcginnis"

JSON_FORMAT = "petersburg-graph"
JSON_VERSION = 1

SENSITIVITY_PARAMETER_TYPES = ("edge_weights", "costs", "payoffs")
_MAX_ANALYSIS_SEED = 2**63
NODE_TYPES = ("fixed", "uniform", "gaussian", "lognormal", "powerlaw")


def validate_sample_count(name, value):
    """
    Reject a sample-count argument that cannot produce a sample.

    Every API that averages over simulated walks needs at least one of them; a zero or
    negative count otherwise reaches aggregation with nothing to aggregate and fails there,
    or produces a ``NaN`` report that looks successful.

    :param name: Argument name, used in the error message
    :param value: Requested number of samples
    :raises ValidationError: If value is not a positive integer
    """

    if not isinstance(value, numbers.Integral) or value <= 0:
        raise ValidationError(f"{name} must be a positive integer, got {value!r}")


def _option_distribution_stats(outcomes, alpha):
    """
    Distribution statistics for one option's simulated per-walk outcome values.

    All statistics live in outcome space, not loss space: ``var_alpha`` is the alpha-quantile
    of the outcomes and ``cvar_alpha`` is the mean of the outcomes at or below that quantile,
    so ``cvar_alpha <= var_alpha`` always holds.

    :param outcomes: Per-walk outcome values for one option
    :param alpha: Quantile level in [0, 1]
    :return: dict of distribution statistics for the outcomes
    """

    samples = np.asarray(outcomes, dtype=float)
    var_alpha = float(np.percentile(samples, alpha * 100.0))
    return {
        "std": float(np.std(samples, ddof=1)),
        "percentiles": {
            "p5": float(np.percentile(samples, 5)),
            "p25": float(np.percentile(samples, 25)),
            "p50": float(np.percentile(samples, 50)),
            "p75": float(np.percentile(samples, 75)),
            "p95": float(np.percentile(samples, 95)),
        },
        "p_loss": float(np.mean(samples < 0)),
        "var_alpha": var_alpha,
        "cvar_alpha": float(np.mean(samples[samples <= var_alpha])),
    }


def _verdict_order(keys):
    """
    Option keys in node-id order, for deterministic verdict tiebreaks.

    Plain node ids sort before ``(node_id, occurrence)`` parallel-option keys at the
    same id. Ids are assumed mutually comparable, as they are wherever node ids are
    sorted elsewhere in the library.

    :param keys: Option keys, node ids or ``(node_id, occurrence)`` pairs
    :return: The keys, sorted smallest node id first
    """

    def sort_key(key):
        return (key[0], key[1]) if isinstance(key, tuple) else (key, 0)

    return sorted(keys, key=sort_key)


def _exact_option_stats(masses, alpha_level):
    """
    One option's payload over its exact outcome distribution, in the
    :meth:`get_options(distribution=True)` schema.

    Every statistic is the population (probability-weighted) analog of the simulated
    one: ``mean``/``std`` over the true distribution, ``percentiles`` by interpolation
    on the CDF, ``p_loss`` the total mass below zero, ``var_alpha`` the interpolated
    alpha-quantile and ``cvar_alpha`` the mean of the mass at or below it. ``count``
    is the number of distinct supported outcomes (a simulated payload's count is the
    number of draws).

    :param masses: Net payoff to probability, keys ascending (as
        :meth:`option_distributions` returns)
    :param alpha_level: Validated quantile level in [0, 1]
    :return: dict of distribution statistics in the get_options schema
    """

    outcomes = np.asarray(list(masses), dtype=float)
    probabilities = np.asarray(list(masses.values()), dtype=float)
    cumulative = np.cumsum(probabilities)
    mean = float(np.dot(probabilities, outcomes))
    boundary = outcomes[np.searchsorted(cumulative, alpha_level, side="right") - 1]
    tail = outcomes <= boundary
    return {
        "mean": mean,
        "max": float(outcomes[-1]),
        "min": float(outcomes[0]),
        "count": len(outcomes),
        "std": float(math.sqrt(max(float(np.dot(probabilities, (outcomes - mean) ** 2)), 0.0))),
        "percentiles": {
            "p5": float(np.interp(0.05, cumulative, outcomes)),
            "p25": float(np.interp(0.25, cumulative, outcomes)),
            "p50": float(np.interp(0.50, cumulative, outcomes)),
            "p75": float(np.interp(0.75, cumulative, outcomes)),
            "p95": float(np.interp(0.95, cumulative, outcomes)),
        },
        "p_loss": float(probabilities[outcomes < 0].sum()),
        "var_alpha": float(np.interp(alpha_level, cumulative, outcomes)),
        "cvar_alpha": float(
            np.dot(probabilities[tail], outcomes[tail]) / probabilities[tail].sum()
        ),
    }


def _payoff_display(spec):
    """
    Human description of a node's payoff model, from its :meth:`_payoff_spec` dict.

    Distributional payoffs show their parameters, never a bare mean: a Gaussian node
    reads ``gaussian(mean=1, std=2)``, so the table cannot present an uncertain payoff
    as a certain one.

    :param spec: Payoff half of a from_dict spec, as :meth:`_payoff_spec` builds
    :return: Short description string of the payoff model
    """

    kind = spec["type"]
    if kind == "fixed":
        return f"fixed({spec['payoff']:g})"
    if kind == "uniform":
        return f"uniform({spec['min_payoff']:g}..{spec['max_payoff']:g})"
    if kind == "gaussian":
        return f"gaussian(mean={spec['mean']:g}, std={spec['std']:g})"
    if kind == "lognormal":
        return f"lognormal(mu={spec['mu']:g}, sigma={spec['sigma']:g})"
    return f"powerlaw(scale={spec['scale']:g}, alpha={spec['alpha']:g})"


@contextmanager
def _perturbed_edge_weight(edge, edge_index, weight):
    """Temporarily install a transition weight, restoring the original on exit."""
    outcomes = edge.from_node.outcomes
    original_outcome = outcomes[edge_index]
    try:
        outcomes[edge_index] = (edge, weight)
        yield
    finally:
        outcomes[edge_index] = original_outcome


@contextmanager
def _perturbed_edge_cost(edge, cost):
    """Temporarily install an edge cost, restoring the original on exit."""
    original_cost = edge.cost
    try:
        edge.cost = cost
        yield
    finally:
        edge.cost = original_cost


@contextmanager
def _common_random_numbers(nodes, seed):
    """
    Temporarily point every node at one freshly seeded generator, restoring each
    node's original generator on exit.

    Nodes hold a reference to whichever generator they were built with, so swapping
    ``Graph.rng`` alone would not re-point them; the swap has to happen per node.

    :param nodes: Nodes to re-point for the duration of the block
    :param seed: Seed for the generator every node shares inside the block
    """
    rng = np.random.default_rng(seed)
    originals = [(node, node.rng) for node in nodes]
    try:
        for node in nodes:
            node.rng = rng
        yield
    finally:
        for node, original in originals:
            node.rng = original


class Graph:
    """
    A graph holds a heirarchy of nodes and edges with payoffs and costs.

    Example:

    >>> from petersburg import Graph
    >>> g = Graph(random_state=42)
    >>> _ = g.from_dict({
    ...     1: {"payoff": 0, "after": []},
    ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 3}]},
    ... })
    >>> g.get_outcome()
    7

    This represents a decision with one outcome. The starting point (of which there
    can only be one) is represented by an empty list in the 'after' key of a node.

    :param random_state: Optional integer seed or ``numpy.random.Generator`` used for
        edge selection and stochastic node payoffs.
    """

    def __init__(self, random_state=None):
        # None until from_dict/from_adj_matrix builds a model; methods that need one check or rely on it
        self.start_node: Node = None  # type: ignore[assignment]
        self.rng = None if random_state is None else np.random.default_rng(random_state)

    def from_dict(self, d):
        """
        Assembles a graph from a dictionary of nodes and their dependencies. Assumes, directed acyclic and with one
        starting node.  Each node has a payoff, each edge has a cost, and each edge has a weight which corresponds to
        likelyhood of being traversed.

        Nodes can be specified with different types using the 'type' key:
        - 'fixed' or omitted: Node with fixed payoff (default)
        - 'uniform': UniformNode with 'min_payoff' and 'max_payoff'
        - 'gaussian': GaussianNode with 'mean' and 'std'
        - 'lognormal': LogNormalNode with 'mu' and 'sigma'
        - 'powerlaw': PowerLawNode with 'scale' and 'alpha'

        Any node may also set ``"decision": True``: the decision-maker, not a weighted draw,
        chooses its outgoing edge (its edge weights are ignored). Graphs holding decision nodes
        must be resolved with :meth:`optimal_policy` and :meth:`apply_policy` before they are
        evaluated or simulated.

        A node may also set ``"transition_alpha"``: a sequence of positive Dirichlet
        concentrations, one per outgoing edge, making its transition weights posterior-sampled
        (one joint draw per walk step). See :meth:`set_transition_distribution`.

        :param d:
        :raises SpecValidationError: If the specification is not a dict of node specs, references
            unknown nodes, contains a cycle, or does not have exactly one starting node
        :return:
        """

        if not isinstance(d, dict):
            raise SpecValidationError(
                f"from_dict expects a dict of node specs keyed by node id, got {type(d).__name__}"
            )

        node_types = {}
        for node_id, node_spec in d.items():
            if not isinstance(node_spec, dict):
                raise SpecValidationError(
                    f"Node {node_id} spec must be a dict, got {type(node_spec).__name__}"
                )
            node_type = node_spec.get("type", "fixed").lower()
            if node_type not in NODE_TYPES:
                accepted = ", ".join(repr(name) for name in NODE_TYPES)
                raise SpecValidationError(
                    f"Node {node_id} has unrecognized type {node_type!r}; "
                    f"accepted types are: {accepted}"
                )
            node_types[node_id] = node_type
            if not isinstance(node_spec.get("decision", False), bool):
                raise SpecValidationError(
                    f"Node {node_id} 'decision' must be a bool, got "
                    f"{type(node_spec['decision']).__name__}"
                )

        successors: dict = {node_id: [] for node_id in d}
        for node_id, node_spec in d.items():
            for edge in node_spec["after"]:
                predecessor_id = edge["node_id"]
                if predecessor_id not in d:
                    raise SpecValidationError(
                        f"Node {node_id} lists unknown predecessor node_id {predecessor_id} "
                        f"in its 'after' list"
                    )
                successors[predecessor_id].append(node_id)

        visiting = set()
        visited = set()

        def visit(node_id, path):
            if node_id in visiting:
                cycle_start = path.index(node_id)
                cycle = path[cycle_start:] + [node_id]
                cycle_description = " -> ".join(str(item) for item in cycle)
                raise SpecValidationError(f"Graph contains a cycle: {cycle_description}")
            if node_id in visited:
                return

            visiting.add(node_id)
            path.append(node_id)
            for successor_id in successors[node_id]:
                visit(successor_id, path)
            path.pop()
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in d:
            visit(node_id, [])

        # here we iterate through the dictionary and instantiate all of the node objects specified. One of them (and
        # exactly one of them), should be after nothing, and is the starting node, the rest go into a node list. Edges
        # are handled later.
        node = None
        node_list = {}
        for key in d:
            # Create the appropriate node type based on the 'type' key
            node_spec = d[key]
            node_type = node_types[key]

            new_node: Node
            if node_type == "uniform":
                new_node = UniformNode(
                    key,
                    node_spec.get("min_payoff", 0),
                    node_spec.get("max_payoff", 0),
                    rng=self.rng,
                )
            elif node_type == "gaussian":
                new_node = GaussianNode(
                    key, node_spec.get("mean", 0), node_spec.get("std", 1), rng=self.rng
                )
            elif node_type == "lognormal":
                new_node = LogNormalNode(
                    key, node_spec.get("mu", 0), node_spec.get("sigma", 1), rng=self.rng
                )
            elif node_type == "powerlaw":
                new_node = PowerLawNode(
                    key, node_spec.get("scale", 1), node_spec.get("alpha", 2), rng=self.rng
                )
            else:  # fixed
                new_node = Node(key, payoff=node_spec.get("payoff", 0), rng=self.rng)

            new_node.is_decision = node_spec.get("decision", False)

            if not node_spec["after"]:
                if node is not None:
                    raise SpecValidationError("Graph cannot have more than one starting node.")
                node = new_node
                node_list.update({key: new_node})
            else:
                node_list.update({key: new_node})

        if node is None:
            raise SpecValidationError(
                "Dict must contain a starting node (empty list for after key)"
            )

        # now that we have a node list, we want to iterate through all of the other nodes, and then through the after
        # list specified for each, and add the connections that create the graph.
        for key in d:
            for edge in d[key]["after"]:
                node_list[edge["node_id"]].add_outcome(
                    node_list[key], cost=edge.get("cost", 0), weight=edge.get("weight", 1)
                )

        # transition distributions are attached once each node's outgoing edges exist,
        # so the alpha length is validated against the real edge count
        for key in d:
            if "transition_alpha" in d[key]:
                node_list[key].set_transition_distribution(d[key]["transition_alpha"])

        # Keep the existing graph intact until the complete specification has been accepted.
        self.start_node = node

        return self

    def to_dict(self):
        """
        Serializes the graph to a dictionary in the exact format :meth:`from_dict` consumes.

        ``Graph(random_state=s).from_dict(g.to_dict())`` rebuilds an equivalent graph, and for
        any graph carrying numeric transition weights, edge costs, and fixed or
        distribution-based payoffs the round trip is exact:
        ``Graph().from_dict(g.to_dict()).to_dict() == g.to_dict()``.

        Nodes are emitted with the start node first, then in ascending node id order, and each
        node's ``after`` list is ordered deterministically, so repeated exports of the same
        graph produce equal dicts.

        Example:

        >>> from petersburg import Graph
        >>> g = Graph(random_state=42)
        >>> _ = g.from_dict({
        ...     1: {"payoff": 0, "after": []},
        ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 3}]},
        ... })
        >>> g.to_dict() == {
        ...     1: {"type": "fixed", "payoff": 0, "after": []},
        ...     2: {
        ...         "type": "fixed",
        ...         "payoff": 10,
        ...         "after": [{"node_id": 1, "cost": 3, "weight": 1}],
        ...     },
        ... }
        True

        Estimator-object weights are NOT round-trippable: a dict spec has nowhere to carry a
        fitted classifier. Serializing a graph whose edges carry classifier weights raises
        :class:`ValidationError`; rebuild such graphs with numeric weights and attach the
        classifiers (``add_outcome``) to the rebuilt graph after :meth:`from_dict`.

        :return: dict of node specs keyed by node id, in :meth:`from_dict` format
        :raises ValidationError: If the graph has no start node, or any edge carries an
            estimator-object transition weight
        """

        if self.start_node is None:
            raise ValidationError(
                "to_dict requires a built graph; call from_dict() or from_adj_matrix() first"
            )

        spec = {}
        for node in self._stable_node_order():
            node_spec = self._payoff_spec(node)
            if node.is_decision:
                node_spec["decision"] = True
            if node.transition_alpha is not None:
                node_spec["transition_alpha"] = [
                    float(concentration) for concentration in node.transition_alpha
                ]
            node_spec["after"] = [
                {
                    "node_id": edge.from_node.node_id,
                    "cost": edge.cost,
                    "weight": self._serialization_weight(edge),
                }
                for edge in sorted(
                    (e for e in self.edge_list() if e.to_node is node),
                    key=self._stable_edge_sort_key,
                )
            ]
            spec[node.node_id] = node_spec

        return spec

    def to_json(self, indent=None):
        """
        Serializes the graph to a JSON string that :meth:`from_json` reads back.

        Unlike ``json.dumps(g.to_dict())``, nodes are emitted as a list, so integer ids stay
        integers instead of becoming string object keys, and NumPy scalars are written as
        plain numbers. The output is deterministic for a given graph.

        The encoding is ``{"format": "petersburg-graph", "version": 1, "nodes": [...]}``
        where each node holds its ``id``, ``type``, payoff parameters and ``after`` list.
        Random state is not stored and no file is written.

        :param indent: passed to :func:`json.dumps`
        :return: the JSON text
        :raises ValidationError: If the graph has no start node, a node id is not an ``int``
            or ``str``, an edge carries a classifier weight, or a value is not finite
        """
        nodes = []
        for node_id, node_spec in self.to_dict().items():
            entry = {"id": self._json_id(node_id)}
            for key, value in node_spec.items():
                if key == "after":
                    entry[key] = [
                        {
                            "node_id": self._json_id(edge["node_id"]),
                            "cost": self._json_number(edge["cost"]),
                            "weight": self._json_number(edge["weight"]),
                        }
                        for edge in value
                    ]
                else:
                    entry[key] = value if key == "type" else self._json_number(value)
            nodes.append(entry)
        document = {"format": JSON_FORMAT, "version": JSON_VERSION, "nodes": nodes}
        try:
            return json.dumps(document, indent=indent, allow_nan=False)
        except ValueError as exc:
            raise ValidationError(f"Cannot serialize the graph to JSON: {exc}") from exc

    def from_json(self, text):
        """
        Rebuilds the graph from text produced by :meth:`to_json`.

        The decoded nodes are handed to :meth:`from_dict`, so its validation applies and a
        failed load leaves any existing ``start_node`` untouched.

        :param text: JSON text in the ``petersburg-graph`` format, version 1
        :return: this graph, rebuilt from ``text``
        :raises ValidationError: If the text is not valid JSON, the ``format`` or ``version``
            is unknown, or the node list is malformed
        """
        try:
            document = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"from_json requires valid JSON text: {exc}") from exc
        if not isinstance(document, dict) or document.get("format") != JSON_FORMAT:
            raise ValidationError(f"from_json expects a document with format {JSON_FORMAT!r}")
        if document.get("version") != JSON_VERSION or isinstance(document.get("version"), bool):
            raise ValidationError(
                f"Unsupported {JSON_FORMAT} version {document.get('version')!r}; "
                f"this release reads version {JSON_VERSION}"
            )
        nodes = document.get("nodes")
        if not isinstance(nodes, list):
            raise ValidationError("from_json expects 'nodes' to be a list")

        spec = {}
        for entry in nodes:
            if not isinstance(entry, dict) or "id" not in entry:
                raise ValidationError("Every node in 'nodes' must be an object with an 'id'")
            node_id = self._json_id(entry["id"])
            if node_id in spec:
                raise ValidationError(f"Duplicate node id {node_id!r} in 'nodes'")
            node_spec = {key: value for key, value in entry.items() if key != "id"}
            for edge in node_spec.get("after", []):
                if isinstance(edge, dict) and "node_id" in edge:
                    self._json_id(edge["node_id"])
            spec[node_id] = node_spec
        return self.from_dict(spec)

    @staticmethod
    def _json_id(node_id):
        """Return a JSON-safe node id: ``int`` and ``str`` only (NumPy integers become ``int``)."""
        if isinstance(node_id, np.integer):
            return int(node_id)
        if isinstance(node_id, (int, str)) and not isinstance(node_id, bool):
            return node_id
        raise ValidationError(
            f"Node id {node_id!r} has type {type(node_id).__name__}; JSON models support "
            "only int and str ids"
        )

    @staticmethod
    def _json_number(value):
        """Convert NumPy scalars to the equivalent Python number."""
        return value.item() if isinstance(value, np.generic) else value

    @staticmethod
    def _payoff_spec(node):
        """
        Build the payoff half of a node's from_dict spec: the ``type`` key plus the
        parameters from_dict reads back for that type.

        :param node: The node to spec
        :return: dict with the type key and payoff parameters, no ``after`` list yet
        """
        if isinstance(node, UniformNode):
            return {
                "type": "uniform",
                "min_payoff": node.min_payoff,
                "max_payoff": node.max_payoff,
            }
        if isinstance(node, GaussianNode):
            return {"type": "gaussian", "mean": node.mean, "std": node.std}
        if isinstance(node, LogNormalNode):
            return {"type": "lognormal", "mu": node.mu, "sigma": node.sigma}
        if isinstance(node, PowerLawNode):
            return {"type": "powerlaw", "scale": node.scale, "alpha": node.alpha}
        return {"type": "fixed", "payoff": node.payoff}

    @staticmethod
    def _serialization_weight(edge):
        """
        Return the numeric transition weight to serialize for an edge.

        Estimator-object weights have no dict-spec representation, so they are rejected
        here rather than silently dropped or serialized by reference.

        :param edge: The edge to weight
        :return: The edge's numeric transition weight
        :raises ValidationError: If the edge's weight is an estimator object
        """
        found = Graph._numeric_weight(edge)
        if found is None:
            raise ValidationError(
                f"Cannot serialize the edge from node {edge.from_node.node_id} to node "
                f"{edge.to_node.node_id}: its transition weight is an estimator object, and "
                "estimator-object weights cannot round-trip through a dict spec. Rebuild the "
                "graph with numeric weights, or attach classifiers to the rebuilt graph "
                "after from_dict()."
            )
        return found[1]

    def from_adj_matrix(self, A, labels=None, clf_matrix=None):
        """
        Takes in a numpy adjacency matrix and forms a petersburg graph from it.

        The matrix is of type [row -> col]: a nonzero, non-NaN entry A[r, c] creates an edge
        from node r to node c, whose weight is A[r, c] normalized by the sum of row r. A
        synthetic root node with id -1 is injected and becomes the graph's start node,
        connecting to every node that has no predecessors.

        So ``A[0, 1] = 1`` builds the chain -1 -> 0 -> 1.

        Every column of ``A`` becomes a node, so a matrix may declare several predecessor-free
        nodes and they all become children of the synthetic root. A node the matrix declares
        with neither incoming nor outgoing edges is included too, as a zero-weight child of the
        root; a zero weight beside a positive one is valid and simply never selected.

        :param A: square, real, non-negative array-like of transition counts or weights, where
            a nonzero, non-NaN ``A[r, c]`` is an edge r -> c and ``NaN`` marks an absent edge
        :param labels: retained for backward compatibility and ignored. It no longer affects
            construction: every column of ``A`` is included in the graph regardless.
        :param clf_matrix: optional matrix of per-transition classifiers; a non-None
            ``clf_matrix[r][c]`` replaces the numeric weight of edge r -> c with that
            classifier, whose ``predict_proba`` is resolved at simulation time
        :return: this graph, rebuilt from ``A``
        """

        A = np.asarray(A)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValidationError("Adjacency matrix must be a two-dimensional square array")
        if not np.issubdtype(A.dtype, np.number) or np.issubdtype(A.dtype, np.complexfloating):
            raise ValidationError("Adjacency matrix entries must be real numeric values")
        if np.any(np.isinf(A)):
            raise ValidationError("Adjacency matrix entries must be finite or NaN")
        if np.any(A < 0):
            raise ValidationError("Adjacency matrix entries must be non-negative")

        dict_spec: dict = {}
        for c_idx in range(A.shape[1]):
            after = []
            for r_idx in range(A.shape[0]):
                if A[r_idx, c_idx] != 0.0 and not np.isnan(A[r_idx, c_idx]):
                    row_sum: float = np.nansum(A[r_idx, :])
                    if row_sum != 0.0:
                        weight = A[r_idx, c_idx] / row_sum
                    else:
                        weight = 0.0
                    try:
                        clf = clf_matrix[r_idx][c_idx]
                        if clf is not None:
                            after.append(
                                {
                                    "node_id": r_idx,
                                    "cost": 0,
                                    "weight": clf,
                                    "_weight": weight,
                                    "_cnt": A[r_idx, c_idx],
                                }
                            )
                        else:
                            after.append(
                                {
                                    "node_id": r_idx,
                                    "cost": 0,
                                    "weight": weight,
                                    "_weight": weight,
                                    "_cnt": A[r_idx, c_idx],
                                }
                            )
                    except (IndexError, TypeError):
                        after.append(
                            {
                                "node_id": r_idx,
                                "cost": 0,
                                "weight": weight,
                                "_weight": weight,
                                "_cnt": A[r_idx, c_idx],
                            }
                        )

            dict_spec[c_idx] = {"payoff": 0, "after": after}

        # add in root node (super hacky)
        dict_spec[-1] = {"after": [], "payoff": 0}
        for k in dict_spec.keys():
            if k != -1 and len(dict_spec[k].get("after", [])) == 0:
                # the weight is the sum of all _cnt values that follow this node
                weight = 0
                for node in dict_spec.keys():
                    for a in dict_spec[node].get("after", []):
                        if a.get("node_id", None) == k:
                            weight += a.get("_cnt", 0)

                dict_spec[k]["after"] = [{"node_id": -1, "weight": weight, "cost": 0}]

        return self.from_dict(dict_spec)

    def set_transition_distribution(self, node_id, alpha):
        """
        Make a node's transition weights posterior-sampled with a joint Dirichlet.

        Each walk step that reaches ``node_id`` draws one weight vector from
        ``Dirichlet(alpha)`` — one draw for the node, never an independent posterior per
        edge — and picks among its outgoing edges by it. ``alpha`` supplies one positive
        concentration per outgoing edge, in outcome order; larger concentrations
        concentrate the draw around the normalized point weights ``alpha / sum(alpha)``,
        so a large ``alpha`` reproduces the fixed-weight graph's behavior. The static
        weights on the node's edges are kept for serialization and exact analysis but are
        not sampled while the distribution is attached.

        Sampling uses the graph's shared generator (the ``random_state`` passed to the
        constructor), so seeded graphs stay reproducible. Nothing is cached: every walk
        step draws fresh.

        :param node_id: id of the node whose outgoing weights become Dirichlet-sampled
        :param alpha: sequence of positive concentrations, one per outgoing edge
        :return: this graph
        :raises ValidationError: If the graph is unbuilt, ``node_id`` is unknown, or
            ``alpha`` does not supply one finite positive concentration per outgoing edge
        """

        if self.start_node is None:
            raise ValidationError(
                "set_transition_distribution requires a built graph; call from_dict() "
                "or from_adj_matrix() first"
            )

        for node in self._stable_node_order():
            if node.node_id == node_id:
                node.set_transition_distribution(alpha)
                return self

        raise ValidationError(
            f"Node {node_id!r} is not in the graph; set_transition_distribution requires "
            "the id of a built node"
        )

    def _require_no_decisions(self, caller):
        """Reject graphs that still contain decision nodes; they must be resolved first."""
        if self.start_node is None:
            return  # type: ignore[unreachable]
        unresolved = [n.node_id for n in self._stable_node_order() if n.is_decision]
        if unresolved:
            raise ValidationError(
                f"{caller} cannot evaluate a graph with unresolved decision nodes "
                f"{unresolved!r}; use optimal_policy() to find the best choices and "
                "apply_policy() to build a graph with those choices fixed"
            )

    def optimal_policy(self):
        """
        Exact optimal choice at every decision node, by backward induction over the DAG.

        A node marked ``"decision": True`` lets the decision-maker pick its outgoing edge; its
        edge weights are ignored. At a decision node the value is its mean payoff plus the
        best ``EV(child) - cost`` over its edges, and ties go to the earliest edge in outcome
        order. Chance nodes use the :meth:`expected_value` recurrence. Every decision node
        structurally reachable from the start node appears in the policy (including below
        zero-weight chance branches) except decision nodes with no outgoing edges. Each
        choice is keyed by the destination node id, or ``(node_id, occurrence)`` for the
        second and later parallel edges, as in :meth:`get_options`.

        >>> from petersburg import Graph
        >>> g = Graph().from_dict({
        ...     1: {"decision": True, "after": []},
        ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 2}]},
        ...     3: {"payoff": 4, "after": [{"node_id": 1}]},
        ... })
        >>> g.optimal_policy()
        {'value': 8.0, 'policy': {1: 2}}

        :return: ``{"value": float, "policy": {node_id: chosen destination}}``
        :raises ValidationError: If the graph is unbuilt, a decision node's edge carries a
            classifier weight, a chance node has classifier or invalid weights, a payoff mean
            is infinite, or a value is not finite
        """
        if self.start_node is None:
            raise ValidationError(
                "optimal_policy requires a built graph; call from_dict() or from_adj_matrix() first"
            )

        memo: dict = {}
        policy: dict = {}

        def visit(node):
            if node in memo:
                return memo[node]
            choices = node.outcomes
            for edge, weight in choices:
                if not is_numeric_weight(weight):
                    which = "decision node's" if node.is_decision else "classifier-weighted"
                    raise ValidationError(
                        f"Node {node.node_id} has a {which} edge to node "
                        f"{edge.to_node.node_id} with a classifier weight; optimal_policy "
                        "requires numeric transition weights"
                    )
            value = self._mean_payoff(node)
            if choices and node.is_decision:
                best_value = -math.inf
                best_key = None
                for key, (edge, _) in zip(self._outcome_keys(node), choices):
                    option = visit(edge.to_node) - edge.cost
                    if best_key is None or option > best_value:
                        best_value, best_key = option, key
                value += best_value
                policy[node.node_id] = best_key
            elif choices:
                total = _validate_transition_weights(node.node_id, choices)
                for edge, weight in choices:
                    child = visit(edge.to_node)
                    if weight > 0:
                        value += (weight / total) * (child - edge.cost)
            memo[node] = value
            return value

        result = float(visit(self.start_node))
        if not math.isfinite(result):
            raise ValidationError(f"optimal_policy value is not finite ({result!r})")
        return {"value": result, "policy": policy}

    def apply_policy(self, policy):
        """
        Return a NEW graph in which every decision node follows ``policy``.

        Each decision node becomes a chance node whose chosen edge has weight 1 and whose other
        edges have weight 0, so :meth:`expected_value`, :meth:`variance`,
        :meth:`outcome_distribution`, :meth:`exact_sensitivity` and the simulators work on it.
        This graph is not modified. The new graph shares this graph's random generator.

        :param policy: The ``"policy"`` dict from :meth:`optimal_policy` (or a hand-written
            one in the same format)
        :return: A new :class:`Graph` without decision nodes
        :raises ValidationError: If the graph is unbuilt, ``policy`` is not a dict, a decision
            node with outgoing edges has no entry, an entry names a node that is not such a
            decision node, or a choice is not one of the node's option keys
        """
        if self.start_node is None:
            raise ValidationError(
                "apply_policy requires a built graph; call from_dict() or from_adj_matrix() first"
            )
        if not isinstance(policy, dict):
            raise ValidationError(f"policy must be a dict, got {type(policy).__name__}")

        nodes = self._stable_node_order()
        deciders = {n.node_id: n for n in nodes if n.is_decision and n.outcomes}
        missing = [node_id for node_id in deciders if node_id not in policy]
        if missing:
            raise ValidationError(f"policy has no choice for decision nodes {missing!r}")
        for node_id, choice in policy.items():
            if node_id not in deciders:
                raise ValidationError(
                    f"policy names node {node_id!r}, which is not a decision node"
                )
            if choice not in self._outcome_keys(deciders[node_id]):
                raise ValidationError(
                    f"policy choice {choice!r} is not an option of decision node {node_id!r}; "
                    f"options are {self._outcome_keys(deciders[node_id])!r}"
                )

        clones = {}
        for node in nodes:
            clone = copy.copy(node)
            clone.outcomes = []
            clone.is_decision = False
            clones[node] = clone
        for node in nodes:
            keys = self._outcome_keys(node) if node.is_decision else None
            for position, (edge, weight) in enumerate(node.outcomes):
                if keys is not None:
                    weight = 1 if keys[position] == policy[node.node_id] else 0
                clones[node].outcomes.append(
                    (Edge(clones[node], clones[edge.to_node], cost=edge.cost), weight)
                )

        applied = Graph()
        applied.rng = self.rng
        applied.start_node = clones[self.start_node]
        return applied

    def expected_value(self):
        """
        Exact expected net outcome of :meth:`get_outcome`, computed without simulation.

        One memoized pass over the DAG evaluates
        ``EV(n) = E[payoff(n)] + sum_i p_i * (EV(child_i) - cost_i)`` with
        ``p_i = w_i / sum(w)``. Payoff means are the fixed ``payoff``, ``(min+max)/2`` for
        uniform, ``mean`` for Gaussian, ``exp(mu + sigma**2/2)`` for log-normal and
        ``scale*alpha/(alpha-1)`` for power-law nodes.

        Example:

        >>> from petersburg import Graph
        >>> g = Graph().from_dict({
        ...     1: {"payoff": 0, "after": []},
        ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 2, "weight": 3}]},
        ...     3: {"payoff": 0, "after": [{"node_id": 1, "weight": 1}]},
        ... })
        >>> g.expected_value()
        6.0

        :return: float expected net payoff of one walk from the start node
        :raises ValidationError: If the graph is unbuilt, any edge carries a classifier
            weight, any node carries a Dirichlet transition distribution, a power-law node
            has ``alpha <= 1`` (infinite mean), transition weights are invalid, or the
            result is not finite
        """

        visit = self._exact_visitor("expected_value")
        result = float(visit(self.start_node))
        if not math.isfinite(result):
            raise ValidationError(f"expected_value is not finite ({result!r})")
        return result

    def _exact_visitor(self, caller):
        """Memoized ``EV(node)`` function shared by :meth:`expected_value` and :meth:`expected_options`."""

        if self.start_node is None:
            raise ValidationError(
                f"{caller} requires a built graph; call from_dict() or from_adj_matrix() first"
            )
        self._require_no_decisions(caller)

        memo: dict = {}

        def visit(node):
            if node in memo:
                return memo[node]
            choices = node.outcomes
            for edge, weight in choices:
                if not is_numeric_weight(weight):
                    raise ValidationError(
                        f"Node {node.node_id} has a classifier-weighted edge to node "
                        f"{edge.to_node.node_id}; {caller} requires numeric transition weights"
                    )
            if node.transition_alpha is not None:
                raise ValidationError(
                    f"Node {node.node_id} has a Dirichlet transition distribution; {caller} "
                    "requires fixed transition weights"
                )
            value = self._mean_payoff(node)
            if choices:
                total = _validate_transition_weights(node.node_id, choices)
                for edge, weight in choices:
                    if weight > 0:
                        value += (weight / total) * (visit(edge.to_node) - edge.cost)
            memo[node] = value
            return value

        return visit

    def expected_options(self):
        """
        Exact expected value of each start-node option, computed without simulation.

        Returns the keys of :meth:`get_options` (``node_id``, or ``(node_id, occurrence)``
        for parallel options), each mapped to ``E[start payoff] + EV(child) - edge.cost``,
        the quantity ``get_options`` estimates by simulation. Transition weights out of the
        start node do not affect these values.

        Example:

        >>> from petersburg import Graph
        >>> g = Graph().from_dict({
        ...     1: {"payoff": 1, "after": []},
        ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 2}]},
        ...     3: {"payoff": 4, "after": [{"node_id": 1}]},
        ... })
        >>> g.expected_options()
        {2: 9.0, 3: 5.0}

        :return: dict mapping option keys to float expected net payoffs
        :raises ValidationError: Under the same conditions as :meth:`expected_value`, for any
            part of the graph below the start node's first edges, or if a value is not finite
        """

        visit = self._exact_visitor("expected_options")
        start_mean = self._mean_payoff(self.start_node)
        options = {}
        for key, (edge, _) in zip(self._option_keys(), self.start_node.outcomes):
            value = float(start_mean + visit(edge.to_node) - edge.cost)
            if not math.isfinite(value):
                raise ValidationError(
                    f"expected_options value for option {key!r} is not finite ({value!r})"
                )
            options[key] = value
        return options

    def _exact_pmf_visitor(self, name, max_outcomes, skip_start_total=False):
        """Validate the whole model and return a call-local memoized downstream PMF visitor."""
        if (
            isinstance(max_outcomes, bool)
            or not isinstance(max_outcomes, numbers.Integral)
            or max_outcomes <= 0
        ):
            raise ValidationError(
                f"max_outcomes must be a positive integer excluding bool, got {max_outcomes!r}"
            )
        if self.start_node is None:
            raise ValidationError(f"{name} requires a built graph")
        self._require_no_decisions(name)

        def finite_real(value, description):
            try:
                valid = isinstance(value, numbers.Real) and math.isfinite(value)
            except (TypeError, OverflowError):
                valid = False
            if not valid:
                raise ValidationError(f"{description} must be a finite real number, got {value!r}")

        totals = {}
        for node in self.node_list():
            if type(node) is not Node:
                raise ValidationError(
                    f"Node {node.node_id} has unsupported type {type(node).__name__}; "
                    f"{name} requires fixed payoff nodes"
                )
            finite_real(node.payoff, f"Node {node.node_id} payoff")
            for edge, weight in node.outcomes:
                finite_real(edge.cost, f"Edge {node.node_id} to {edge.to_node.node_id} cost")
                if not is_numeric_weight(weight):
                    raise ValidationError(
                        f"Node {node.node_id} has unsupported classifier or non-numeric weight; "
                        f"{name} requires numeric transition weights"
                    )
            if node.transition_alpha is not None:
                raise ValidationError(
                    f"Node {node.node_id} has a Dirichlet transition distribution; {name} "
                    "requires fixed transition weights"
                )
            if node.outcomes and not (node is self.start_node and skip_start_total):
                try:
                    totals[node] = _validate_transition_weights(node.node_id, node.outcomes)
                except OverflowError as exc:
                    raise ValidationError(
                        f"Node {node.node_id} has invalid transition weights"
                    ) from exc

        memo: dict[Node, dict[float, float]] = {}

        def visit(node):
            if node in memo:
                return memo[node]
            distribution = {}
            if not node.outcomes:
                distribution[node.payoff] = 1.0
            else:
                for edge, weight in node.outcomes:
                    if weight == 0:
                        continue
                    probability = weight / totals[node]
                    for outcome, mass in visit(edge.to_node).items():
                        shifted = outcome + node.payoff - edge.cost
                        finite_real(shifted, f"Node {node.node_id} shifted outcome")
                        distribution[shifted] = distribution.get(shifted, 0.0) + probability * mass
                        if len(distribution) > max_outcomes:
                            raise ValidationError(
                                f"Node {node.node_id} outcome support exceeds max_outcomes={max_outcomes}"
                            )
            memo[node] = distribution
            return distribution

        return visit

    def option_distributions(self, max_outcomes=10000):
        """
        Exact outcome distribution of each start-node option, without draws or RNG changes.

        Returns the keys of :meth:`get_options` (``node_id``, or ``(node_id, occurrence)``
        for parallel options), each mapped to a ``{net payoff: probability}`` dict with
        ascending keys. Each distribution is the start payoff plus the forced first edge's
        cost plus the downstream :meth:`outcome_distribution` of the child, so its mean
        equals the matching :meth:`expected_options` value. Transition weights out of the
        start node do not affect which options are returned. Restrictions, validation and
        the per-node ``max_outcomes`` support cap are those of :meth:`outcome_distribution`,
        and the cap also bounds each option's distribution.

        >>> from petersburg import Graph
        >>> g = Graph().from_dict({
        ...     1: {"payoff": 5, "after": []},
        ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 2}]},
        ...     3: {"payoff": -4, "after": [{"node_id": 1, "cost": 3}]},
        ... })
        >>> g.option_distributions()
        {2: {13: 1.0}, 3: {-2: 1.0}}

        :param max_outcomes: Positive integer support cap (bool is excluded)
        :return: dict mapping option keys to dicts of net payoff to probability; empty for
            a terminal start node
        :raises ValidationError: Under the same conditions as :meth:`outcome_distribution`
        """
        visit = self._exact_pmf_visitor("option_distributions", max_outcomes, skip_start_total=True)
        start = self.start_node
        options = {}
        for key, (edge, _) in zip(self._option_keys(), start.outcomes):
            distribution: dict = {}
            for outcome, mass in visit(edge.to_node).items():
                shifted = outcome + start.payoff - edge.cost
                if not (isinstance(shifted, numbers.Real) and math.isfinite(shifted)):
                    raise ValidationError(
                        f"Option {key!r} shifted outcome must be a finite real number, got {shifted!r}"
                    )
                distribution[shifted] = distribution.get(shifted, 0.0) + mass
                if len(distribution) > max_outcomes:
                    raise ValidationError(
                        f"Option {key!r} outcome support exceeds max_outcomes={max_outcomes}"
                    )
            options[key] = dict(sorted(distribution.items()))
        return options

    def option_statistics(self, alpha=0.05, max_outcomes=10000):
        """
        Exact probability-weighted risk summary of each start-node option.

        Returns the keys of :meth:`option_distributions`, each mapped to a dict with ``mean``,
        ``std`` (population standard deviation), ``p_loss`` (probability of a negative net
        payoff), ``var_alpha`` and ``cvar_alpha``. Everything is derived from one
        :meth:`option_distributions` call, so its restrictions, support cap and errors apply.

        ``var_alpha`` is the smallest supported outcome whose cumulative probability reaches
        ``alpha`` (``alpha=0`` gives the minimum, ``alpha=1`` the maximum), a discrete quantile
        rather than the interpolated percentile of :meth:`get_options`. ``cvar_alpha`` is the
        probability-weighted mean of all outcomes at or below ``var_alpha``, including the
        whole boundary atom (not a fractional-mass expected shortfall), so
        ``cvar_alpha <= var_alpha``. Both are in outcome space.

        >>> from petersburg import Graph
        >>> g = Graph().from_dict({
        ...     1: {"after": []},
        ...     2: {"after": [{"node_id": 1}]},
        ...     3: {"payoff": -10, "after": [{"node_id": 2, "weight": 1}]},
        ...     4: {"payoff": 2, "after": [{"node_id": 2, "weight": 3}]},
        ... })
        >>> g.option_statistics(alpha=0.5)[2]["cvar_alpha"]
        -1.0

        :param alpha: Quantile level, a finite real in [0, 1] (bool is excluded)
        :param max_outcomes: Positive integer support cap, as in :meth:`option_distributions`
        :return: dict mapping option keys to dicts of floats; empty for a terminal start node
        :raises ValidationError: If alpha is invalid (checked before any distribution is
            computed), or under the conditions of :meth:`option_distributions`
        """
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, numbers.Real)
            or not math.isfinite(alpha)
            or not 0 <= float(alpha) <= 1
        ):
            raise ValidationError(f"alpha must be a finite real number in [0, 1], got {alpha!r}")
        alpha_level = float(alpha)

        statistics = {}
        for key, masses in self.option_distributions(max_outcomes=max_outcomes).items():
            outcomes = list(masses)  # ascending
            mean = sum(x * p for x, p in masses.items())
            variance = sum(p * (x - mean) ** 2 for x, p in masses.items())
            cumulative = 0.0
            var_alpha = outcomes[-1]
            for x in outcomes:
                cumulative += masses[x]
                if cumulative >= alpha_level:
                    var_alpha = x
                    break
            tail = [(x, p) for x, p in masses.items() if x <= var_alpha]
            statistics[key] = {
                "mean": float(mean),
                "std": math.sqrt(variance),
                "p_loss": float(sum(p for x, p in masses.items() if x < 0)),
                "var_alpha": float(var_alpha),
                "cvar_alpha": float(sum(x * p for x, p in tail) / sum(p for _, p in tail)),
            }
        return statistics

    def outcome_distribution(self, max_outcomes=10000):
        """
        Exact finite-support distribution of net payoffs, without draws or RNG changes.

        Only fixed payoff nodes and numeric relative weights are supported. The entire
        structurally reachable model is validated, including zero-weight branches;
        zero-weight edges contribute no probability mass. Each node's downstream
        distribution is memoized for this call. Outcomes merge only under exact numeric
        equality: floating-point expressions that differ in representation remain separate
        atoms. No rounding or binning is performed.

        ``max_outcomes`` bounds distinct outcomes at every node, including intermediate
        accumulation. Exceeding it raises rather than returning an approximate/partial result.

        >>> from petersburg import Graph
        >>> g = Graph().from_dict({
        ...     1: {"payoff": 5, "after": []},
        ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 2, "weight": 3}]},
        ...     3: {"payoff": -4, "after": [{"node_id": 1, "cost": 3, "weight": 1}]},
        ... })
        >>> masses = g.outcome_distribution()
        >>> masses
        {-2: 0.25, 13: 0.75}
        >>> sum(probability for outcome, probability in masses.items() if outcome < 0)
        0.25

        :param max_outcomes: Positive integer support cap per node (bool is excluded)
        :return: dict mapping net payoff to probability, with keys in ascending order
        :raises ValidationError: If unbuilt, the cap is invalid, any reachable node or
            weight is unsupported, a node carries a Dirichlet transition distribution,
            payoffs/costs/shifted outcomes are not finite real numbers, transition weights
            are invalid, or any node exceeds the support cap
        """
        visit = self._exact_pmf_visitor("outcome_distribution", max_outcomes)
        return dict(sorted(visit(self.start_node).items()))

    def variance(self):
        """
        Exact population variance of :meth:`get_outcome`, without simulation.

        A memoized DAG pass combines first and second moments, assuming each node's
        payoff is independent of the downstream branch. Numeric relative weights
        are normalized at each node; zero-weight branches are skipped. Like other
        floating-point moment calculations, this can lose precision when the mean
        is very large compared with the spread.

        Example: outcomes 8 and 0 have probabilities 3/4 and 1/4, giving variance 12.

        >>> from petersburg import Graph
        >>> g = Graph().from_dict({
        ...     1: {"payoff": 0, "after": []},
        ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 2, "weight": 3}]},
        ...     3: {"payoff": 0, "after": [{"node_id": 1, "weight": 1}]},
        ... })
        >>> g.variance()
        12.0

        :return: float variance of the net payoff of one walk from the start node
        :raises ValidationError: If the graph is unbuilt, an edge carries a classifier
            weight, a node carries a Dirichlet transition distribution, transition weights
            are invalid, a visited power-law node has ``alpha <= 2`` (infinite variance),
            or a moment/result is not finite
        """
        if self.start_node is None:
            raise ValidationError(
                "variance requires a built graph; call from_dict() or from_adj_matrix() first"
            )
        self._require_no_decisions("variance")

        memo: dict[Node, tuple[float, float]] = {}

        def visit(node):
            if node in memo:
                return memo[node]
            choices = node.outcomes
            for edge, weight in choices:
                if not is_numeric_weight(weight):
                    raise ValidationError(
                        f"Node {node.node_id} has a classifier-weighted edge to node "
                        f"{edge.to_node.node_id}; variance requires numeric transition weights"
                    )
            if node.transition_alpha is not None:
                raise ValidationError(
                    f"Node {node.node_id} has a Dirichlet transition distribution; variance "
                    "requires fixed transition weights"
                )
            payoff_variance = self._payoff_variance(node)
            mean = self._mean_payoff(node)
            downstream_mean = downstream_second = 0.0
            if choices:
                total = _validate_transition_weights(node.node_id, choices)
                for edge, weight in choices:
                    if weight > 0:
                        child_mean, child_second = visit(edge.to_node)
                        probability = weight / total
                        downstream_mean += probability * (child_mean - edge.cost)
                        downstream_second += probability * (
                            child_second - 2 * edge.cost * child_mean + edge.cost**2
                        )
            first = mean + downstream_mean
            second = payoff_variance + mean**2 + 2 * mean * downstream_mean + downstream_second
            if not math.isfinite(first) or not math.isfinite(second):
                raise ValidationError(f"Node {node.node_id} has non-finite outcome moments")
            memo[node] = (first, second)
            return memo[node]

        try:
            first, second = visit(self.start_node)
            result = float(second - first**2)
        except OverflowError as exc:
            raise ValidationError("variance has non-finite outcome moments") from exc
        if not math.isfinite(result):
            raise ValidationError(f"variance is not finite ({result!r})")
        if result < 0:
            if abs(result) <= 8 * math.ulp(max(abs(second), first**2)):
                return 0.0
            raise ValidationError(f"variance is negative ({result!r})")
        return result

    def std(self):
        """Return the exact population standard deviation; see :meth:`variance`."""
        return math.sqrt(self.variance())

    @staticmethod
    def _payoff_variance(node):
        """Analytic variance of a node's payoff distribution."""
        if isinstance(node, UniformNode):
            return (node.max_payoff - node.min_payoff) ** 2 / 12
        if isinstance(node, GaussianNode):
            return node.std**2
        if isinstance(node, LogNormalNode):
            if node.sigma == 0:
                return 0.0
            return math.expm1(node.sigma**2) * math.exp(2 * node.mu + node.sigma**2)
        if isinstance(node, PowerLawNode):
            if node.alpha <= 2:
                raise ValidationError(
                    f"Node {node.node_id} has power-law alpha {node.alpha!r} <= 2, "
                    f"so its payoff has an infinite variance"
                )
            return node.scale**2 * node.alpha / ((node.alpha - 1) ** 2 * (node.alpha - 2))
        return 0.0

    @staticmethod
    def _mean_payoff(node):
        """Analytic mean of a node's payoff distribution."""
        if isinstance(node, UniformNode):
            return (node.min_payoff + node.max_payoff) / 2
        if isinstance(node, GaussianNode):
            return node.mean
        if isinstance(node, LogNormalNode):
            return math.exp(node.mu + node.sigma**2 / 2)
        if isinstance(node, PowerLawNode):
            if node.alpha <= 1:
                raise ValidationError(
                    f"Node {node.node_id} has power-law alpha {node.alpha!r} <= 1, "
                    f"so its payoff has an infinite mean"
                )
            return node.scale * node.alpha / (node.alpha - 1)
        return node.payoff

    def get_outcome(self, iters=None, ruin=False, starting_bank=0, feature_vector=None):
        """
        Starting with the starting node, the graph is walked once, and the profit is returned, run multiple times to get
        an expected value estimate.

        :return:
        """
        self._require_no_decisions("get_outcome")
        if iters is None:
            payoff, cost = self.start_node.get_outcome(feature_vector)
            return payoff - cost
        else:
            bank = starting_bank
            for _ in range(iters):
                payoff, cost = self.start_node.get_outcome(feature_vector)
                bank = bank + payoff - cost
                if ruin:
                    if bank <= 0:
                        return 0
            return bank

    def get_outcome_node(self, feature_vector=None):
        """
        Starting with the starting node, the graph is walked once, and the ID of the final node reached is returned

        :return:
        """

        self._require_no_decisions("get_outcome_node")
        node_id = self.start_node.get_outcome_node(feature_vector)

        return node_id

    def _option_keys(self):
        """
        Result keys for :meth:`get_options`, one per outgoing edge of the start node in
        ``start_node.outcomes`` order; see :meth:`_outcome_keys`.
        """
        return self._outcome_keys(self.start_node)

    @staticmethod
    def _outcome_keys(node):
        """
        One key per outgoing edge of ``node`` in ``node.outcomes`` order.

        An edge whose destination no earlier edge reaches is keyed by that destination's
        node id. The second and later edges to an already-seen destination are keyed by
        ``(node_id, occurrence)`` instead, where ``occurrence`` counts from 1, so parallel
        first options stay distinguishable.

        :return: list of keys, positionally aligned with ``node.outcomes``
        """

        seen: dict = {}
        keys = []
        for outcome in node.outcomes:
            node_id = outcome[0].to_node.node_id
            occurrence = seen.get(node_id, 0)
            seen[node_id] = occurrence + 1
            keys.append(node_id if occurrence == 0 else (node_id, occurrence))
        return keys

    def get_options(
        self,
        iters=100,
        extended_stats=False,
        feature_vector=None,
        distribution=False,
        alpha=0.05,
        return_samples=False,
    ):
        """
        Starts with each of the outcomes from the starting node seperately, to get the expected values (using iters
        iterations) for each of the initial options. Returns a dictionary of node_id: expected profit pairs.

        There is exactly one entry per outgoing edge of the start node. An option is keyed by
        its destination node id; when two or more of the start node's edges reach the SAME
        destination, the second and later of them are keyed by ``(node_id, occurrence)``
        instead — ``(2, 1)`` for the second edge to node ``2``, ``(2, 2)`` for the third, and
        so on, in ``start_node.outcomes`` order. Graphs whose initial options all have
        distinct destinations therefore keep plain node id keys.

        Each simulated option value includes one sample of the starting node's own payoff, so option
        values are on the same scale as :meth:`get_outcome`.

        With ``distribution=True`` each option's value is instead the extended-stats dictionary
        (mean, max, min, count) augmented with statistics of that option's simulated outcome
        distribution: ``std`` (sample standard deviation), ``percentiles`` (p5/p25/p50/p75/p95 of
        the outcome samples), ``p_loss`` (fraction of outcome samples strictly below zero),
        ``var_alpha`` (the alpha-quantile of the outcomes, i.e. value at risk in outcome space) and
        ``cvar_alpha`` (the mean of the outcomes at or below ``var_alpha``, i.e. expected shortfall
        in outcome space, so ``cvar_alpha <= var_alpha``). With ``return_samples=True`` the
        dictionary also carries ``samples``, the raw per-walk outcome values as a numpy array.

        :param iters:
        :param extended_stats:
        :param feature_vector: Features passed to classifier-weighted edges. Required when
            the graph uses classifiers for edge weights.
        :param distribution: When True, report per-option outcome-distribution statistics. This
            implies the extended-stats dictionary shape (mean, max, min, count are always present
            alongside the distribution keys).
        :param alpha: Quantile level in [0, 1] for ``var_alpha``/``cvar_alpha`` when
            ``distribution`` is True; defaults to 0.05. Ignored when ``distribution`` is False.
        :param return_samples: When True, include each option's raw per-walk outcome samples. Only
            valid together with ``distribution=True``; passing it alone raises a ValidationError.
        :raises ValidationError: If iters is not a positive integer; if return_samples is True
            without distribution=True; or, when distribution is True, if iters is below 2
            (distribution statistics need at least two samples) or alpha is outside [0, 1]
        :return:
        """

        self._require_no_decisions("get_options")
        validate_sample_count("iters", iters)

        if return_samples and not distribution:
            raise ValidationError("return_samples=True requires distribution=True")

        if distribution:
            if iters < 2:
                raise ValidationError(
                    f"distribution statistics require at least 2 iterations, got {iters!r}"
                )
            if not isinstance(alpha, numbers.Real):
                raise ValidationError(f"alpha must be a number in [0, 1], got {alpha!r}")
            alpha_level = float(alpha)
            if not 0 <= alpha_level <= 1:
                raise ValidationError(f"alpha must be in [0, 1], got {alpha!r}")

        choice = {}
        for key, outcome in zip(self._option_keys(), self.start_node.outcomes):
            out = []
            for _ in range(iters):
                payoff, cost = outcome[0].get_outcome(feature_vector=feature_vector)
                out.append(payoff + self.start_node.sample_payoff() - cost - outcome[0].cost)
            if not extended_stats and not distribution:
                choice.update({key: float(sum(out)) / len(out)})
            else:
                stats = {
                    "mean": float(sum(out)) / len(out),
                    "max": max(out),
                    "min": min(out),
                    "count": len(out),
                }
                if distribution:
                    stats.update(_option_distribution_stats(out, alpha_level))
                    if return_samples:
                        stats["samples"] = np.asarray(out, dtype=float)
                choice.update({key: stats})
        return choice

    def _verdicts(self, payloads):
        """
        Pick the best option by expected value and the safest by ``var_alpha``.

        Keys are visited in node-id order (``(node_id, occurrence)`` keys sort after
        their plain node id), and a later key only replaces an earlier one on a strict
        improvement, so exact ties resolve to the smallest node id deterministically.

        :param payloads: Option key to payload dict, each carrying ``mean`` and ``var_alpha``
        :return: dict with ``max_ev`` and ``min_var`` keys, or ``None`` values when empty
        """

        max_ev = min_var = None
        for key in _verdict_order(list(payloads)):
            if max_ev is None or payloads[key]["mean"] > payloads[max_ev]["mean"]:
                max_ev = key
            # var_alpha is the alpha-quantile of the payoff distribution, so the
            # safest option holds the highest quantile (the least-bad downside tail)
            if min_var is None or payloads[key]["var_alpha"] > payloads[min_var]["var_alpha"]:
                min_var = key
        return {"max_ev": max_ev, "min_var": min_var}

    def _simulated_compare_payloads(self, iters, alpha_level, random_state):
        """
        One :meth:`get_options(distribution=True)` run under a compare-controlled seed.

        The graph's nodes are re-pointed at a single generator seeded from
        ``random_state`` (or derived from the graph's own generator, or entropy), so
        repeated calls with the same seed produce identical payloads without consuming
        or disturbing the graph's simulation stream.

        :param iters: Simulations per option (at least 2, validated by the caller)
        :param alpha_level: Validated quantile level in [0, 1]
        :param random_state: Caller's seed, or None to derive one
        :return: dict of option key to payload, the full :meth:`get_options` result
        """

        seed = int(random_state) if random_state is not None else self._analysis_seed()
        with _common_random_numbers(self.node_list(), seed):
            return self.get_options(iters=iters, distribution=True, alpha=alpha_level)

    def _compare_payoff_models(self, keys):
        """
        Type-aware payoff description per option key, via :meth:`_payoff_spec`.

        A Gaussian payoff node renders as ``gaussian(mean=..., std=...)``, never as its
        bare mean; the display exists so the table cannot make a distributional payoff
        look like a certain one.

        :param keys: Option keys, positionally aligned with the start node's outcomes
        :return: dict mapping option key to its payoff description string
        """

        models = {}
        for key, (edge, _) in zip(keys, self.start_node.outcomes):
            models[key] = _payoff_display(self._payoff_spec(edge.to_node))
        return models

    def compare(
        self,
        option_node_ids=None,
        alpha=0.05,
        iters=10000,
        random_state=None,
        format="dict",
    ):
        """
        Decision report comparing the start node's options on value and risk.

        Each option's payload reuses the :meth:`get_options(distribution=True)` schema
        verbatim — ``mean``, ``max``, ``min``, ``count``, ``std``, ``percentiles``
        (``p5``/``p25``/``p50``/``p75``/``p95``), ``p_loss``, ``var_alpha`` and
        ``cvar_alpha`` — so nothing about an option's statistics is redefined here.

        Where the graph is exact-eligible (fixed payoff nodes, numeric weights, finite
        support within the 10,000-outcome cap) the payloads are computed from
        :meth:`option_distributions` as population statistics over the true outcome
        distribution, and ``count`` is the number of distinct supported outcomes. The
        report's ``mode`` is then ``"exact"`` and no random draws occur (``iters`` and
        ``random_state`` are unused). Otherwise the report falls back to
        :meth:`get_options` simulation over a compare-controlled random stream
        (``mode`` is ``"simulated"``, ``count`` is ``iters``), keeping the two paths'
        payloads schema-identical. One semantic difference survives: on the exact path
        ``var_alpha`` is the interpolated alpha-quantile of the true distribution (the
        population analog of :meth:`get_options`), not the discrete quantile of
        :meth:`option_statistics`.

        ``verdicts`` names the winning option key per criterion: ``max_ev`` (highest
        mean) and ``min_var`` (highest ``var_alpha`` — ``var_alpha`` is the
        alpha-quantile of the payoff distribution, so the highest quantile is the
        least-bad downside tail). Ties resolve to the smallest node
        id, with ``(node_id, occurrence)`` parallel-option keys sorting after their
        plain id. An empty report (terminal start node) has ``None`` verdicts.

        With ``format="text"`` a comparison table is printed and ``None`` is returned;
        the dict format never prints. The table describes each option's payoff model
        through the same spec :meth:`_payoff_spec` builds for serialization, so a
        Gaussian payoff node shows its mean and std rather than a bare mean.

        Example::

            >>> from petersburg import Graph
            >>> g = Graph().from_dict({
            ...     1: {"payoff": 5, "after": []},
            ...     2: {"payoff": 10, "after": [{"node_id": 1, "cost": 2}]},
            ...     3: {"payoff": -4, "after": [{"node_id": 1, "cost": 3}]},
            ... })
            >>> report = g.compare()
            >>> report["mode"]
            'exact'
            >>> report["verdicts"]["max_ev"]
            2
            >>> report["options"][2]["mean"]
            13.0

        :param option_node_ids: Restrict the report to these option keys (node ids, or
            ``(node_id, occurrence)`` for parallel options); None means every option.
            Order of the requested ids is preserved in ``options``.
        :param alpha: Quantile level in [0, 1] for ``var_alpha``/``cvar_alpha``
        :param iters: Simulations per option on the simulated path (at least 2);
            ignored on the exact path
        :param random_state: Seed for the simulated path's shared random stream; None
            derives one from the graph's own generator (or entropy), which is ignored
            on the exact path
        :param format: ``"dict"`` to return the report, ``"text"`` to print a table
            and return None
        :return: dict with ``mode``, ``options`` (option key to payload) and
            ``verdicts`` (``max_ev``/``min_var``), or None for ``format="text"``
        :raises ValidationError: If the graph is unbuilt; format, alpha, iters or
            random_state is invalid; an id in ``option_node_ids`` is not an option key
            of this graph; or the simulated path fails as :meth:`get_options` does
        """

        if format not in ("dict", "text"):
            raise ValidationError(f"format must be 'dict' or 'text', got {format!r}")
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, numbers.Real)
            or not math.isfinite(alpha)
            or not 0 <= float(alpha) <= 1
        ):
            raise ValidationError(f"alpha must be a finite real number in [0, 1], got {alpha!r}")
        alpha_level = float(alpha)
        validate_sample_count("iters", iters)
        if iters < 2:
            raise ValidationError(
                f"distribution statistics require at least 2 iterations, got {iters!r}"
            )
        if random_state is not None and (
            isinstance(random_state, bool) or not isinstance(random_state, numbers.Integral)
        ):
            raise ValidationError(
                f"random_state must be None or an integer seed, got {random_state!r}"
            )
        if self.start_node is None:
            raise ValidationError(
                "compare requires a built graph; call from_dict() or from_adj_matrix() first"
            )

        keys = self._option_keys()
        if option_node_ids is None:
            selected = list(keys)
        else:
            requested = list(option_node_ids)
            unknown = [key for key in requested if key not in keys]
            if unknown:
                raise ValidationError(
                    f"Unknown option node id(s) {unknown!r}; this graph's options are {keys!r}"
                )
            selected = requested

        try:
            distributions = self.option_distributions()
            mode = "exact"
            payloads = {
                key: _exact_option_stats(distributions[key], alpha_level) for key in selected
            }
        except ValidationError:
            mode = "simulated"
            payloads = self._simulated_compare_payloads(iters, alpha_level, random_state)
            payloads = {key: payloads[key] for key in selected}

        report = {"mode": mode, "options": payloads, "verdicts": self._verdicts(payloads)}
        if format == "text":
            self._print_compare_report(report, self._compare_payoff_models(keys), alpha_level)
            return None
        return report

    def _print_compare_report(self, report, payoff_models, alpha_level):
        """
        Print the zero-dependency comparison table for ``format="text"``.

        Follows the :meth:`print_sensitivity_report` layout precedent: a banner, the
        per-option table, then the verdicts. Columns size themselves to the values so
        no option id or payoff description is truncated.

        :param report: The dict report from :meth:`compare`
        :param payoff_models: Option key to payoff description, from
            :meth:`_compare_payoff_models`
        :param alpha_level: Validated quantile level, shown beside the VaR columns
        """

        print("=" * 80)
        print(f"OPTION COMPARISON ({report['mode']} statistics)")
        print("=" * 80)
        print()
        print(f"Alpha: {alpha_level:g}")
        print()

        headers = (
            "Option",
            "Payoff model",
            "Mean",
            "Std",
            "p5",
            "p50",
            "p95",
            "P(loss)",
            f"VaR({alpha_level:g})",
            f"CVaR({alpha_level:g})",
        )
        rows = []
        for key, stats in report["options"].items():
            percentiles = stats["percentiles"]
            rows.append(
                (
                    str(key),
                    payoff_models.get(key, "-"),
                    f"{stats['mean']:.2f}",
                    f"{stats['std']:.2f}",
                    f"{percentiles['p5']:.2f}",
                    f"{percentiles['p50']:.2f}",
                    f"{percentiles['p95']:.2f}",
                    f"{stats['p_loss']:.3f}",
                    f"{stats['var_alpha']:.2f}",
                    f"{stats['cvar_alpha']:.2f}",
                )
            )
        widths = [
            max([len(headers[column])] + [len(row[column]) for row in rows])
            for column in range(len(headers))
        ]

        def _emit(cells):
            print("  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip())

        if not rows:
            print("No options: the start node has no outgoing edges.")
            print()
        else:
            _emit(headers)
            _emit(tuple("-" * width for width in widths))
            for row in rows:
                _emit(row)
            print()

        print("Verdicts:")
        if report["verdicts"]["max_ev"] is None:
            print("  No options to compare.")
        else:
            best = report["verdicts"]["max_ev"]
            safest = report["verdicts"]["min_var"]
            print(
                f"  Max expected value: option {best!r} (mean {report['options'][best]['mean']:.2f})"
            )
            print(
                f"  Min risk at alpha {alpha_level:g}: option {safest!r} "
                f"(VaR {report['options'][safest]['var_alpha']:.2f})"
            )
        print()

    def to_tree(self):
        """

        :return:
        """

        return self.start_node.to_tree()

    def to_networkx(self):
        """
        Export the graph to a networkx DiGraph.

        Nodes are added with the start node first, then in ascending node id order, and
        edges in ``_stable_edge_sort_key`` order, so a DiGraph's insertion order is
        identical for the same graph across processes.

        Each node carries its ``payoff``. Each edge carries its ``cost``, its transition
        ``probability`` (``None`` for every edge from a source with a classifier-weighted
        outcome), and ``weight``, which remains the cost so existing callers passing
        ``weight=`` to networkx path algorithms are unaffected.

        A DiGraph holds one edge per node pair, so parallel edges sharing endpoints
        collapse into the last one in sort order.

        :return: networkx DiGraph of node ids
        """
        try:
            import networkx as nx
        except ImportError as err:
            raise ImportError("the to networkx function requires networkx") from err

        g = nx.DiGraph()

        for node in self._stable_node_order():
            g.add_node(node.node_id, payoff=node.payoff)

        for edge in sorted(self.edge_list(), key=self._stable_edge_sort_key):
            g.add_edge(
                edge.from_node.node_id,
                edge.to_node.node_id,
                weight=edge.cost,
                cost=edge.cost,
                probability=self._transition_probability(edge),
            )

        return g

    def edge_list(self):
        return self.start_node.get_edges(set())

    def node_list(self):
        return self.start_node.get_nodes(set())

    def to_mermaid(self, orientation="LR", max_nodes=50):
        """
        Export the graph to Mermaid diagram syntax.

        Nodes are emitted with the start node first, then in ascending node id order, so
        repeated exports of the same graph produce byte-for-byte identical text and
        `max_nodes` truncation always keeps the start node.

        :param orientation: Graph orientation ('LR' for left-right, 'TD' for top-down)
        :param max_nodes: Maximum number of nodes to include (for large graphs)
        :return: String containing Mermaid diagram syntax
        """
        lines = [f"graph {orientation}"]

        nodes = self._stable_node_order()

        # Limit nodes if graph is too large
        if len(nodes) > max_nodes:
            nodes = nodes[:max_nodes]

        included = set(nodes)
        edges = sorted(
            (e for e in self.edge_list() if e.from_node in included and e.to_node in included),
            key=self._stable_edge_sort_key,
        )

        # Create safe, unique Mermaid identifiers in stable node order
        node_to_id = {}
        used_ids = set()
        for node in nodes:
            base_id = "node_" + re.sub(r"[^A-Za-z0-9_]", "_", str(node.node_id))
            node_id = base_id
            suffix = 2
            while node_id in used_ids:
                node_id = f"{base_id}_{suffix}"
                suffix += 1
            node_to_id[node] = node_id
            used_ids.add(node_id)

        # Add node definitions with payoffs
        for node in nodes:
            node_id = node_to_id[node]
            display_id = str(node.node_id).replace('"', "&quot;")

            # Check if this is the start node
            if node == self.start_node:
                lines.append(f'    {node_id}(("Start: {display_id}"))')
            elif node.payoff != 0:
                label = f"Node {display_id}<br/>Payoff: ${node.payoff}"
                lines.append(f'    {node_id}["{label}"]')
            elif len(node.outcomes) == 0:
                # Terminal/leaf node
                lines.append(f'    {node_id}["End: {display_id}"]')
            else:
                lines.append(f'    {node_id}["Node {display_id}"]')

        # Add edges with costs and weights
        for edge in edges:
            from_id = node_to_id.get(edge.from_node)
            to_id = node_to_id.get(edge.to_node)

            if from_id is None or to_id is None:
                continue

            # Build edge label
            label_parts = []
            if edge.cost != 0:
                label_parts.append(f"Cost: ${edge.cost}")

            probability = self._transition_probability(edge)
            if probability is not None and probability != 1.0:
                label_parts.append(f"P: {probability:.2f}")

            if label_parts:
                label = " | ".join(label_parts)
                lines.append(f"    {from_id} -->|{label}| {to_id}")
            else:
                lines.append(f"    {from_id} --> {to_id}")

        # Add styling
        lines.append("")
        lines.append("    classDef terminal fill:#e1f5e1")
        lines.append("    classDef payoff fill:#fff4e1")

        # Mark terminal nodes (those included in the export with no outgoing outcomes)
        for node in nodes:
            if len(node.outcomes) == 0:
                lines.append(f"    class {node_to_id[node]} terminal")

        # Mark nodes with payoffs
        for node in nodes:
            if node.payoff > 0:
                lines.append(f"    class {node_to_id[node]} payoff")

        return "\n".join(lines)

    @staticmethod
    def _edge_sort_key(edge):
        return (str(edge.from_node.node_id), str(edge.to_node.node_id), str(edge.cost))

    @staticmethod
    def _node_sort_key(node):
        return str(node.node_id)

    def _stable_node_order(self):
        """
        Nodes in export order: the start node first, then the rest by ascending node id.

        :return: List of nodes in a stable, process-independent order
        """
        rest = sorted(
            (n for n in self.node_list() if n is not self.start_node), key=self._node_sort_key
        )
        return [self.start_node] + rest

    @staticmethod
    def _stable_edge_sort_key(edge):
        """
        Sort key for an edge, tie-broken by its position in its source node's outcomes so
        that parallel edges sharing endpoints and cost still order deterministically.

        :param edge: The edge to key
        :return: Tuple usable as a total order over a graph's edges
        """
        position = next(
            (
                idx
                for idx, (outcome_edge, _) in enumerate(edge.from_node.outcomes)
                if outcome_edge is edge
            ),
            -1,
        )
        return Graph._edge_sort_key(edge) + (position,)

    @staticmethod
    def _numeric_weight(edge):
        """
        Locate an edge's numeric weight in its source node's outcomes.

        :param edge: The edge to look up
        :return: (index, weight) tuple, or None if the edge has no numeric weight
        """
        for idx, (outcome_edge, weight) in enumerate(edge.from_node.outcomes):
            if outcome_edge == edge and is_numeric_weight(weight):
                return idx, weight
        return None

    @staticmethod
    def _transition_probability(edge):
        """
        Return an edge's static probability from its source node's relative weights.

        :param edge: The edge to look up
        :return: Normalized probability, or None when any sibling weight is classifier-based
        """
        weights = [weight for _, weight in edge.from_node.outcomes]
        if not all(is_numeric_weight(weight) for weight in weights):
            return None

        found = Graph._numeric_weight(edge)
        if found is None:
            return None
        return found[1] / sum(weights)

    @staticmethod
    def _elasticity(sensitivity, baseline_ev):
        """
        Express a sensitivity as a fraction of the baseline expected value.

        ``sensitivity`` is a mean of absolute deviations, so elasticity is a magnitude:
        the baseline's absolute value is used and a negative baseline does not flip the sign.

        :param sensitivity: Mean absolute change in expected value
        :param baseline_ev: Unperturbed expected value
        :return: sensitivity / abs(baseline_ev), or 0 when the baseline is zero
        """
        return (sensitivity / abs(baseline_ev)) if baseline_ev != 0 else 0

    @staticmethod
    def _validate_perturbation(perturbation):
        """
        Reject a perturbation that is not strictly between 0 and 1.

        :param perturbation: Fractional parameter variation
        :raises ValidationError: If perturbation is not strictly between 0 and 1
        """
        if not 0 < perturbation < 1:
            raise ValidationError(
                f"perturbation must be strictly between 0 and 1, got {perturbation}"
            )

    def _analysis_seed(self):
        """
        Pick the seed that pairs a sensitivity analysis's baseline with its arms.

        A graph built with a ``random_state`` derives the seed from its own generator
        without consuming it — the generator's state is saved and restored around the
        draw — so repeated analyses of a seeded graph are reproducible and the caller's
        simulation stream is left exactly where it was. An unseeded graph draws from
        system entropy, so its arms are still paired but its analyses are not repeatable.

        :return: Integer seed for one analysis's shared random-number stream
        """
        if self.rng is None:
            return int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])

        bit_generator = self.rng.bit_generator
        state = bit_generator.state
        try:
            return int(self.rng.integers(_MAX_ANALYSIS_SEED))
        finally:
            bit_generator.state = state

    def _paired_expected_value(self, num_simulations, analysis_seed):
        """
        Estimate an expected value over one batch of walks driven by ``analysis_seed``.

        Every batch in an analysis replays the same stream of random draws (common random
        numbers), so the difference between a perturbed batch and the baseline isolates the
        parameter's effect instead of adding two independent sampling errors.

        :param num_simulations: Number of walks to average
        :param analysis_seed: Seed shared by every batch in this analysis
        :return: Mean net profit over the simulated walks
        """
        with _common_random_numbers(self.node_list(), analysis_seed):
            outcomes = [self.get_outcome() for _ in range(num_simulations)]
        return np.mean(outcomes)

    def analyze_sensitivity(
        self,
        parameter_type="edge_weights",
        num_simulations=1000,
        perturbation=0.1,
        max_params=10,
        baseline_ev=None,
        analysis_seed=None,
    ):
        """
        Automatically analyze sensitivity of outcomes to graph parameters.

        This method identifies which parameters (edge weights, costs, or payoffs) have
        the most impact on expected outcomes.

        Candidate parameters are ordered deterministically (by node id, then edge cost)
        before ``max_params`` is applied, so repeated runs on the same graph analyze the
        same parameters. The return value reports both how many candidates were eligible
        and how many were actually analyzed. Edge-weight candidates must have a nonzero
        numeric weight and more than one outcome from their source node; scaling the sole
        outgoing weight cannot change its transition probability.

        :param parameter_type: Type of parameter to analyze ('edge_weights', 'costs', or 'payoffs')
        :param num_simulations: Number of Monte Carlo simulations per parameter value
        :param perturbation: How much to vary parameters, strictly between 0 and 1 (e.g., 0.1 = ±10%)
        :param max_params: Maximum number of parameters to analyze, or None for no limit
        :param baseline_ev: Pre-computed baseline expected value to normalize against, or
            None to estimate it here with ``num_simulations`` walks. A baseline drawn from
            a different random stream than the arms would silently unpair them, so supplying
            one requires supplying the ``analysis_seed`` it was drawn under.
        :param analysis_seed: Seed for the random-number stream every batch replays, or None
            to derive one (from the graph's own generator when it has one, otherwise from
            system entropy). Reported back as ``analysis_seed`` so a caller reusing a baseline
            can pass the matching seed.
        :return: Dictionary with sensitivity results sorted by impact
        :raises ValidationError: If parameter_type is not one of 'edge_weights', 'costs', or 'payoffs'
        :raises ValidationError: If perturbation is not strictly between 0 and 1
        :raises ValidationError: If num_simulations is not a positive integer
        :raises ValidationError: If baseline_ev is supplied without analysis_seed
        """

        self._require_no_decisions("analyze_sensitivity")
        if parameter_type not in SENSITIVITY_PARAMETER_TYPES:
            accepted = ", ".join(repr(name) for name in SENSITIVITY_PARAMETER_TYPES)
            raise ValidationError(
                f"parameter_type must be one of {accepted}, got {parameter_type!r}"
            )

        self._validate_perturbation(perturbation)
        validate_sample_count("num_simulations", num_simulations)

        if baseline_ev is not None and analysis_seed is None:
            raise ValidationError(
                "baseline_ev requires the analysis_seed it was drawn under; a baseline from "
                "another random stream leaves the perturbation arms unpaired. Pass the "
                "analysis_seed reported alongside the baseline, or omit baseline_ev."
            )

        if analysis_seed is None:
            analysis_seed = self._analysis_seed()

        # Get baseline expected value, unless the caller already has one. Every batch below
        # replays the same stream, so an arm's difference from the baseline is the
        # parameter's effect rather than the sum of two independent sampling errors.
        if baseline_ev is None:
            baseline_ev = self._paired_expected_value(num_simulations, analysis_seed)

        sensitivity_results = []
        candidate_count = 0

        if parameter_type == "edge_weights":
            # Analyze each edge's weight sensitivity; edges without a usable numeric
            # weight are not candidates at all, so they never consume a max_params slot
            weight_candidates = []
            for edge in sorted(self.edge_list(), key=self._edge_sort_key):
                found = self._numeric_weight(edge)
                if found is not None and found[1] != 0 and len(edge.from_node.outcomes) > 1:
                    weight_candidates.append((edge, found[0], found[1]))
            candidate_count = len(weight_candidates)

            for edge, edge_index, original_weight in weight_candidates[:max_params]:
                # Test increased weight
                with _perturbed_edge_weight(edge, edge_index, original_weight * (1 + perturbation)):
                    increased_ev = self._paired_expected_value(num_simulations, analysis_seed)

                # Test decreased weight
                with _perturbed_edge_weight(edge, edge_index, original_weight * (1 - perturbation)):
                    decreased_ev = self._paired_expected_value(num_simulations, analysis_seed)

                # Calculate sensitivity (average absolute change in EV)
                sensitivity = (
                    abs(increased_ev - baseline_ev) + abs(decreased_ev - baseline_ev)
                ) / 2

                sensitivity_results.append(
                    {
                        "parameter": f"Edge {edge.from_node.node_id}→{edge.to_node.node_id} weight",
                        "edge": edge,
                        "original_value": original_weight,
                        "baseline_ev": baseline_ev,
                        "increased_ev": increased_ev,
                        "decreased_ev": decreased_ev,
                        "sensitivity": sensitivity,
                        "elasticity": self._elasticity(sensitivity, baseline_ev),
                    }
                )

        elif parameter_type == "costs":
            # Analyze edge cost sensitivity; zero-cost edges are not candidates
            edges = sorted(self.edge_list(), key=self._edge_sort_key)
            cost_candidates = [e for e in edges if e.cost != 0]
            candidate_count = len(cost_candidates)

            for edge in cost_candidates[:max_params]:
                original_cost = edge.cost

                # Test increased cost
                with _perturbed_edge_cost(edge, original_cost * (1 + perturbation)):
                    increased_ev = self._paired_expected_value(num_simulations, analysis_seed)

                # Test decreased cost
                with _perturbed_edge_cost(edge, original_cost * (1 - perturbation)):
                    decreased_ev = self._paired_expected_value(num_simulations, analysis_seed)

                sensitivity = (
                    abs(increased_ev - baseline_ev) + abs(decreased_ev - baseline_ev)
                ) / 2

                sensitivity_results.append(
                    {
                        "parameter": f"Edge {edge.from_node.node_id}→{edge.to_node.node_id} cost",
                        "edge": edge,
                        "original_value": original_cost,
                        "baseline_ev": baseline_ev,
                        "increased_ev": increased_ev,
                        "decreased_ev": decreased_ev,
                        "sensitivity": sensitivity,
                        "elasticity": self._elasticity(sensitivity, baseline_ev),
                    }
                )

        elif parameter_type == "payoffs":
            # Analyze node payoff sensitivity
            nodes = sorted(self.node_list(), key=self._node_sort_key)
            payoff_candidates = [n for n in nodes if n.payoff != 0]
            candidate_count = len(payoff_candidates)

            for node in payoff_candidates[:max_params]:
                original_payoff = node.payoff

                # Test increased payoff
                with node.scaled_payoff(1 + perturbation):
                    increased_ev = self._paired_expected_value(num_simulations, analysis_seed)

                # Test decreased payoff
                with node.scaled_payoff(1 - perturbation):
                    decreased_ev = self._paired_expected_value(num_simulations, analysis_seed)

                sensitivity = (
                    abs(increased_ev - baseline_ev) + abs(decreased_ev - baseline_ev)
                ) / 2

                sensitivity_results.append(
                    {
                        "parameter": f"Node {node.node_id} payoff",
                        "node": node,
                        "original_value": original_payoff,
                        "baseline_ev": baseline_ev,
                        "increased_ev": increased_ev,
                        "decreased_ev": decreased_ev,
                        "sensitivity": sensitivity,
                        "elasticity": self._elasticity(sensitivity, baseline_ev),
                    }
                )

        # Sort by sensitivity (highest impact first)
        sensitivity_results.sort(key=lambda x: x["sensitivity"], reverse=True)

        return {
            "baseline_ev": baseline_ev,
            "analysis_seed": analysis_seed,
            "parameter_type": parameter_type,
            "perturbation": perturbation,
            "max_params": max_params,
            "candidate_parameters": candidate_count,
            "parameters_analyzed": len(sensitivity_results),
            "results": sensitivity_results,
        }

    def exact_sensitivity(self, perturbation=0.1, parameter_types=SENSITIVITY_PARAMETER_TYPES):
        """
        Deterministic sensitivity of the exact expected value, with no sampling.

        Each candidate parameter is perturbed by ``±perturbation`` in turn and
        :meth:`expected_value` is re-evaluated, so repeated calls return identical numbers
        regardless of the graph's seed and the graph's random stream is never consumed.
        Candidates and their ordering match :meth:`analyze_sensitivity` (sole-outgoing
        edge weights excluded, no ``max_params`` cap), and the report has the same shape,
        so it can be passed to :meth:`plot_sensitivity`. ``analysis_seed`` is ``None``
        because no random stream is involved.

        :param perturbation: Fractional variation, strictly between 0 and 1
        :param parameter_types: Iterable drawn from ``SENSITIVITY_PARAMETER_TYPES``
        :return: Dictionary with ``baseline_ev``, ``candidate_parameters``,
            ``parameters_analyzed`` and ``results`` sorted by sensitivity
        :raises ValidationError: If perturbation is invalid, a parameter type is unknown,
            or the graph is unbuilt, classifier-weighted, or has non-finite moments
        """
        self._require_no_decisions("exact_sensitivity")
        self._validate_perturbation(perturbation)
        if isinstance(parameter_types, str):
            parameter_types = (parameter_types,)
        parameter_types = tuple(parameter_types)
        accepted = ", ".join(repr(name) for name in SENSITIVITY_PARAMETER_TYPES)
        for name in parameter_types:
            if name not in SENSITIVITY_PARAMETER_TYPES:
                raise ValidationError(
                    f"parameter_types must be drawn from {accepted}, got {name!r}"
                )
        if not parameter_types:
            raise ValidationError(f"parameter_types must name at least one of {accepted}")
        parameter_types = tuple(dict.fromkeys(parameter_types))

        baseline_ev = self.expected_value()
        results = []

        def record(label, key, target, original):
            return {
                "parameter": label,
                key: target,
                "original_value": original,
            }

        def finish(entry, increased_ev, decreased_ev):
            sensitivity = (abs(increased_ev - baseline_ev) + abs(decreased_ev - baseline_ev)) / 2
            entry.update(
                {
                    "baseline_ev": baseline_ev,
                    "increased_ev": increased_ev,
                    "decreased_ev": decreased_ev,
                    "sensitivity": sensitivity,
                    "elasticity": self._elasticity(sensitivity, baseline_ev),
                }
            )
            results.append(entry)

        up, down = 1 + perturbation, 1 - perturbation

        if "edge_weights" in parameter_types:
            for edge in sorted(self.edge_list(), key=self._edge_sort_key):
                found = self._numeric_weight(edge)
                if found is None or found[1] == 0 or len(edge.from_node.outcomes) <= 1:
                    continue
                index, weight = found
                entry = record(
                    f"Edge {edge.from_node.node_id}→{edge.to_node.node_id} weight",
                    "edge",
                    edge,
                    weight,
                )
                with _perturbed_edge_weight(edge, index, weight * up):
                    increased_ev = self.expected_value()
                with _perturbed_edge_weight(edge, index, weight * down):
                    decreased_ev = self.expected_value()
                finish(entry, increased_ev, decreased_ev)

        if "costs" in parameter_types:
            for edge in sorted(self.edge_list(), key=self._edge_sort_key):
                if edge.cost == 0:
                    continue
                entry = record(
                    f"Edge {edge.from_node.node_id}→{edge.to_node.node_id} cost",
                    "edge",
                    edge,
                    edge.cost,
                )
                with _perturbed_edge_cost(edge, edge.cost * up):
                    increased_ev = self.expected_value()
                with _perturbed_edge_cost(edge, edge.cost * down):
                    decreased_ev = self.expected_value()
                finish(entry, increased_ev, decreased_ev)

        if "payoffs" in parameter_types:
            for node in sorted(self.node_list(), key=self._node_sort_key):
                if node.payoff == 0:
                    continue
                entry = record(f"Node {node.node_id} payoff", "node", node, node.payoff)
                with node.scaled_payoff(up):
                    increased_ev = self.expected_value()
                with node.scaled_payoff(down):
                    decreased_ev = self.expected_value()
                finish(entry, increased_ev, decreased_ev)

        results.sort(key=lambda x: x["sensitivity"], reverse=True)

        return {
            "baseline_ev": baseline_ev,
            "analysis_seed": None,
            "parameter_types": parameter_types,
            "perturbation": perturbation,
            "max_params": None,
            "candidate_parameters": len(results),
            "parameters_analyzed": len(results),
            "results": results,
        }

    def identify_critical_parameters(
        self, num_simulations=1000, perturbation=0.1, top_n=5, max_params=10
    ):
        """
        Identify the most critical parameters in the graph across all parameter types.

        This is a convenience method that analyzes weights, costs, and payoffs, then
        returns the top N most impactful parameters regardless of type.

        The baseline expected value is estimated once and shared by all three analyses,
        so every elasticity in the merged table is normalized against the same number
        and the reported baseline does not depend on which type happened to rank first.
        That shared baseline is drawn under the same random stream as the arms it is
        compared against, so the pairing survives the sharing.

        :param num_simulations: Number of Monte Carlo simulations per parameter
        :param perturbation: How much to vary parameters (e.g., 0.1 = ±10%)
        :param top_n: Number of top parameters to return
        :param max_params: Maximum number of parameters analyzed per parameter type,
            or None for no limit
        :return: Dictionary with analysis summary and top parameters
        :raises ValidationError: If perturbation is not strictly between 0 and 1
        :raises ValidationError: If num_simulations is not a positive integer
        """
        self._require_no_decisions("identify_critical_parameters")
        self._validate_perturbation(perturbation)
        validate_sample_count("num_simulations", num_simulations)
        analysis_seed = self._analysis_seed()
        baseline_ev = self._paired_expected_value(num_simulations, analysis_seed)

        all_results = []
        total_candidates = 0

        # Analyze all parameter types against the one shared baseline
        for param_type in SENSITIVITY_PARAMETER_TYPES:
            analysis = self.analyze_sensitivity(
                parameter_type=param_type,
                num_simulations=num_simulations,
                perturbation=perturbation,
                max_params=max_params,
                baseline_ev=baseline_ev,
                analysis_seed=analysis_seed,
            )
            all_results.extend(analysis["results"])
            total_candidates += analysis["candidate_parameters"]

        # Sort all parameters by sensitivity
        all_results.sort(key=lambda x: x["sensitivity"], reverse=True)

        # Get top N
        top_parameters = all_results[:top_n]

        return {
            "baseline_ev": baseline_ev,
            "analysis_seed": analysis_seed,
            "max_params": max_params,
            "total_candidate_parameters": total_candidates,
            "total_parameters_analyzed": len(all_results),
            "top_parameters": top_parameters,
        }

    def plot_sensitivity(self, report=None, top_n=10, filename=None, **kwargs):
        """Plot ranked sensitivity magnitudes as a horizontal tornado chart.

        :param report: Report from analyze_sensitivity or identify_critical_parameters;
            if None, compute a combined report with the default analysis settings
        :param top_n: Positive integer limiting the number of bars
        :param filename: Optional output path passed to Figure.savefig
        :param kwargs: Styling arguments passed to Axes.barh (e.g., color)
        :return: matplotlib Figure; never calls pyplot.show
        :raises ValidationError: If top_n is invalid or the report has no parameters
        :raises ImportError: If matplotlib is unavailable; install petersburg[visualization]
        """
        if isinstance(top_n, bool):
            raise ValidationError("top_n must be a positive integer")
        validate_sample_count("top_n", top_n)
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "Sensitivity plotting requires matplotlib; install petersburg[visualization]"
            ) from exc

        if report is None:
            report = self.identify_critical_parameters(top_n=top_n)
        results = report.get("results", report.get("top_parameters", []))
        if not results:
            raise ValidationError("Sensitivity report contains no parameters to plot")
        ranked = sorted(results, key=lambda result: result["sensitivity"], reverse=True)[:top_n]
        figure, axes = plt.subplots(figsize=(10, max(3, 1.5 + 0.4 * len(ranked))))
        axes.barh(range(len(ranked)), [result["sensitivity"] for result in ranked], **kwargs)
        axes.set_yticks(range(len(ranked)))
        axes.set_yticklabels([result["parameter"] for result in ranked])
        axes.invert_yaxis()
        axes.set_xlabel("Sensitivity (absolute change in expected value)")
        axes.set_title(
            f"Sensitivity tornado — baseline_ev={report['baseline_ev']}\n"
            f"analysis_seed={report['analysis_seed']}"
        )
        figure.tight_layout()
        if filename is not None:
            figure.savefig(filename)
        return figure

    def print_sensitivity_report(
        self, num_simulations=1000, perturbation=0.1, top_n=5, max_params=10
    ):
        """
        Print a formatted sensitivity analysis report.

        :param num_simulations: Number of Monte Carlo simulations per parameter
        :param perturbation: How much to vary parameters (e.g., 0.1 = ±10%)
        :param top_n: Number of top parameters to display
        :param max_params: Maximum number of parameters analyzed per parameter type,
            or None for no limit
        """
        print("=" * 80)
        print("AUTOMATIC SENSITIVITY ANALYSIS")
        print("=" * 80)
        print()

        results = self.identify_critical_parameters(
            num_simulations=num_simulations,
            perturbation=perturbation,
            top_n=top_n,
            max_params=max_params,
        )

        analyzed = results["total_parameters_analyzed"]
        candidates = results["total_candidate_parameters"]
        print(f"Baseline Expected Value: ${results['baseline_ev']:.2f}")
        print(f"Parameters Analyzed: {analyzed} of {candidates}")
        if analyzed < candidates:
            print(
                f"  NOTE: {candidates - analyzed} parameter(s) excluded by "
                f"max_params={max_params} (per parameter type). "
                f"Raise max_params to analyze them."
            )
        print(f"Perturbation: ±{perturbation*100:.0f}%")
        print(f"Simulations per parameter: {num_simulations:,}")
        print()

        print(f"Top {top_n} Most Sensitive Parameters:")
        print("-" * 80)
        print(f"{'Rank':<6} {'Parameter':<35} {'Sensitivity':<15} {'Elasticity':<12}")
        print("-" * 80)

        for i, param in enumerate(results["top_parameters"], 1):
            sensitivity_str = f"${param['sensitivity']:.2f}"
            elasticity_str = f"{param['elasticity']*100:.1f}%"
            print(f"{i:<6} {param['parameter']:<35} {sensitivity_str:<15} {elasticity_str:<12}")

        print("-" * 80)
        print()

        if results["top_parameters"]:
            top_param = results["top_parameters"][0]
            print("Key Finding:")
            print(f"  The most sensitive parameter is: {top_param['parameter']}")
            print(
                f"  A {perturbation*100:.0f}% change in this parameter changes EV by ~${top_param['sensitivity']:.2f}"
            )
            print(
                f"  This represents a {top_param['elasticity']*100:.1f}% change in expected value"
            )
            print()

            # Provide actionable insight
            if "weight" in top_param["parameter"].lower():
                print("  → Focus on improving the probability of this transition")
            elif "cost" in top_param["parameter"].lower():
                print("  → Focus on reducing the cost of this step")
            elif "payoff" in top_param["parameter"].lower():
                print("  → Focus on increasing the value of this outcome")
            print()

    def plot(self, filename):
        """
        Renders the graph to an image file with graphviz layout.

        Requires the optional graphviz extra (``pip install petersburg[graphviz]``, which also
        needs a system Graphviz install) plus networkx and matplotlib from the visualization
        extra.

        :param filename: Path the rendered image is written to
        :return:
        """

        g = self.to_networkx()
        self.graph_draw(g, filename)

    @staticmethod
    def graph_draw(g, filename):
        # pygraphviz is probed first: it is the one plotting dependency no other extra pulls
        # in, so it gets the specific [graphviz] hint rather than a generic dependency list.
        try:
            import pygraphviz  # noqa: F401
        except ImportError as err:
            raise ImportError(
                "the plot function requires pygraphviz, which also needs a system Graphviz "
                "install; install it with the graphviz extra: pip install petersburg[graphviz]"
            ) from err

        try:
            import matplotlib.pyplot as plt
            import networkx as nx
        except ImportError as err:
            raise ImportError("the plot function requires networkx and matplotlib") from err

        # pure graphviz
        # A = nx.to_agraph(g)
        # A.layout(
        #     'dot',
        #     args='-Nfontsize=10 -Nwidth=".2" -Nheight=".2" -Nmargin=0 -Gfontsize=8'
        # )
        # A.draw(filename)

        # bastardization
        plt.figure()
        pos = nx.nx_agraph.graphviz_layout(
            g, prog="dot", args='-Nfontsize=10 -Nwidth=".2" -Nheight=".2" -Nmargin=0 -Gfontsize=8'
        )
        nx.draw(g, pos=pos)
        # edge_labels = nx.get_edge_attributes(g, 'weight')
        # print(edge_labels)
        # nx.draw_networkx_edge_labels(g, pos, labels=edge_labels)
        plt.savefig(filename)
        plt.close()


MAX_INFORMATION_SCENARIOS = 200
MAX_INFORMATION_ACTIONS = 20
INFORMATION_PROBABILITY_TOLERANCE = 1e-9


def _finite_real(value):
    return not isinstance(value, bool) and isinstance(value, numbers.Real) and math.isfinite(value)


def _validate_information_inputs(scenarios, actions, observation, cost):
    if not _finite_real(cost) or cost < 0:
        raise ValidationError(f"cost must be a nonnegative finite number, got {cost!r}")
    if isinstance(actions, (str, bytes)) or not hasattr(actions, "__iter__"):
        raise ValidationError("actions must be a sequence of action labels")
    actions = list(actions)
    if not actions:
        raise ValidationError("actions must contain at least one action")
    if len(actions) > MAX_INFORMATION_ACTIONS:
        raise ValidationError(
            f"at most {MAX_INFORMATION_ACTIONS} actions are supported, got {len(actions)}"
        )
    try:
        unique = len(set(actions))
    except TypeError:
        raise ValidationError("actions must be hashable labels") from None
    if unique != len(actions):
        raise ValidationError("actions must not contain duplicates")
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValidationError("scenarios must be a non-empty dict of scenario id -> spec")
    if len(scenarios) > MAX_INFORMATION_SCENARIOS:
        raise ValidationError(
            f"at most {MAX_INFORMATION_SCENARIOS} scenarios are supported, got {len(scenarios)}"
        )
    total = 0.0
    for name, spec in scenarios.items():
        if not isinstance(spec, dict) or set(spec) != {"probability", "payoffs"}:
            raise ValidationError(
                f"scenario {name!r} must be a dict with exactly 'probability' and 'payoffs'"
            )
        probability, payoffs = spec["probability"], spec["payoffs"]
        if not _finite_real(probability) or probability < 0:
            raise ValidationError(
                f"scenario {name!r} probability must be a nonnegative finite number, "
                f"got {probability!r}"
            )
        total += probability
        if not isinstance(payoffs, dict) or set(payoffs) != set(actions):
            raise ValidationError(
                f"scenario {name!r} must define payoffs for exactly the actions {actions!r}"
            )
        for action, payoff in payoffs.items():
            if not _finite_real(payoff):
                raise ValidationError(
                    f"scenario {name!r} payoff for action {action!r} must be a finite "
                    f"number, got {payoff!r}"
                )
    if abs(total - 1.0) > INFORMATION_PROBABILITY_TOLERANCE:
        raise ValidationError(
            f"scenario probabilities must sum to 1 (tolerance "
            f"{INFORMATION_PROBABILITY_TOLERANCE}), got {total!r}"
        )
    if observation is None:
        groups = [(name,) for name in scenarios]
    else:
        if isinstance(observation, (str, bytes)) or not hasattr(observation, "__iter__"):
            raise ValidationError("observation must be a list of groups of scenario ids")
        groups = []
        seen = set()
        for group in observation:
            if isinstance(group, (str, bytes)) or not hasattr(group, "__iter__"):
                raise ValidationError(f"observation group {group!r} must be a list of scenario ids")
            group = tuple(group)
            if not group:
                raise ValidationError("observation groups must not be empty")
            for name in group:
                if name not in scenarios:
                    raise ValidationError(f"observation names unknown scenario {name!r}")
                if name in seen:
                    raise ValidationError(
                        f"scenario {name!r} appears more than once in observation"
                    )
                seen.add(name)
            groups.append(group)
        missing = [name for name in scenarios if name not in seen]
        if missing:
            raise ValidationError(f"observation does not cover scenarios {missing!r}")
    return actions, groups


def value_of_information(scenarios, actions, observation=None, cost=0.0):
    """
    Exact expected value of information over a finite scenario table.

    Two graphs are built from the same table and solved with :meth:`Graph.optimal_policy`.
    Without information one decision node comes BEFORE the scenario chance, so a single action
    must serve every scenario. With information chance first picks the observed group, and a
    decision node per group then chooses an action before the scenario within that group is
    resolved.

    :param scenarios: ``{scenario_id: {"probability": p, "payoffs": {action: payoff}}}``.
        Probabilities are finite and non-negative and must sum to 1 within ``1e-9``; every
        scenario defines a finite payoff for exactly ``actions``. At most
        ``MAX_INFORMATION_SCENARIOS`` scenarios and ``MAX_INFORMATION_ACTIONS`` actions.
    :param actions: Sequence of distinct, hashable action labels.
    :param observation: Partition of the scenario ids into the groups a study reveals.
        ``None`` means full revelation (every scenario its own group); one group containing
        every scenario means no information.
    :param cost: Nonnegative finite price of the study, subtracted once from the gross value.
    :return: ``{"value_without", "value_with", "gross_value", "net_value", "policy_without",
        "policy_with"}``. ``policy_without`` is the best single action; ``policy_with`` maps
        each observed group (a tuple of scenario ids) to its best action. Groups with zero
        probability are omitted.
    :raises ValidationError: For invalid probabilities, payoff tables, partitions, costs or
        oversized inputs

    >>> from petersburg import value_of_information
    >>> table = {
    ...     "s1": {"probability": 0.5, "payoffs": {"A": 30, "B": 0}},
    ...     "s2": {"probability": 0.5, "payoffs": {"A": 0, "B": 20}},
    ... }
    >>> r = value_of_information(table, ["A", "B"], cost=5)
    >>> r["value_without"], r["value_with"], r["gross_value"], r["net_value"]
    (15.0, 25.0, 10.0, 5.0)
    >>> r["policy_with"]
    {('s1',): 'A', ('s2',): 'B'}
    """
    actions, groups = _validate_information_inputs(scenarios, actions, observation, cost)

    counter = iter(range(1, 10**9))

    def add_actions(spec, parent, names):
        decision_options = {}
        for action in actions:
            act = next(counter)
            spec[act] = {"after": [{"node_id": parent}]}
            decision_options[act] = action
            for name in names:
                spec[next(counter)] = {
                    "payoff": scenarios[name]["payoffs"][action],
                    "after": [{"node_id": act, "weight": scenarios[name]["probability"]}],
                }
        return decision_options

    spec = {0: {"decision": True, "after": []}}
    options = add_actions(spec, 0, list(scenarios))
    value_without, chosen = Graph().from_dict(spec).optimal_policy().values()
    policy_without = options[chosen[0]]

    spec = {0: {"after": []}}
    decisions = {}
    for group in groups:
        mass = sum(scenarios[name]["probability"] for name in group)
        if mass <= 0:
            continue
        node = next(counter)
        spec[node] = {"decision": True, "after": [{"node_id": 0, "weight": mass}]}
        decisions[node] = (group, add_actions(spec, node, group))
    best = Graph().from_dict(spec).optimal_policy()
    value_with = best["value"]
    policy_with = {
        decisions[node][0]: decisions[node][1][choice] for node, choice in best["policy"].items()
    }

    gross = value_with - value_without
    if gross < 0 and -gross <= 1e-9 * max(1.0, abs(value_with), abs(value_without)):
        gross = 0.0
    return {
        "value_without": value_without,
        "value_with": value_with,
        "gross_value": gross,
        "net_value": gross - cost,
        "policy_without": policy_without,
        "policy_with": policy_with,
    }
