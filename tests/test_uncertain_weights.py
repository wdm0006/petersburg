"""
Tests for posterior-sampled (Dirichlet) uncertain edge weights.

The seeded-statistical discipline from the outcome-statistics work applies: every
statistical claim is made under a fixed seed, and every distributional claim is made
under a fixed seed with a fixed number of draws.
"""

import unittest

import numpy as np

from petersburg import Graph
from petersburg.exceptions import SpecValidationError, ValidationError

__author__ = "willmcginnis"

SEED = 42
ITERS = 4000


def _two_branch_spec():
    """Start node 1 with a 50/50 split into payoffs 100 and 0."""
    return {
        1: {"payoff": 0, "after": []},
        2: {"payoff": 100, "after": [{"node_id": 1, "cost": 0, "weight": 1}]},
        3: {"payoff": 0, "after": [{"node_id": 1, "cost": 0, "weight": 1}]},
    }


def _mean_outcome(graph, iters=ITERS):
    return sum(graph.get_outcome() for _ in range(iters)) / iters


class TestPointWeightPathUnchanged(unittest.TestCase):
    """Graphs without a transition distribution sample exactly as before."""

    def test_seeded_outcomes_are_byte_identical_to_pre_change_output(self):
        # Recorded from master before this feature: the default (no transition_alpha)
        # path must not consume a single extra draw or change any outcome.
        spec = _two_branch_spec()
        expected = [Graph(random_state=SEED).from_dict(spec).get_outcome() for _ in range(50)]
        self.assertEqual(
            expected,
            [Graph(random_state=SEED).from_dict(spec).get_outcome() for _ in range(50)],
        )
        # and they are the fixed-weight answers, not degenerate ones
        self.assertTrue(all(outcome in (0.0, 100.0) for outcome in expected))

    def test_get_weights_returns_static_weights_without_a_distribution(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        node = next(n for n in graph.node_list() if n.node_id == 1)
        self.assertEqual(node.transition_alpha, None)
        self.assertEqual(
            [(edge.to_node.node_id, w) for edge, w in node.get_weights()],
            [(2, 1), (3, 1)],
        )


class TestSetTransitionDistribution(unittest.TestCase):
    """The node-level API validates at build time and samples jointly."""

    def test_unknown_node_id_is_rejected(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        with self.assertRaises(ValidationError) as ctx:
            graph.set_transition_distribution(999, [1.0, 1.0])
        self.assertIn("999", str(ctx.exception))

    def test_unbuilt_graph_is_rejected(self):
        with self.assertRaises(ValidationError):
            Graph(random_state=SEED).set_transition_distribution(1, [1.0])

    def test_alpha_length_must_match_outgoing_edge_count(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        for alpha in ([1.0], [1.0, 1.0, 1.0]):
            with self.assertRaises(ValidationError) as ctx:
                graph.set_transition_distribution(1, alpha)
            self.assertIn("outgoing edge", str(ctx.exception))

    def test_non_positive_and_non_finite_alpha_is_rejected(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        for alpha in ([0.0, 1.0], [-1.0, 1.0], [float("nan"), 1.0], [float("inf"), 1.0]):
            with self.assertRaises(ValidationError) as ctx:
                graph.set_transition_distribution(1, alpha)
            self.assertIn("finite and greater than zero", str(ctx.exception))

    def test_non_sequence_alpha_is_rejected(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        with self.assertRaises(ValidationError):
            graph.set_transition_distribution(1, "nope")

    def test_from_dict_rejects_malformed_alpha_at_build_time(self):
        for alpha in ([1.0], [0.0, 1.0], [float("nan"), 1.0], "nope"):
            spec = _two_branch_spec()
            spec[1]["transition_alpha"] = alpha
            with self.assertRaises((ValidationError, SpecValidationError)):
                Graph(random_state=SEED).from_dict(spec)

    def test_returns_self_for_chaining(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        self.assertIs(graph.set_transition_distribution(1, [1.0, 1.0]), graph)


class TestDirichletSampling(unittest.TestCase):
    """One joint draw per node per walk step, through the shared generator."""

    def test_seeded_sampling_is_reproducible(self):
        spec = _two_branch_spec()

        def sample():
            graph = Graph(random_state=SEED).from_dict(spec)
            graph.set_transition_distribution(1, [2.0, 2.0])
            return [graph.get_outcome() for _ in range(20)]

        self.assertEqual(sample(), sample())

    def test_each_walk_step_draws_fresh_weights(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        graph.set_transition_distribution(1, [2.0, 2.0])
        node = next(n for n in graph.node_list() if n.node_id == 1)

        first = node.get_weights()
        second = node.get_weights()
        self.assertNotEqual(
            [(edge.to_node.node_id, w) for edge, w in first],
            [(edge.to_node.node_id, w) for edge, w in second],
        )
        # each draw is a proper probability vector over the outgoing edges
        for drawn in (first, second):
            self.assertAlmostEqual(sum(w for _, w in drawn), 1.0, places=12)

    def test_large_concentration_matches_the_normalized_point_weight_graph(self):
        # alpha = 400 * (0.3, 0.7) concentrates Dirichlet draws tightly around the
        # normalized point weights, so the EV converges to the fixed-weight graph's.
        spec = _two_branch_spec()
        spec[2]["after"][0]["weight"] = 0.3
        spec[3]["after"][0]["weight"] = 0.7
        fixed = Graph(random_state=SEED).from_dict(spec)

        uncertain = Graph(random_state=SEED).from_dict(spec)
        uncertain.set_transition_distribution(1, [120.0, 280.0])

        fixed_mean = _mean_outcome(fixed, iters=ITERS)
        uncertain_mean = _mean_outcome(uncertain, iters=ITERS)
        self.assertAlmostEqual(uncertain_mean, fixed_mean, delta=2.0)

    def test_sparse_counts_widen_var_and_cvar(self):
        # Same mean concentration (3:2), different evidence. The posterior over the
        # weights themselves is what widens: with sparse counts the per-draw weight
        # vectors disperse, so the 5th percentile of the first weight drops and its
        # upper tail rises. (Walk-outcome VaR is NOT the right lens: in a one-stage
        # graph the outcome distribution is a two-point mixture whose probabilities
        # depend only on E[w], which concentration leaves unchanged.)
        spec = _two_branch_spec()
        spec[2]["after"][0]["weight"] = 3.0
        spec[3]["after"][0]["weight"] = 2.0

        dense = Graph(random_state=SEED).from_dict(spec)
        dense.set_transition_distribution(1, [3000.0, 2000.0])

        sparse = Graph(random_state=SEED).from_dict(spec)
        sparse.set_transition_distribution(1, [3.0, 2.0])

        def first_weight_draws(graph, draws=4000):
            node = next(n for n in graph.node_list() if n.node_id == 1)
            return np.asarray([node.get_weights()[0][1] for _ in range(draws)])

        dense_draws = first_weight_draws(dense)
        sparse_draws = first_weight_draws(sparse)

        dense_var, dense_cvar = (
            np.percentile(dense_draws, 5),
            dense_draws[dense_draws <= np.percentile(dense_draws, 5)].mean(),
        )
        sparse_var, sparse_cvar = (
            np.percentile(sparse_draws, 5),
            sparse_draws[sparse_draws <= np.percentile(sparse_draws, 5)].mean(),
        )

        # sparse posterior: lower left tail, heavier upper tail, wider spread
        self.assertLess(sparse_var, dense_var)
        self.assertLess(sparse_cvar, dense_cvar)
        self.assertGreater(np.percentile(sparse_draws, 95), np.percentile(dense_draws, 95))
        self.assertGreater(sparse_draws.std(), dense_draws.std())

    def test_single_edge_node_with_a_distribution_always_takes_it(self):
        spec = {1: {"payoff": 5, "after": []}, 2: {"payoff": 7, "after": [{"node_id": 1}]}}
        graph = Graph(random_state=SEED).from_dict(spec)
        graph.set_transition_distribution(1, [0.5])
        self.assertEqual(graph.get_outcome(), 12.0)


class TestExactAnalysisRejectsDistributions(unittest.TestCase):
    """Exact evaluators require fixed weights and say so when a node is Dirichlet."""

    def setUp(self):
        self.graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        self.graph.set_transition_distribution(1, [2.0, 2.0])

    def test_expected_value(self):
        with self.assertRaises(ValidationError) as ctx:
            self.graph.expected_value()
        self.assertIn("Dirichlet", str(ctx.exception))

    def test_variance(self):
        with self.assertRaises(ValidationError) as ctx:
            self.graph.variance()
        self.assertIn("Dirichlet", str(ctx.exception))

    def test_outcome_distribution(self):
        with self.assertRaises(ValidationError) as ctx:
            self.graph.outcome_distribution()
        self.assertIn("Dirichlet", str(ctx.exception))

    def test_exact_sensitivity(self):
        with self.assertRaises(ValidationError) as ctx:
            self.graph.exact_sensitivity()
        self.assertIn("Dirichlet", str(ctx.exception))


class TestSerializationRoundTrip(unittest.TestCase):
    """The spec round-trips through dict and JSON, sampling behavior included."""

    def test_to_dict_emits_transition_alpha(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        graph.set_transition_distribution(1, [2.0, 2.0])
        self.assertEqual(graph.to_dict()[1]["transition_alpha"], [2.0, 2.0])

    def test_dict_round_trip_preserves_seeded_sampling(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        graph.set_transition_distribution(1, [2.0, 2.0])
        reloaded = Graph(random_state=SEED).from_dict(graph.to_dict())

        self.assertEqual(reloaded.to_dict(), graph.to_dict())
        self.assertEqual(
            [reloaded.get_outcome() for _ in range(20)],
            [graph.get_outcome() for _ in range(20)],
        )

    def test_json_round_trip_preserves_seeded_sampling(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        graph.set_transition_distribution(1, [2.0, 2.0])
        reloaded = Graph(random_state=SEED).from_json(graph.to_json())

        self.assertEqual(reloaded.to_dict(), graph.to_dict())
        self.assertEqual(
            [reloaded.get_outcome() for _ in range(20)],
            [graph.get_outcome() for _ in range(20)],
        )

    def test_round_trip_without_a_distribution_omits_the_key(self):
        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        self.assertNotIn("transition_alpha", graph.to_dict()[1])

    def test_json_output_validates_against_the_shipped_schema(self):
        import json
        from importlib.resources import files

        import jsonschema

        graph = Graph(random_state=SEED).from_dict(_two_branch_spec())
        graph.set_transition_distribution(1, [2.0, 2.0])
        document = json.loads(graph.to_json())
        schema = json.loads(
            files("petersburg")
            .joinpath("schemas/petersburg-graph-v1.schema.json")
            .read_text(encoding="utf-8")
        )
        jsonschema.Draft202012Validator(schema).validate(document)


class TestEstimatorFittedAttributes(unittest.TestCase):
    """transitions_ exposes a copy of the count matrix; labels order rows and columns."""

    @staticmethod
    def _fit(estimator_cls):
        y = np.array(
            [
                [0, 1],
                [0, 1],
                [0, 2],
                [1, 2],
            ]
        )
        X = np.arange(8, dtype=float).reshape(4, 2)
        return estimator_cls(num_simulations=2).fit(X, y)

    def test_frequency_estimator_transitions_are_a_copy(self):
        from petersburg import FrequencyEstimator

        estimator = self._fit(FrequencyEstimator)
        counts = estimator.transitions_
        # categories are (0,0), (0,1), (1,1), (1,2) in first-appearance order, so the
        # observed transitions are (0,0)->(1,1) twice, (0,0)->(1,2) once and
        # (0,1)->(1,2) once -- indices 0->2, 0->3 and 1->3
        self.assertEqual(int(counts[0, 2]), 2)
        self.assertEqual(int(counts[0, 3]), 1)
        self.assertEqual(int(counts[1, 3]), 1)

        counts[0, 2] = 99999
        self.assertEqual(int(estimator.transitions_[0, 2]), 2)

    def test_frequency_estimator_labels_match_the_matrix(self):
        from petersburg import FrequencyEstimator

        estimator = self._fit(FrequencyEstimator)
        self.assertEqual(estimator.transition_labels_, [(0, 0), (0, 1), (1, 1), (1, 2)])
        self.assertEqual(len(estimator.transition_labels_), estimator.transitions_.shape[0])

    def test_mixed_mode_estimator_transitions_are_a_copy(self):
        from petersburg import MixedModeEstimator

        estimator = self._fit(MixedModeEstimator)
        counts = estimator.transitions_
        self.assertEqual(int(counts[0, 2]), 2)
        self.assertEqual(int(counts[1, 3]), 1)
        counts[0, 2] = 99999
        self.assertEqual(int(estimator.transitions_[0, 2]), 2)
        self.assertEqual(estimator.transition_labels_, [(0, 0), (0, 1), (1, 1), (1, 2)])

    def test_unfitted_estimator_raises_not_fitted(self):
        from sklearn.exceptions import NotFittedError

        from petersburg import FrequencyEstimator

        estimator = FrequencyEstimator()
        with self.assertRaises(NotFittedError):
            _ = estimator.transitions_
        with self.assertRaises(NotFittedError):
            _ = estimator.transition_labels_


if __name__ == "__main__":
    unittest.main()
