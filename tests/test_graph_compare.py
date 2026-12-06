"""Graph.compare(): schema identity, verdict determinism, text render, error cases."""

import io
import unittest
from unittest.mock import patch

from petersburg import Graph, PetersburgError, ValidationError
from petersburg.graph import _common_random_numbers

PAYLOAD_KEYS = {
    "mean",
    "max",
    "min",
    "count",
    "std",
    "percentiles",
    "p_loss",
    "var_alpha",
    "cvar_alpha",
}
PERCENTILE_KEYS = {"p5", "p25", "p50", "p75", "p95"}


def _exact_graph():
    return Graph().from_dict(
        {
            1: {"payoff": 5, "after": []},
            2: {"payoff": 10, "after": [{"node_id": 1, "cost": 2}]},
            3: {"payoff": -4, "after": [{"node_id": 1, "cost": 3}]},
        }
    )


def _mixed_graph(seed=None):
    # Option 3 carries a Gaussian payoff downstream, so the exact path cannot price it
    return Graph(random_state=seed).from_dict(
        {
            1: {"payoff": 0, "after": []},
            2: {"payoff": 10, "after": [{"node_id": 1, "weight": 3}]},
            3: {"payoff": -4, "after": [{"node_id": 1, "weight": 1}]},
            4: {"type": "gaussian", "mean": 5, "std": 2, "after": [{"node_id": 3, "weight": 1}]},
        }
    )


class TestCompareSchema(unittest.TestCase):
    def test_payload_schema_matches_get_options(self):
        g = _exact_graph()
        report = g.compare()
        simulated = g.get_options(iters=50, distribution=True, alpha=0.05)
        self.assertEqual(report["mode"], "exact")
        self.assertEqual(set(report), {"mode", "options", "verdicts"})
        self.assertEqual(set(report["options"]), {2, 3})
        for key, payload in report["options"].items():
            self.assertEqual(set(payload), PAYLOAD_KEYS, key)
            self.assertEqual(set(payload["percentiles"]), PERCENTILE_KEYS)
            self.assertEqual(set(payload), set(simulated[key]), key)

    def test_exact_payload_values(self):
        report = _exact_graph().compare()
        self.assertEqual(report["options"][2]["mean"], 13.0)
        self.assertEqual(report["options"][3]["mean"], -2.0)
        self.assertEqual(report["options"][3]["p_loss"], 1.0)
        self.assertEqual(report["options"][2]["count"], 1)

    def test_simulated_path_matches_get_options(self):
        g = _mixed_graph(seed=11)
        report = g.compare(iters=200, random_state=42)
        self.assertEqual(report["mode"], "simulated")
        # the simulated path is get_options over one shared seeded stream, so a
        # get_options run under the identical context must reproduce it exactly
        with _common_random_numbers(g.node_list(), 42):
            simulated = g.get_options(iters=200, distribution=True, alpha=0.05)
        for key, payload in report["options"].items():
            self.assertEqual(set(payload), PAYLOAD_KEYS, key)
            self.assertEqual(payload["count"], 200, key)
            self.assertEqual(payload["mean"], simulated[key]["mean"], key)

    def test_option_filter_preserves_order(self):
        report = _exact_graph().compare(option_node_ids=[3, 2])
        self.assertEqual(list(report["options"]), [3, 2])
        self.assertEqual(report["verdicts"]["max_ev"], 2)

    def test_empty_graph_verdicts_are_none(self):
        g = Graph().from_dict({1: {"payoff": 5, "after": []}})
        report = g.compare()
        self.assertEqual(report["mode"], "exact")
        self.assertEqual(report["options"], {})
        self.assertEqual(report["verdicts"], {"max_ev": None, "min_var": None})


class TestCompareVerdicts(unittest.TestCase):
    def test_verdicts_pick_max_ev_and_min_var(self):
        report = _exact_graph().compare()
        # option 2 carries var_alpha 13.0 against option 3's -2.0, so the safest
        # verdict is the least-bad downside tail, not the lowest quantile
        self.assertEqual(report["verdicts"], {"max_ev": 2, "min_var": 2})

    def test_tie_resolves_to_smallest_node_id(self):
        g = Graph().from_dict(
            {
                1: {"payoff": 0, "after": []},
                7: {"payoff": 5, "after": [{"node_id": 1}]},
                4: {"payoff": 5, "after": [{"node_id": 1}]},
            }
        )
        report = g.compare()
        self.assertEqual(report["verdicts"]["max_ev"], 4)
        self.assertEqual(report["verdicts"]["min_var"], 4)

    def test_parallel_option_tiebreak(self):
        g = Graph().from_dict(
            {
                1: {"payoff": 0, "after": []},
                2: {"payoff": 5, "after": [{"node_id": 1}, {"node_id": 1}]},
            }
        )
        report = g.compare()
        self.assertEqual(set(report["options"]), {2, (2, 1)})
        self.assertEqual(report["verdicts"]["max_ev"], 2)

    def test_min_var_names_least_bad_downside_tail(self):
        # regression for the 0.7.0 verdict: a certain +50 in-house option must beat
        # a vendor option whose 5th percentile is -50. Under the 0.7.0 comparison
        # (lowest var_alpha) this test fails by naming the vendor option.
        g = Graph().from_dict(
            {
                1: {"payoff": 0, "after": []},
                2: {"payoff": 50, "after": [{"node_id": 1}]},
                3: {
                    "payoff": 0,
                    "after": [{"node_id": 1}],
                },
                4: {"payoff": 60, "after": [{"node_id": 3, "weight": 0.9}]},
                5: {"payoff": -50, "after": [{"node_id": 3, "weight": 0.1}]},
            }
        )
        report = g.compare(random_state=7)
        self.assertEqual(report["verdicts"]["min_var"], 2)

    def test_exact_path_is_seed_independent(self):
        g = _exact_graph()
        first = g.compare(random_state=1)
        second = g.compare(random_state=999)
        self.assertEqual(first["options"], second["options"])
        self.assertEqual(first["verdicts"], second["verdicts"])

    def test_simulated_determinism_under_seed(self):
        g = _mixed_graph()
        first = g.compare(iters=300, random_state=7)
        second = g.compare(iters=300, random_state=7)
        self.assertEqual(first["options"], second["options"])
        self.assertEqual(first["verdicts"], second["verdicts"])

    def test_simulated_seed_does_not_disturb_graph_stream(self):
        # compare's draws come from its own seeded generator, so the graph's own
        # generator state is untouched — unlike a plain get_options call
        g = _mixed_graph(seed=5)
        state_before = g.rng.bit_generator.state
        g.compare(iters=100, random_state=3)
        self.assertEqual(g.rng.bit_generator.state, state_before)


class TestCompareText(unittest.TestCase):
    def test_text_render(self):
        g = _exact_graph()
        with patch("sys.stdout", new=io.StringIO()) as fake:
            result = g.compare(format="text")
        output = fake.getvalue()
        self.assertIsNone(result)
        self.assertIn("OPTION COMPARISON (exact statistics)", output)
        self.assertIn("Payoff model", output)
        self.assertIn("fixed(10)", output)
        self.assertIn("Max expected value: option 2", output)
        self.assertIn("Min risk at alpha 0.05: option 2", output)

    def test_gaussian_payoff_not_rendered_as_bare_mean(self):
        g = Graph().from_dict(
            {
                1: {"payoff": 0, "after": []},
                2: {"type": "gaussian", "mean": 5, "std": 2, "after": [{"node_id": 1}]},
            }
        )
        with patch("sys.stdout", new=io.StringIO()) as fake:
            g.compare(format="text")
        self.assertIn("gaussian(mean=5, std=2)", fake.getvalue())
        self.assertNotIn("fixed(5)", fake.getvalue())

    def test_dict_path_prints_nothing(self):
        g = _exact_graph()
        with patch("sys.stdout", new=io.StringIO()) as fake:
            g.compare()
        self.assertEqual(fake.getvalue(), "")


class TestCompareErrors(unittest.TestCase):
    def test_unknown_option_id_raises_petersburg_error(self):
        with self.assertRaises(PetersburgError):
            _exact_graph().compare(option_node_ids=[99])
        with self.assertRaises(ValidationError):
            _exact_graph().compare(option_node_ids=[(2, 1)])

    def test_bad_format(self):
        with self.assertRaises(ValidationError):
            _exact_graph().compare(format="json")

    def test_bad_alpha(self):
        with self.assertRaises(ValidationError):
            _exact_graph().compare(alpha=1.5)
        with self.assertRaises(ValidationError):
            _exact_graph().compare(alpha="0.5")

    def test_bad_iters(self):
        with self.assertRaises(ValidationError):
            _exact_graph().compare(iters=1)
        with self.assertRaises(ValidationError):
            _exact_graph().compare(iters=0)

    def test_bad_random_state(self):
        with self.assertRaises(ValidationError):
            _exact_graph().compare(random_state="7")

    def test_unbuilt_graph(self):
        with self.assertRaises(ValidationError):
            Graph().compare()


if __name__ == "__main__":
    unittest.main()
