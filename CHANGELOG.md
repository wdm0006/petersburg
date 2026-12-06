# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.1] - 2026-12-06

This is a patch release fixing the `Graph.compare()` `min_var` verdict.

### Fixed

- `Graph.compare()`'s `min_var` verdict was backwards: it selected the option with the
  **lowest** alpha-quantile of payoffs, rewarding the deepest loss tail while reporting
  "Min risk". It now selects the option with the **highest** alpha-quantile of payoffs
  (the least-bad downside tail), which is the risk-minimizing choice. This is a visible
  behavior change for anyone consuming `min_var` from 0.7.0 reports: the verdict may
  flip to a different option, correctly.

## [0.7.0] - 2026-12-06

This release adds the `Graph.compare()` decision report, posterior-sampled uncertain
edge weights, and an optional FastMCP server exposing the analysis API, and ships a
Pillow security floor for the `visualization` extra.

### Added

- `petersburg.mcp_server` — a FastMCP server exposing the decision-analysis API to MCP
  clients over stdio, installed behind the new `[mcp]` extra (fastmcp; Python >= 3.10) and
  runnable with the new `petersburg-mcp` console script. The server holds an in-memory
  graph store (id -> Graph, single user) and its tools are thin wrappers over the public
  API: `build_graph` (validated `Graph.from_dict`), `get_options`, `compare` (the
  `Graph.compare` decision report, machine-readable), `simulate` (`Graph.get_outcome`),
  `analyze_sensitivity`, `identify_critical_parameters`, and `export_mermaid`
  (`Graph.to_mermaid`). `PetersburgError` and subclasses surface as clean tool-error
  messages, never tracebacks; unknown graph ids are clean errors. fastmcp is also in the
  `dev` extra so the CI test job runs the in-memory-client test suite
  (`tests/test_mcp_server.py`, build -> get_options -> compare end to end plus error
  mapping); the module is included in the explicit `packages = ["petersburg"]` list, so
  pip installs it.
- `Graph.set_transition_distribution(node_id, alpha)` makes a node's transition weights
  posterior-sampled: each walk step that reaches the node draws one joint weight vector
  from `Dirichlet(alpha)` (one draw per node per step, never an independent posterior per
  edge) and picks among its outgoing edges by it. `alpha` supplies one finite positive
  concentration per outgoing edge and is validated at build time (`ValidationError` on a
  length mismatch or a non-finite/non-positive entry), not at first sample. Sampling runs
  through the node's shared RNG, so seeded graphs stay reproducible, and nothing is
  cached. The spec key `"transition_alpha"` round-trips through `from_dict`/`to_dict` and
  `from_json`/`to_json`. The exact evaluators (`expected_value`, `variance`,
  `outcome_distribution`, `exact_sensitivity`) require fixed transition weights and raise
  `ValidationError` on a Dirichlet-weighted node.
- `FrequencyEstimator.transitions_` and `MixedModeEstimator.transitions_` expose the raw
  integer transition-count matrix after `fit` as an ndarray copy (mutating it cannot
  corrupt the estimator), with `transition_labels_` giving the `(layer, value)` category
  per row/column in fitted (first-appearance) order. In `MixedModeEstimator`,
  classifier-backed transitions keep their counts there but stay point-resolved: the
  classifier's predicted probabilities, not the counts, drive their simulation.
- `Graph.compare(option_node_ids=None, alpha=0.05, iters=10000, random_state=None,
  format="dict")` builds a decision report comparing the start node's options on value and
  risk. Per-option payloads reuse the `get_options(distribution=True)` schema verbatim; where
  the graph is exact-eligible they are computed from the true outcome distribution
  (`mode="exact"`, no random draws, `count` the distinct supported outcomes), otherwise they
  fall back to seeded simulation over a compare-controlled random stream (`mode="simulated"`)
  that leaves the graph's own generator untouched. `verdicts` names the best option per
  criterion (`max_ev`, `min_var`) with deterministic smallest-node-id tiebreaks, including
  `(node_id, occurrence)` parallel options. `format="text"` prints a zero-dependency
  comparison table (following `print_sensitivity_report`, with type-aware payoff models via
  the serialization `_payoff_spec`, so a Gaussian payoff node never renders as its bare mean)
  and returns `None`; the dict format never prints. Unknown option ids raise `ValidationError`.

### Security

- The `visualization` extra now requires `pillow>=13.0.0` on Python 3.11+ (fixes
  GHSA-g7cr-3p24-7wf7, which affects Pillow >=9.4,<13), and `uv.lock` selects Pillow 13.0.0
  there. Pillow 13 requires Python 3.11, so Python 3.9 and 3.10 keep installing older Pillow
  (11.3.0 and 12.x respectively) that remains affected by that advisory; this is not remediated
  and Python support is unchanged. Petersburg only saves generated figures and has no direct
  `PIL.Image.open` call; no exploit is demonstrated.

## [0.6.0] - 2026-11-12

This release adds exact value-of-information analysis over finite scenario tables.

### Added

- `petersburg.value_of_information(scenarios, actions, observation=None, cost=0.0)` computes
  the exact value of information over a finite scenario table by solving a no-information
  graph (decide, then chance) and an informed graph (chance over observed groups, then decide)
  with `optimal_policy()`. `observation` is a partition of the scenarios (`None` is full
  revelation; one group is no information). Returns the values, gross and net value and both
  policies; inputs are bounded and validated with `ValidationError`.

### Changed

- `examples/decision_vs_research.py` is now an importable, deterministic exact walkthrough of
  the value of perfect information: paired graphs built from one joint scenario table, solved
  with `optimal_policy()`/`apply_policy()`, reporting no-information value, perfect-information
  value, gross EVPI and net improvement after an explicit information cost. It replaces the
  Monte Carlo illustration and still runs in CI. It now calls `value_of_information()`.

## [0.5.0] - 2026-10-18

This release adds deterministic evaluation, initial-option risk comparison and exact
multi-stage decision policies alongside simulation, plus portable JSON models and
sensitivity charts.

### Added

- `Graph.expected_value()` and `Graph.expected_options()` compute exact expected net
  payoffs for numeric-weight graphs without simulation, including start payoffs and
  edge costs. Option keys match `get_options()`, including parallel options.
- `Graph.variance()` and `Graph.std()` compute exact population spread. Moment evaluators
  reject unsupported classifier weights and non-finite required moments; Pareto means
  require `alpha > 1` and variances require `alpha > 2` on positive-probability paths.
- `Graph.outcome_distribution(max_outcomes=10000)` and `Graph.option_distributions()`
  compute exact probability masses for fixed-payoff graphs. Equal outcomes merge, and
  the support cap bounds each node's distribution; unsupported reachable models and
  support overflow raise `ValidationError`.
- `Graph.option_statistics(alpha=0.05, max_outcomes=10000)` summarizes exact option
  distributions with mean, population standard deviation, loss probability and discrete
  VaR/CVaR. VaR is the smallest outcome reaching cumulative mass alpha; CVaR is the
  probability-weighted mean at or below it, including the whole boundary atom.
- `Graph.exact_sensitivity()` ranks weights, costs and payoffs by perturbing exact
  expected values without sampling or a parameter cap, preserves random state, and
  produces reports compatible with `Graph.plot_sensitivity()`.
- `Graph.plot_sensitivity()` returns a matplotlib tornado chart from sampled or exact
  sensitivity reports, with top-N selection and optional file output. Requires the
  `visualization` extra.
- `Graph.to_json(indent=None)` / `Graph.from_json(text)` save and load version-1
  `petersburg-graph` documents, preserving integer/string node IDs and converting NumPy
  scalars to plain numbers. RNG state is omitted; unsupported IDs, classifier weights
  and unknown formats/versions are rejected.
- A packaged draft 2020-12 JSON Schema describes version-1 model structure for external
  tooling. Graph semantics and numeric constraints still require loader validation.
- Decision nodes: `from_dict` accepts `"decision": True` on any node, and
  `Graph.optimal_policy()` / `Graph.apply_policy()` find and fix the exact optimal choice
  at every stage by backward induction. Exact evaluators and simulators raise
  `ValidationError` on a graph with unresolved decision nodes; `to_dict`/`to_json`
  round-trip the flag and omit it when false.
- A PEP 561 `py.typed` marker exposes inline types to downstream type checkers.
- `examples/exact_analysis.py` demonstrates exact evaluation, option risk, sensitivity,
  Mermaid export and a tornado chart; `examples/sensitivity_tornado.py` demonstrates
  sensitivity plotting. Both run in CI.
- `examples/sequential_policy.py` compares `optimal_policy()` with an always-continue
  policy on a continue-or-abandon model, with exact expected value, outcome distribution
  and loss probability for each; it runs in CI.

### Fixed

- Distribution nodes reject non-real, non-finite and out-of-domain parameters at
  construction with `ValidationError`, including through `Graph.from_dict`. Zero
  standard deviations, equal uniform bounds and existing dictionary defaults remain valid.

### Changed

- Mypy now passes and blocks CI, with installed-wheel checks for inline typing support.
  Type cleanup does not change runtime behavior.
- Updated the development lockfile, including urllib3 2.8.0 (from 2.7.0).

## [0.4.0] - 2026-10-03

This release corrects three silent-wrong-answer bugs: sensitivity rankings that were mostly
sampling noise, `from_adj_matrix` rejecting multi-source matrices, and `predict_proba`
columns misaligned with `classes_` ordering. Sensitivity output changes materially, and
`analyze_sensitivity(baseline_ev=...)` now requires `analysis_seed=`.

### Changed

- **Sensitivity analysis now pairs its arms with common random numbers, so reported
  magnitudes drop substantially and rankings will differ from 0.3.0 and earlier.**
  `analyze_sensitivity()` previously drew its baseline and each perturbation arm from
  three independent Monte Carlo samples, so every reported `sensitivity` was the true
  effect plus a sampling-error term that did not shrink relative to it; on graphs with
  meaningful outcome variance that term dominated and the ranked report was largely
  noise. The baseline and both arms of every parameter now replay one shared stream of
  random draws. Costs and payoffs gain an exact bound this way — an edge cost never
  enters edge selection and a fixed payoff consumes no draws, so
  `sensitivity <= perturbation * abs(value)` now holds with probability 1, where before
  it was violated by up to three orders of magnitude. Edge-weight rankings improve in
  magnitude but remain seed-dependent: perturbing a weight changes which edge is
  selected, at which point the two streams legitimately diverge.
- `analyze_sensitivity()` accepts and reports `analysis_seed`, the seed for that shared
  stream. It is derived from the graph's own generator when it has one (without
  consuming it, so seeded analyses repeat exactly and a caller's own stream is
  undisturbed) and from system entropy otherwise. `identify_critical_parameters()`
  threads one seed alongside its shared baseline, so its merged table stays comparable
  across all three parameter types.
- **Breaking:** passing `baseline_ev=` to `analyze_sensitivity()` without the matching
  `analysis_seed=` now raises `ValidationError`. A baseline drawn under a different
  stream than the arms silently reintroduces the unpaired estimator, so the pair is
  required rather than assumed.

### Fixed

- `Graph.from_adj_matrix()` no longer drops predecessor-free columns, so a matrix with more
  than one source builds the graph its docstring describes: every column becomes a node and
  every node without predecessors becomes a child of the synthetic root. Previously only
  column 0 could be a source, and any other source was deleted from the specification,
  making nodes that referenced it fail with a misleading unknown-predecessor error. The
  `labels` parameter is retained for backward compatibility but no longer affects
  construction.
- Order estimator `classes_` and `predict_proba()` columns lexicographically, matching
  scikit-learn's classifier convention and preventing metrics from associating probabilities
  with the wrong labels.

## [0.3.0] - 2026-09-08

Draft release notes for 0.3.0 (consolidated). This release makes the library's surface
honest and keeps what the simulation already computes: both estimators meet the
scikit-learn contract (`predict_proba`, fitted attributes, tunable constructor
hyperparameters, one-dimensional `predict`), validation failures flow through a
`PetersburgError` hierarchy, graphs round-trip through `to_dict()`/`from_dict()`, and
`get_options()` can report per-option outcome distributions (std, percentiles, loss
probability, VaR/CVaR, raw samples) instead of point estimates only. The documentation
was overhauled alongside: the README quickstart's inverted node labels were repaired,
the agent tooling guide (`CLAUDE.md`) was rewritten for the current uv/pytest workflow,
phantom API references in `examples/README.md` were corrected, and a minimal Sphinx
scaffold now builds under `docs/`.

### Added

- Exception hierarchy for the public API. `petersburg.PetersburgError` is the base class for every
  error petersburg raises on invalid use. `petersburg.ValidationError` (a `PetersburgError` and a
  `ValueError`) is raised by validation of adjacency matrices, sensitivity arguments, estimator
  targets and feature matrices, node payoffs, and transition weights. `petersburg.SpecValidationError`
  (a `ValidationError` that is also an `AttributeError`) is raised for invalid graph specifications,
  which previously escaped as a bare `AttributeError` from `Graph.from_dict()`. Existing
  `except ValueError` and `except AttributeError` callers keep working unchanged.
- **`predict_proba` on both estimators.** `FrequencyEstimator.predict_proba()` and
  `MixedModeEstimator.predict_proba()` return an `(n_samples, n_classes)` array whose rows sum
  to 1, derived from the same per-sample simulated terminal distribution `predict()` consumes:
  observed transition frequencies for the frequency estimator, and the trained per-transition
  classifiers' probabilities through the graph's edges for the mixed-mode estimator. Columns
  follow `classes_`, and with a seeded `random_state` the modal label always matches
  `predict()`.
- **scikit-learn fitted-state contract.** Both estimators expose `classes_` (the terminal-layer
  labels in first-appearance order) and `n_features_in_` after `fit()`, so
  `sklearn.utils.validation.check_is_fitted` works alongside the existing explicit
  `NotFittedError` messages. `FrequencyEstimator.fit(X=None, y)` fits without features, in which
  case `n_features_in_` is absent.
- **`MixedModeEstimator.partial_fit()`.** The mixed-mode estimator now updates an already-fitted
  model's transition frequencies with the same semantics as `FrequencyEstimator.partial_fit()`:
  unfitted estimators delegate to `fit()`, and unseen categories are rejected. Per-transition
  classifiers are only trained during `fit()`, when each transition's full training subset is
  available. Both `partial_fit()` implementations accept scikit-learn's incremental `classes`
  argument for API compatibility; the category set is learned from the data, so it is not
  enforced.
- **Outcome distributions in `get_options()`.** Opt-in `distribution=True` augments each option's
  stats with `std`, `percentiles` (`p5`/`p25`/`p50`/`p75`/`p95`), `p_loss` (fraction of simulated
  outcomes strictly below zero), `var_alpha` and `cvar_alpha` (value-at-risk and expected shortfall
  in outcome space, at quantile level `alpha`, default 0.05), and `return_samples=True` also returns
  each option's raw per-walk outcome samples. Default output is unchanged.
- `Graph.to_dict()`, the inverse of `Graph.from_dict()`. Serializes nodes (including the per-type
  distribution payoff parameters), edge costs, and numeric transition weights into the exact dict
  format `from_dict()` consumes, with deterministic node and edge ordering shared with the other
  graph exports. For any graph with numeric weights, the round trip is exact:
  `Graph().from_dict(g.to_dict()).to_dict() == g.to_dict()`. Estimator-object (classifier) weights
  are not round-trippable and raise `ValidationError` on serialize; rebuild such graphs with
  numeric weights and attach classifiers after `from_dict()`.
- `petersburg.__version__`, resolved from installed package metadata with a graceful fallback for
  contexts where the package is not installed.

### Changed

- **`predict()` returns a one-dimensional label array.** Both estimators return shape
  `(n_samples,)` instead of `(n_samples, 1)`, with the fitted terminal labels introduced in
  0.2.0 unchanged. `score()` compares predictions in the observed terminal column's dtype, so
  terminal-label accuracy now also works against integer path targets (it previously raised a
  mixed-target `ValueError` from sklearn's metrics).
- **Mixed-mode hyperparameters are constructor parameters.** `MixedModeEstimator` takes
  `min_samples=100`, `clf=None`, and `clf_args=None`, stored verbatim per the scikit-learn
  parameter contract so `get_params()`, `set_params()`, and `clone()` see exactly what was
  passed. `clf=None` resolves to a fresh `LogisticRegression()` at fit time, and `clf_args=None`
  resolves to an empty argument dict. `GridSearchCV` can tune `min_samples` and nested
  classifier arguments such as `clf__C` (pass `clf=LogisticRegression()` when tuning nested
  keys, or search over `clf` values directly), and a `Pipeline` reaches them as `est__clf__C`.
- `Graph.plot()` now raises an `ImportError` that names the new `[graphviz]` extra
  (`pip install petersburg[graphviz]`) when pygraphviz is missing, instead of a generic dependency
  list. pyproject declares the `[graphviz]` optional dependency group (pygraphviz), included in the
  `all` extra.

### Removed

- Dead `FrequencyEstimator._get_normalized_adj_matrix()` method, which had no callers.

### Documentation

- Repaired the README quickstart: the graph dictionary had its start and terminal nodes
  labeled in reverse (the start node is the one with an empty `after` list), and the
  30%/70% comments sat on edges where weights have no effect (a node's single outgoing
  edge is always taken). The example now puts the weights on the start node's outgoing
  edges, states the example's actual expected value (≈ −$11.50), and documents the
  dictionary convention (empty `after` = start node, `after` lists are predecessors).
- Rewrote `CLAUDE.md` for the current toolchain: it still instructed
  `pip install -r requirements.txt` (file gone), `python setup.py install`, `nosetests`,
  and Travis CI. It now documents the uv/pytest/ruff/black/mypy workflow, the GitHub
  Actions CI jobs, and the same graph-dictionary and estimator conventions as
  `.obvious/obvious.md`.
- Fixed phantom API references in `examples/README.md`: `g.simulate()`,
  `g.get_probability_of_success()`, and `g.mermaid()` do not exist (real equivalents:
  `get_outcome()`, `get_options()`, `to_mermaid()`), and `print.py` was described as
  exporting DOT, which is not a supported export.
- Added a minimal Sphinx scaffold under `docs/`, matching the `docs` extra that
  previously declared sphinx against a directory that did not exist;
  `sphinx-build -b html docs docs/_build` builds clean.
- Documented the wave's new surfaces in the README and the Sphinx docs: the error
  hierarchy, the estimator scikit-learn contract (`predict_proba`, `classes_`,
  `n_features_in_`, `partial_fit`, tunable constructor hyperparameters), `to_dict()`
  serialization, `get_options()` outcome-distribution kwargs, and `Graph.plot()`'s
  `[graphviz]` extra requirement (pygraphviz plus a system Graphviz install).
- Verified the README badges against CI: the Python-versions badge already matches
  `requires-python >=3.9` and the 3.9–3.14 CI matrix, and both badge URLs resolve
  (no change needed).

## [0.2.0] - 2026-08-26

First release published to PyPI since `0.0.1`. The `0.1.0` section below was tagged in the
changelog but is not on PyPI, so installing from PyPI today still gets `0.0.1` (uploaded 2016-01-16);
upgrading to `0.2.0` picks up everything in both sections.

### Added

- **Distribution-based payoff nodes.** A node's payoff can now be sampled from a distribution
  instead of being a fixed number. `UniformNode`, `GaussianNode`, `LogNormalNode`, and
  `PowerLawNode` are exported from `petersburg`, and `Graph.from_dict()` selects one through a
  per-node `type` key (`"fixed"` (default), `"uniform"`, `"gaussian"`, `"lognormal"`,
  `"powerlaw"`) alongside the matching parameters, e.g.
  `{"type": "gaussian", "mean": 100, "std": 25, "after": [...]}`. The accepted spellings are
  available as `petersburg.graph.NODE_TYPES`. Sensitivity analysis scales these nodes correctly:
  Gaussian scales mean and standard deviation, log-normal shifts `mu` while preserving `sigma`,
  and power-law scales `scale` while preserving `alpha`.
- **Seedable simulation.** `Graph(random_state=...)` accepts an integer seed or an existing
  `numpy.random.Generator` and shares one generator with every node it builds, so edge selection
  and every stochastic payoff draw are reproducible. With the default `None`, graphs continue to
  draw from the global `numpy.random` stream.
- **Reproducible estimator predictions.** `FrequencyEstimator` and `MixedModeEstimator` take
  `random_state=None`, stored verbatim per the scikit-learn `get_params`/`clone` contract and
  passed to the graph each `predict()` builds. With an integer seed, repeated `predict()` calls on
  one fitted estimator return identical output.
- **Estimator `score()`.** Both estimators implement `score(X, y, sample_weight=None)` as accuracy
  between the predicted terminal labels and the final column of the path target. The inherited
  `ClassifierMixin.score()` previously raised a mixed-target `ValueError` on any real two-layer
  target.
- **Feature vectors in option comparison.** `Graph.get_options(..., feature_vector=...)` forwards
  features to classifier-weighted edges, so classifier-backed graphs can compare initial options.
  Previously those edges received `None` and scikit-learn raised.
- **Richer NetworkX export.** `Graph.to_networkx()` attaches each node's `payoff` and each edge's
  `cost` and transition `probability` (`None` for a classifier-weighted edge) alongside the
  pre-existing `weight`.
- **Sensitivity analysis controls and reporting.** `analyze_sensitivity()`,
  `identify_critical_parameters()`, and `print_sensitivity_report()` accept `max_params`
  (default 10, `None` for unlimited), applied per parameter type. Results report
  `candidate_parameters`, `parameters_analyzed`, and `max_params`, and the printed report says
  `Parameters Analyzed: N of M` so a truncated analysis is no longer silent.
  `analyze_sensitivity()` also accepts a precomputed `baseline_ev`.
- **Public validation helpers.** `petersburg.graph.NODE_TYPES`,
  `petersburg.graph.SENSITIVITY_PARAMETER_TYPES`, `petersburg.graph.validate_sample_count()`, and
  `petersburg.nodes.is_numeric_weight()`.
- **New optional extras.** `examples` (pandas plus `petersburg[visualization]`, everything the
  bundled scripts need) and `all` (`dev`, `visualization`, `docs`, `examples`).

### Changed

- **BREAKING** — `FrequencyEstimator.predict()` and `MixedModeEstimator.predict()` now return the
  fitted label of the simulated terminal category rather than that category's internal index into
  `_categories`. The returned array is object-dtype, so non-numeric (e.g. string) labels round-trip
  instead of being coerced into a float array. *Migration:* if you wrote `labels[int(pred)]`, drop
  the lookup and use `pred` directly; if you bucketed the float indices (e.g. with
  `np.histogram`), count the labels instead. This matches the scikit-learn contract that `predict`
  returns fitted labels, and is what makes `score()` meaningful.
- **BREAKING** — `Graph.get_options()` no longer collapses parallel first options. When two or more
  of the start node's edges reach the *same* destination, the second and later are keyed
  `(node_id, occurrence)` (occurrence counting from 1) instead of silently overwriting the earlier
  entry. *Migration:* graphs whose initial options all have distinct destinations are unaffected and
  keep plain node-id keys; if you have parallel first options, expect tuple keys for the duplicates
  — and note you were previously losing one of those options entirely.
- **BREAKING** — `Graph.get_options()` values now include one sample of the start node's own payoff,
  putting option values on the same scale as `get_outcome()`. *Migration:* option values shift by
  the start payoff. Graphs with the usual payoff-0 start node see no change; relative ranking is
  unaffected in every case.
- **BREAKING** — `Graph.to_mermaid()` emits sanitized, prefixed node identifiers
  (`node_<sanitized-id>`, collisions suffixed from 2) with the original id preserved in the quoted
  display label. Previously the raw node id was interpolated as the Mermaid identifier, so ids
  containing a space, `$`, parentheses, a quote, or the Mermaid keywords `end`/`graph` produced
  plausible-looking text that no renderer would parse. *Migration:* text that matches on the
  emitted identifier (e.g. `0(` or `class 0 terminal`) must match `node_0` instead. Diagram
  appearance is unchanged.
- **BREAKING** — Python 3.8 is no longer supported; `requires-python` is `>=3.9`. CI covers
  3.9 through 3.14. Nothing is known to break on 3.8; the claim was simply untested.
- **Invalid inputs now raise descriptive errors instead of silently misbehaving.** Each of these was
  previously accepted and produced a wrong answer, an opaque `KeyError`/`IndexError`/`AttributeError`
  from deep inside the library, or a well-formed but empty report. Code that was passing valid input
  is unaffected.
  - `Graph.from_dict()` rejects unknown node `type` values, `after` entries naming a node id absent
    from the specification, and cyclic specifications (with the cycle path in the message). A failed
    rebuild leaves any existing `start_node` intact.
  - `Graph.from_adj_matrix()` coerces array-likes with `np.asarray` and rejects non-2D, non-square,
    non-real-numeric, infinite, and negative matrices before building anything. `NaN` is still the
    absent-edge marker.
  - Transition weights are validated at selection time: each must be finite and non-negative and
    their total positive and finite, whether it came from `add_outcome`, a dictionary spec, an
    adjacency matrix, or a classifier's `predict_proba`. A single zero weight beside a positive one
    is still valid.
  - `analyze_sensitivity()` rejects an unrecognized `parameter_type` (previously a typo such as
    `"payoff"` for `"payoffs"` returned an empty report after burning the baseline simulations) and
    requires `0 < perturbation < 1`.
  - Sample counts are validated at the API boundary: `Graph.get_options(iters=...)`,
    `analyze_sensitivity(num_simulations=...)`, `identify_critical_parameters(num_simulations=...)`,
    and both estimators' `num_simulations` must be positive integers.
    `Graph.get_outcome(iters=...)` is deliberately excluded — zero bankroll iterations coherently
    returns the starting bank.
  - Estimator path targets (`y`) must be a populated 2D array with at least two decision layers, at
    `fit()` and `partial_fit()`, before any fitted state is touched. Plain lists of lists are now
    accepted where they previously failed on `.shape`.
  - Estimator feature matrices (`X`) must be 2D at `predict()`, `score()`, and
    `MixedModeEstimator.fit()`, which additionally requires `X` and `y` to have the same number of
    rows. `FrequencyEstimator.fit(None, y)` is unchanged and still documented as ignoring `X`.
  - Calling `predict()` or `score()` before `fit()` raises scikit-learn's `NotFittedError` naming
    the class, instead of `AttributeError: 'NoneType' object has no attribute 'shape'`.
  - `FrequencyEstimator.partial_fit()` raises a `ValueError` naming the estimator, value, and column
    for a category outside the fitted set, instead of a bare `(0, 'b') is not in list`.
- **Transition probabilities in exports are normalized.** `Graph.to_networkx()` edge `probability`
  values sum to one per fully numeric source, and `Graph.to_mermaid()` labels multi-way branches
  with those normalized values. Previously the raw relative weight was exported, so a 3/1 branch
  reported `3` and `1` rather than `0.75` and `0.25`. Any classifier-weighted sibling makes the
  static probability `None` for that whole source; a sole-outcome edge exports `1.0` and omits the
  Mermaid `P:` label.
- `Graph.to_networkx()` adds nodes and edges in a stable order (start node first, then ascending
  node id; edges sorted by endpoints, cost, and outcome position) instead of iterating
  identity-hashed sets, so a returned `DiGraph` iterates identically across processes. A `DiGraph`
  still holds one edge per node pair, so parallel edges collapse — but which one survives is now
  deterministic rather than decided by set order.
- `Graph.to_mermaid()` is likewise deterministic and start-node-first, so repeated exports are
  byte-for-byte identical and `max_nodes` truncation can no longer drop the start node.
- Sensitivity analysis selects its candidate parameters deterministically (sorted by node/edge id)
  rather than slicing an identity-hashed set, so the same graph analyzes the same parameters on
  every run.
- Edge-weight sensitivity skips edges that are their source node's only outcome. Transition weights
  are relative, so such a weight is mathematically inert; it no longer consumes a `max_params` slot,
  burns simulations, or gets recommended for improvement.
- `Node.get_nodes()`/`get_edges()` — and therefore `Graph.node_list()`, `edge_list()`,
  `to_networkx()`, `to_mermaid()`, and all sensitivity analysis — visit each node once instead of
  enumerating every distinct path. On a converging DAG this is the difference between exponential
  and linear: a 46-node layered graph went from roughly 8 seconds to well under a millisecond.
  `Node.to_tree()` is memoized per call for the same reason.
- Edge weights may be NumPy scalars, not just Python numbers.

### Fixed

- `Graph.plot()` no longer raises `AttributeError`. It called `nx.pygraphviz_layout`, removed in
  networkx 2.x; it now uses `nx.nx_agraph.graphviz_layout` and writes the figure to the requested
  filename with `savefig` rather than only calling `plt.show()`.
- Payoff sensitivity works for distribution nodes: each node type scales its own payoff parameters
  and restores them afterwards.
- Elasticity is reported as a non-negative magnitude for every parameter type. The three
  `analyze_sensitivity` branches had drifted apart — weights and costs divided by `baseline_ev`
  while payoffs divided by `abs(baseline_ev)` — so a graph with negative baseline EV produced one
  ranked table mixing negative and positive percentages. Positive-baseline graphs are numerically
  unchanged.
- The edge-weight sensitivity decrease arm applies the exact perturbed weight. It previously floored
  at a hardcoded `0.01`, so for any weight at or below roughly `0.011` the "-10%" run silently
  *raised* the weight instead — on a 0.5%/99.5% rare-event graph the decrease arm reported a higher
  expected value than both the baseline and the increase arm. This mainly affected graphs built by
  `from_adj_matrix`, whose weights are normalized probabilities.
- Sensitivity analysis restores perturbed edge weights and costs even when a simulation raises.
  Previously an exception mid-analysis left the graph permanently mutated.
- `identify_critical_parameters()` draws one Monte Carlo baseline and shares it across all three
  parameter types. Each type previously computed its own, so the elasticities in a single merged
  report were divided by three different estimates and the reported `baseline_ev` depended on which
  type happened to rank first.
- `Graph.to_mermaid()` styles the graph's actual terminal nodes. It previously hardcoded
  `class 0 terminal`, styling a possibly nonexistent node 0 and leaving real terminals unstyled.
- `Graph.from_adj_matrix()` ignores `NaN` cells when summing rows for normalization, so a row mixing
  finite entries and `NaN` keeps correct weights for its valid transitions.
- `Graph.from_dict()` raises a clear `AttributeError` naming the node and the unknown id for a
  dangling `after` reference, instead of an opaque `KeyError`. The `from_adj_matrix` docstring's
  edge direction is corrected to match the code: a nonzero `A[row, col]` means `row -> col`.
- Estimator categories are built in first-appearance order (`dict.fromkeys`) rather than by
  iterating a `set`. Previously, string labels were assigned a different index in every interpreter
  run because `str` hashing is randomized per process, so the same fitted model returned a different
  prediction — pointing at a different label — in each run.
- A simulated terminal node id outside the fitted category range (notably the synthetic root `-1`
  injected by `Graph.from_adj_matrix`) now raises a descriptive `ValueError` instead of silently
  indexing the last category.
- The `Graph` class docstring example is a valid, executable, seeded doctest and is run in CI. It
  previously used `>>>` on continuation lines, so it had never been executed and in fact raised a
  `SyntaxError`.
- The bundled example scripts run again. `examples/decision_vs_research.py` and `examples/print.py`
  called `Graph` methods that have never existed (`adjacency_matrix()`, `nodes`), and four scripts
  imported pandas, which no dependency group declared. CI now executes the examples and case
  studies on every push.

### Removed

- Python 3.8 support (see Changed).

## [0.1.0] - 2025-10-11

### Added

- **Automatic Sensitivity Analysis**: New methods on `Graph` class to automatically identify critical parameters
  - `analyze_sensitivity()`: Analyze sensitivity for specific parameter types
  - `identify_critical_parameters()`: Find most sensitive parameters across all types
  - `print_sensitivity_report()`: Generate formatted sensitivity report
- **Mermaid Diagram Export**: New `to_mermaid()` method on `Graph` class for visualization
- **Real-World Case Studies**: Four comprehensive case studies with documentation and implementations
  - Drug Development: Pharmaceutical R&D pipeline analysis
  - Startup Funding: VC funding journey modeling
  - Product Launch: New product introduction strategy
  - Litigation Strategy: Settlement vs. trial decisions
- **Modern Python Packaging**: Comprehensive `pyproject.toml` with all configuration
  - Build system configuration (setuptools)
  - Project metadata and dependencies
  - Optional dependency groups: dev, visualization, docs
  - Tool configurations: black, ruff, pytest, coverage, mypy
- **Development Tools Configuration**: Standardized code quality tools
  - Black for code formatting (line-length: 100)
  - Ruff for linting with curated rule set
  - MyPy for type checking
  - Pytest with coverage reporting
- **CI/CD**: GitHub Actions workflow for automated testing
  - Tests on Python 3.8-3.12
  - Automated linting, formatting checks, and type checking
  - Package build verification
- **Enhanced Documentation**:
  - Updated README with modern installation instructions
  - Quick start examples for new features
  - Case study overview and links
  - Development workflow documentation
  - CLAUDE.md for AI assistant guidance
- **Makefile**: Convenient targets for common development tasks
  - `make install`: Install package with dependencies
  - `make test`: Run test suite
  - `make examples`: Run example scripts
  - `make case-studies`: Run all case study analyses
  - `make clean`: Clean build artifacts

### Changed

- **Version**: Bumped from 0.0.1 to 0.1.0
- **Python Support**: Officially support Python 3.8-3.12
- **Dependencies**: Updated minimum versions
  - scikit-learn >= 1.0.0
  - numpy >= 1.20.0
- **Package Configuration**: Migrated from setup.py/setup.cfg/requirements.txt to pyproject.toml
- **Installation**: Recommend using `uv` for faster dependency resolution

### Fixed

- **Node Payoff Accumulation**: Fixed critical bug in `petersburg/nodes.py:81` where node payoffs weren't being accumulated during graph traversal
  - Previously: `return payoff, cost + edge.get_cost()`
  - Now: `return payoff + self.payoff, cost + edge.get_cost()`
- **Graph Structure Validation**: Improved handling of terminal nodes in graph construction

### Deprecated

- `setup.py`: Now a minimal shim pointing to pyproject.toml (will be removed in future release)

### Removed

- Legacy configuration files: `setup.cfg`, `requirements.txt`, `.travis.yml`, `MANIFEST.in`

## [0.0.1] - Initial Release

### Added

- Basic `Graph`, `Node`, and `Edge` classes
- Monte Carlo simulation for decision graphs
- `FrequencyEstimator` for learning graph structure from data
- `MixedModeEstimator` for hybrid explicit/learned models
- Basic examples including St. Petersburg Paradox
