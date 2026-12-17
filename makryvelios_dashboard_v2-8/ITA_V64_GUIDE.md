# Advanced ITA — v6.4.0-rc4

## Scope and operation
Module 25 → Guided research pipeline → ITA — explicitly scoped components (candidate). The earlier ITA comparative laboratory (M00–M14) remains distinct. The `ita_full` profile refuses execution at Gate 3 because the complete author protocol is not independently validated. This is intentional and must not be bypassed.

From the application directory use `python research_pipeline.py schema`, `python research_pipeline.py init WORKSPACE --profile ita_scoped --question "Approved research question" DATA.csv`, `python research_pipeline.py status WORKSPACE`. For each gate, the researcher records approval via `python research_pipeline.py approve WORKSPACE GATE CONFIG.json --reviewer "Researcher name"`; then `python research_pipeline.py advance WORKSPACE`. Save `python research_pipeline.py checkpoint WORKSPACE PRIVATE.zip` and restore with `python research_pipeline.py restore NEW_WORKSPACE PRIVATE.zip`. Do not reuse earlier version checkpoints. Gate 3 can retry the same approval after an interruption; private, checksum-bound per-method results are saved and reused, not presented as final research evidence until the whole scope succeeds. A changed approval gets a new checkpoint namespace.

## Gate 3 configuration
See `examples/ITA_SYNTHETIC_GATE3.json` and `examples/ITA_SYNTHETIC_INPUT.csv` for a fully explicit *synthetic* example, not suggested empirical parameters. `scope` must equal `scoped_components`. `methods` maps each requested ID to its exact parameter object. `excluded` maps every other ID to a nonempty reason, with researcher approval. `scope_note` is required. The common mapping requires unique project IDs, calls, beneficiaries, positive EUR costs, distinct ordered criteria in [0,10], binary hard eligibility, explicitly normalised weights, a score floor, exact call budget and beneficiary cap coverage, an explicit solver time limit and maximum solver calls, evidence mode and documented approval note. No silent cap extrapolation or project truncation. For uncertainty procedures explicitly set seeds and maximum random cells. Resource exhaustion blocks the gate, rather than reducing the scope or treating incomplete solver output as optimal.

The fixture JSON contains example parameters for all 22 routes. Additional data columns are method-specific. Real-data role mappings must be approved and sources verified. Hard eligibility is not inferred from historical approvals; the legacy output table must not be used as input. The six-score source CSV from 14.12 uses reconstructed ratings; no real submission timestamps or independent committee scores were established. Individual expert responses, independent calibration data, empirical failure/delay probabilities and documented project links are not established by that snapshot. Do not invent them. Resolve cap categories, identity, population and weight discrepancies in the supplied intake register before empirical optimisation. The fixture labels its evidence as synthetic.

## Output interpretation
Coverage register, portfolio metrics, project selections and method-specific diagnostics, solver register, pairwise overlap, switching by call, call allocations, excluded methods, and diagnostic JSON are native evidence. With 22 executed routes, 231 unique unordered pairs are emitted. Common nominal utility is the same evaluation scale, not a common optimisation objective. For stage funding, selection and nominal costs describe full-funded projects; option decisions and expected stage costs are separately reported. Alternative-budget portfolios are also checked against nominal budget. FIFO deliberately has no score floor but retains hard eligibility. A gap of zero within numerical tolerance is not a proof of unique optimum. No A/B certification, confidence guarantee or claim of empirical superiority is automatically assigned.

## Scope register

| ID | Name | Coverage | Limitations / defined scope |
|---|---|---|---|
| PB | ITA-PB | component | Nested policy portfolios; finite policy map and fixed-rule lambda flip diagnostics |
| H | Hybrid ITA / ITA-RW | component | Crossed score/weight design and variance shares; alternative score-error distributions and split-half implemented; full independent reproduction pending |
| V1 | ITA-MO | component | Augmented epsilon grid; optional lexicographic payoff, bypass and increasing grids |
| V2 | ITA-Inv | component | Global single-score switch radii; optional fixed-other-call radii and cost-reduction grid implemented; full stratified validation pending |
| V3 | ITA-B | component | Explicit nested budget scenarios; optional sampled freezing and proportional comparator |
| V4 | ITA-Stage | component | Expected-cost stage option MILP and three-state scenario rounds; optional realised recourse and recycling |
| V5 | ITA-Eval | component | One explicit assessment replicate, equal-budget panel comparators and false-freeze checks; optional paired replicate summaries |
| V6 | ITA-CP | component | Supplied independent calibration/test predictions, conformal p-values and BH; optional training and holdout FDP summaries, assumptions review pending |
| V7 | ITA-Vote | component | Group optima, utilitarian and max-min; optional respondent bootstrap and consensus fixing implemented; primary respondents required |
| V8 | ITA-Risk | component | Mean lower-tail CVaR under supplied joint value scenarios; optional joint simulation, calibration pending |
| V9 | ITA-Strat | component | Explicit manipulation and audit remedies; optional nested and repeated equal-count audits |
| V10 | ITA-Bundle | component | Synergy/dependency MILP with per-project caps; nested strength and independent ablation implemented; scientific validation pending |
| S1 | MCDA-IP | implemented | Nominal score optimisation, optional permutation and forced-opposite tests |
| S2 | WSM ranking | implemented | Nominal ranked greedy with call budgets and caps |
| S3 | FIFO | implemented | Actual supplied arrival timestamps; explicitly no quality floor |
| S4 | TOPSIS ranking | implemented | Vector-normalised weighted benefit criteria, greedy budget allocation |
| S5 | AHP-IP | implemented | Externally validated AHP weights, nominal eligibility |
| S6 | Monte Carlo-IP | implemented | Greedy selection by first-round selection frequency then nominal score |
| S7 | Robust IP | implemented | Bertsimas-Sim score uncertainty |
| S8 | Classical ITA | component | Score-only rounds; reference final nominal decision; optional sample freezing |
| S9 | ITA II | component | Weight-only rounds; reference final nominal decision; optional sample freezing |
| S10 | Full committee assessment | implemented | Supplied full committee scores, not reconstructed truth |

`implemented` means the specified benchmark is implemented; `component` means the research route is deliberately partial. Neither is equivalent to independent validation of the full protocol. See SOURCE_INTAKE_AND_GAPS_V63.md in the root for the prior intake and acceptance targets.

## RC2 parameter extensions (explicit, optional)
- S1: `permutation_repeats`, `seed`, `objective_tolerance`, optionally `alternative_optima_project_ids` (list of project IDs as strings, or `disputed`). All solves consume the approved resource budget.
- H/S8/S9/S6: `error_distribution` (`uniform`, `triangular`, `truncated_normal`, `correlated_uniform`), with `error_sd` or `error_correlation` where needed. Correlated errors share a uniform evaluator component, not a fitted empirical covariance. Split-half shares are descriptive.
- V2: `local_radii` (Boolean), `budget_reduction_grid` (explicit fractions), `round_thresholds` (descending score thresholds). Local radius fixes the other calls; cost-grid results refer to possible optimal inclusion, not unique selection.
- V4 and V10: instead of single parameters, supply `scenarios` (list of `{id, params}`), `families` (nested lists of IDs ending with `[final]`), `final`. Three-state V4 output distinguishes full funding, stage option, rejection. V10 includes optional synergy credit under caps and independent-model ablation.
- V7: alternative parameter object with `respondent_weights` (group name to list of complete individual weight vectors), `bootstrap_draws`, `seed`, `provenance`. No individual vectors are constructed from aggregate weights.
- `ita_certification.py` contains a separate fixed-reference holdout check with exact one-sided binomial bounds. Independence is an assumption that must be supported independently; B is pointwise, not simultaneous. It is not automatically applied to the crossed scenario grids.
- `ita_source.py` validates frozen source checksums and generates a review template; after explicit review it prepares a separate modelling CSV, excluding the phase-A flags and protocol number to prevent accidental leakage. Native Gate approval is still required.

## RC3
S1 accepts alternative_optima_project_ids set to "all" alongside permutation_repeats, seed and objective_tolerance. Reserve repeats + project count solves. Each opposite decision is tested separately under fixed nominal assumptions. Switchable IDs need not be jointly switchable. This is a numerical diagnostic, not enumeration. Correlated uniform now uses a Gaussian copula for bounded perturbations with the requested pairwise Pearson correlation before score clipping.

## RC4 | Scoped options
All options require an approved analysis plan. Full examples in tests/test_rc4.py exercise synthetic inputs only. Solver limits are cumulative. Simulation assumptions must be explicit. The frozen project ID column requires the recorded 2,929 IDs in original order. This check is applied before the internal permutation experiments.
 
* PB returns a binary policy map and minimum observed absolute lambda change at fixed rule, category and quota. Null means no observed flip. check_all_optima=true tests opposite choices in every feasible scenario at absolute tolerance 1e-7. Alternative choices can be mutually incompatible.
* V1 replaces the explicit grid and final-point fields with grid_sizes (e.g. [3,5]) and choose (benefit, equity or risk). Keep augmentation, need_column, need_threshold, risk_column and benefit_floor. Slack substitution and redundant-point bypass are used. Coverage changes need not be monotone. No global convergence claim.
* V3 accepts paired_proportional=true alongside explicit scenarios for equal-total matching. Alternatively pass only budget_rounds, draws and seed. Supply nested [low,high,sigma] rows ending at [1,1,0]. A common uniform shock is multiplied by independent lognormal call shocks clipped to [0.9 low,1.1 high]. The comparator uses only the common factor. Sample unanimity freezes decisions. Infeasibility stops execution.
* V4 accepts base (single stage configuration), recycle (boolean), realised_score_columns and independent (boolean). Recourse respects sunk stage expenditure and the original full commitments. With recycling, unused funding can support previously rejected eligible projects after scores are revealed.
* V5, V6 and V9 accept replicates (distinct complete configurations), final_index (zero-based) and independent (boolean). Use false for shared samples or sensitivity settings. True requests paired t intervals and requires defensible independent replications. V6 requires holdout_truth_column in each replicate. FDP is counted separately by colour with zero for empty selections. Means of FDP describe the supplied runs only. V9 matches audit counts. Equal costs require constant unit costs.
* V6 can replace prediction_column with training containing features and seed. A gradient booster uses only train rows for fitting. Supply distinct train, calibration and test roles and pre-specified thresholds. Check feature provenance and temporal leakage manually. These roles partition internal computation, with every record kept in output.
* V8 can replace scenario_value_columns with simulation containing draws, seed, max_random_cells, category_column, failure_column, delay_column, partial, delayed and correlation. A latent Gaussian factor is shared within category × call. Conditional delays are independent. Use an assumption-based or synthetic label. V8 and V9 also support the nested scenario wrapper documented for V4.
* S8 and S9 accept freeze_unanimous=true. Hybrid H remains unfrozen. Sample stability is provisional.
* For each approved gate use python ita_step.py WORKSPACE NEW_PRIVATE.zip. Select a fresh path outside the workspace. The command cannot issue approvals. Avoid concurrent writers. Verify status before retrying after errors.
