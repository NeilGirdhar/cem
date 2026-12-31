# SIP design

The classes, module layout, and tested claims for chapter 5 of the thesis, as implemented under
`cem/sip/`. For the in-flight rewrite progress and process, see [`sip-plan.md`](sip-plan.md); for
the framework SIP plugs into, see [`architecture.md`](architecture.md).

## Classes

Naming convention: bare names for domain-specific nouns (`Emitter`, `Mismatch`, …); the `SIP`
prefix only for generic ones that would otherwise collide with common ML terms (`SIPFeature`,
`SIPAgent`). `ExplanatoryCoupling`, `Sensations`, `Intentions` and `RewardCritic` are thesis terms
and take no prefix.

Circuit sub-modules:

- `Credit` — eligibility-based parameter-update rule.
- `Mismatch` — prediction and two witnesses over predictor and gain instruments producing the
  reconstruction loss and the confounding objective.
- `IntegralWitnessMap` and `ProportionalWitnessMap` — the two witnesses shared by `Mismatch` and
  `TDError`. Both encode each instrument with bounded presence and subtract the perceptron's
  output from its all-certain-zero reference output. The witness objectives use residuals in
  target-minus-prediction order. The integral witness returns tanh-bounded coefficients and
  ascends `integral_witness_objective` under the participation-weighted norm bound, enforced by
  each circuit's learned witness multiplier. The proportional witness is unbounded and ascends
  `proportional_witness_objective`, a gain-weighted regression on the residuals.
  `witness_objectives` combines them: the confounding objective is the sum of the integral and
  proportional objectives, scaled by the causal gain. The proportional term damps purification
  without moving its resting point.
- `TDError` — Gaussian bootstrap value error with uncertainty penalty. Its witnesses read residuals
  in units of each reward channel's variance scale, a learned estimate of its typical predicted
  variance, so that a broad prediction does not make purification unstable.
- `Emitter` — forward dynamics: observation map, instrument map, noise top-up, injection.
- `inherit_instrument`, `instrument_loss` — the first-stage instrument map and the
  gain-gated cross-entropy that fits it to the raw observation.

Circuits train only their own maps. Prediction maps, witness maps, and instrument maps take their
parents' messages with gradients stopped, and the reconstruction loss and confounding objective
hold the target and the gain fixed.
Parents learn from their own goals through credit.

Features (per causal node):

- `SIPFeature` — identification node (emission plus mismatch).
- `SensationInputFeature` — sensation-stack entry point; the environment observation lands here.
- `ProspectFeature` — candidate causal factor for the reward critic.
- `TDFeature` — the reward critic's TD core.
- `RecruiterFeature` — feature that supplies gain to its consumers.

Messages (`messages.py`):

- `InstrumentedMessage` — paired observation and instrument Gaussian message, the unit exchanged
  between features.
- `concat_instrumented_messages` — component-axis concatenation of both channels, using
  efax's `parameter_concat`.
- `variance_from_precision` — a Gaussian-message utility. Moment conversions use efax's normal
  parametrizations, and evidence scaling uses efax's `scale_evidence`.

Composition modules (plain `eqx.Module`s, not `Model` subclasses):

- `ExplanatoryCoupling` — marker base for `Sensations` and `Intentions`.
- `Sensations` — bottom-up stack of identification features that parse the environment.
- `Intentions` — top-down stack of controllable identification features; the bottom level emits the
  action.
- `RewardCritic` — prospects in parallel feeding one `TDFeature` (tests 14–16).
- `SIPAgent` — a `Sensations`, an `Intentions`, and a `RewardCritic` sharing state; the
  environment-facing module (test 18).

Implementation gates: `Emitter` alone covers test 13; `Emitter`, `Mismatch`, and `Credit` cover
tests 1–13. `TDError` adds tests 14–16. Tests 17–18 wire the full stack together and
need no new modules.

### Efference copy and intention nexting

The bottom intention's observation is the action. On the next step, `SIPAgent` appends that
stored action to the new environment observation and passes the result to the bottom sensation.
The first step uses a standard normal in place of the previous action.

For intention nexting, each sensation level uses the previous instrumented message from the
matching intention. The message comes from the previous step because `SIPAgent` runs sensation
before intention.

### Affordance readout and intention prediction

Each intention level receives the matching sensation's current observation as its readout.
Its predictor is the previous instrumented message from the intention directly below.
The bottom intention has no predictor inputs.

## Agent construction

Pass `SIPAgentSettings` and random streams to `SIPAgent.create`. The settings group environment
widths in `EnvironmentFeatures` and circuit settings in `MismatchSettings` and `TDSettings`. The
agent derives connection widths from the environment and feature widths.

The credit circuits need no settings: each goal credits the emission one step before it. Mismatch
and TD settings select the prediction, integral witness, and proportional witness hidden widths. The
TD settings also give the uncertainty weight that every reward channel starts at and whether the
channels' weights adapt. The agent settings give the learning rate and meta learning rate, the
discount, the causal gain, and the starting curiosity and tracking weights. `SIPModel` routes the
agent's parameters at the agent's two learning rates. The causal gain is how strongly every
prediction responds to the confounding its witnesses detect, and it weights the integral and
proportional objectives alike; it sets how fast purification proceeds, not where it ends. By
default, the maps have no hidden layers, the learning rate is 0.003, the meta learning rate is 0.01,
and the discount, causal gain, and other weights are one.

## Target code layout

- `cem/sip/` — the circuit.
    - `messages.py` — `InstrumentedMessage` plus SIP-specific Gaussian helpers
      (instrumented-message concatenation, variance-from-precision).
    - `credit.py` — `Credit`.
    - `mismatch.py` — `Mismatch`.
    - `witness.py` — `IntegralWitnessMap`, `ProportionalWitnessMap`, `witness_residuals`,
      `witness_objectives`.
    - `instrument.py` — `inherit_instrument`, `instrument_loss`.
    - `td_error.py` — `TDError`.
    - `emitter.py` — `Emitter`.
    - `features.py` — `SIPFeature`, `SensationInputFeature`, `ProspectFeature`, `TDFeature`,
      `RecruiterFeature`.
    - `explanatory_coupling.py` — `ExplanatoryCoupling` marker base.
    - `sensations.py` — `Sensations`.
    - `intentions.py` — `Intentions`.
    - `reward_critic.py` — `RewardCritic`.
    - `sip_agent.py` — `SIPAgent`.
    - `settings.py` — agent and circuit construction settings.
- `cem/sip/experiments/` — experiments and test fixtures.
    - `datasets.py` — `Problem` / `DataSource` for the identification tests.
    - `scenarios.py` — parametrized SCM generator (confounding, instrument strength,
      heteroskedasticity, endogenous gain, chain depth, bypass paths, nonlinearity).
    - `baselines.py` — 2SLS and OLS reference implementations.
    - `evaluation.py` — paired-sample runner, multi-seed aggregation, cross-fitting splits.
    - `instruments.py` — tests 1–3.
    - `prediction.py` — tests 4–8.
    - `emitter_credit.py` — tests 9–13.
    - `value_learning.py` — tests 14–16.
    - `system.py` — tests 17–18.
- `tests/sip/` — unit tests for SIP modules.

## SIP-specific plug points

The framework (`Problem` / `Model` / `Solver` / `Plotter` / `Experiment`) is documented in
[`architecture.md`](architecture.md). What's specific to SIP:

- Experiments 1–13 use a feed-forward `Problem` over a structural causal model.
  Value-learning and control tests (14–18) use the RL `Problem` in `cem/framework/rl/`.
- The circuit needs the precision-κ transform on `DisGradientTransformation`.
- Reuses `cem/npn/gaussian.py` (`GaussianNeuralProjection`),
  `cem/perceptron/mlp.py` (`MLP` inside the witness map, and for the witness-gain and
  inherited-variance maps), and `cem/transforms/` as needed. Gaussian natural-parameter conversions
  come from `efax` (`NormalNP`, `NormalPP`, `NormalVP`).

## Tested claims

Each claim is an experiment function in `cem/sip/experiments/` plus a pytest in
`tests/sip/experiments/` that runs a fast configuration and asserts the claim. The CLI runs the
full configuration and writes chart JSON.

### Instruments

1. **Inherited instrument.** On held-out samples, compare the learned first-stage strength with the
   oracle `E[y | parent instruments]`, and run 2SLS with it to recover the downstream effect.
   Report instrument approximation error and downstream estimation error separately. 2SLS on the
   injected noise is the reference. Cross-fit the first stage into evaluation folds (Chernozhukov
   et al.).
2. **Instruments survive depth.** Repeat the held-out first-stage and downstream measurements at
   each hop along a chain of non-controllable features.
3. **Exclusion repair.** Give the bypass path a second predictor. Choose experiments that
   distinguish the two causal paths and recover both coefficients. As a diagnostic condition, omit
   the bypass predictor and show that the single-instrument estimate drifts toward the mixed path.

### Prediction under confounding (synthetic instruments)

4. **Causal mean.** Start with the linear, unit-gain case. Reconstruction alone should reach OLS;
   with purification it should reach the causal effect. Add a two-parents, two-instruments
   condition.

5. **Causal variance.** Use a data-generating model whose interventional variance satisfies the
   circuit's second-moment restriction. The predicted variance should match the interventional
   variance.

6. **Damping and variance purification.** Use the one-parent setup from experiments 4 and 5 to
   test what each witness mechanism contributes. Match initialization, batches, and training
   settings across the runs of each comparison.

   - **Damping.** Train three purification arms that differ only in the prediction's update:
     - integral only (no damping term);
     - proportional only (no integral term);
     - both (causal gain 1, so each term has weight 1).

     Plot each seed's signed effect estimate over training, without averaging across seeds, and
     mark the true effect of 1.5. Over the last quarter of training, report each seed's bias,
     the mean estimate minus the true effect, and the standard deviation of its estimate across
     updates. Integral only should
     reach 1.5 but may keep oscillating. Proportional only acts as a finite quadratic penalty, so it
     should settle between OLS (0.61) and 1.5. Both should settle at 1.5.

   - **Variance purification.** In test 5, once the mean is causal, the best constant variance is
     already the interventional 4.26, so reconstruction recovers it without the variance witness.
     Fix the predicted mean at `1.5Y` in both runs, so only the variance update differs. Compare
     reconstruction alone with reconstruction plus variance purification.

     Use the same variance model in both runs, `softplus(b + cY²)` plus the variance floor, so it
     can learn a constant or vary with `Y²`. Reconstruction should learn the observational curve
     `2.48 + 0.79Y²`, because `Y` carries information about the confounder. Purification should
     learn the flat interventional observation variance of 4.26: 4.25 for `Z` plus 0.01 for its
     observation. Plot both curves over a uniform grid of interventions `do(Y = y)` against both
     references. Report each run's RMSE from 4.26 over the grid and its fitted `c`. Score over a
     uniform grid, because the observational curve also averages to 4.26 over the distribution
     of `Y`.

7. **Nonlinear effects.** Match a nonlinear structural function that the instruments identify.

8. **Endogenous gain.** Test the full mismatch circuit under an additive gain that depends on the
   confounder. Gain keeps its existing roles: the observed gain `γ` weights learning, and both
   witnesses read the gain instrument `γ̃` alongside the parent instrument `Ỹ₁`. The prediction
   map reads `Y₁` and fits one slope, one intercept, and one variance.

   Reuse the one-parent setup of experiment 4. In both conditions, draw `γ̃` uniformly from
   `[−0.2, 0.2]` and set `γ = f(U) + γ̃`. The control uses `f(U) = 0.5`; endogenous gain uses
   `f(U) = 0.5 + 0.2 tanh(U)`. Match seeds, initialization, and sample draws across conditions.

   In the control, the causal slope, intercept 0, and observation variance 4.26 satisfy both
   witness moments. With endogenous gain, let `m(γ̃)` be the gain-weighted mean of `U` at each
   gain-instrument value. At slope 1.5, the mean moment calls for the intercept `−2m(γ̃)`, and at
   that intercept the variance moment calls for `4.26 − 4m(γ̃)²`. Both vary with `γ̃`, so no single
   prediction satisfies both moments.

   For each seed, report the fitted slope against 1.5 and the population mean and variance moments
   at the fitted parameters, evaluated separately on held-out instrument draws. Compare the learned
   proportional witnesses with these population moments. The population calculation establishes
   the intercept conflict; the runs measure how much it affects the learned slope.

### Emitter and credit (oracle goals)

9. **Mean credit — direct.** Goal whose confounded correlation has the opposite sign to its causal
   effect. Compare the actual parameter update with the oracle causal gradient; report both their
   inner product and the angle. Separate goal contribution from shrinkage before checking
   direction. Include a unit-gain baseline and an endogenous-gain condition.

   A controllable emitter's observation content reveals a standard normal confounder `U`. Measure
   credit at a fixed operating point, without training: the affine observation map has weight 1
   and bias 0, and the inherited instrument is a standard normal, so each emission injects
   unit-variance noise. The goal is `G = γx − 3U + η`, where `x` is the emitted value, `γ` its gain,
   and `η` has standard deviation 0.5: the goal responds to `x` through the gain, as children
   receive the gain-scaled observation. Its causal derivative in `x` is `γ`, but under unit gain
   its regression slope on `x` is −0.5. The goal credits only the example's emission, as the lag
   filter does when the goal arrives at the next step.

   Average over held-out emissions:
   - moment credit, which the emitter applies: the gain times the fitted goal moment;
   - per-emission mean credit, the goal residual times the emission's linear contribution,
     pulled back;
   - shrinkage credit;
   - observational credit, which pairs the goal with the emitted value in place of the instrument.

   Compare them with the causal gradient `β E[γ ∂μ/∂θ]`, which carries the gain once, and the
   gain-weighted gradient `β E[γ² ∂μ/∂θ]`, which counts it twice, over all the observation map's
   parameters. Unit gain should align both forms of credit with the causal gradient. With the gain
   `0.5 + 0.2 tanh(U) + γ̃` of experiment 8, moment credit should still follow the causal
   gradient, while mean credit, which applies the gain again, should follow the gain-weighted
   gradient and keep a positive inner product with the causal one. Observational credit should
   oppose the causal gradient.

10. **Mean credit — inherited.** Same comparison at a non-controllable feature whose variation comes
    only from inherited instruments.

    A root controllable parent observes a standard normal context `C` and injects unit noise `ε`,
    so it emits `C + ε` with instrument `ε`. The child's content adds a hidden standard normal
    confounder `V`, and its affine observation map has weight 1, with a bias that centres the raw
    mean under gain weighting, where mean shrinkage would hold it. The child's substrate reveals `C`
    but not `V`. The goal is `G = γx − 4V + η + 2`: it responds to the child's value through the
    gain `γ`, as children receive the gain-scaled observation. Under unit gain its regression slope
    on `x` is −1/3. Credit is compared with the causal gradient `E[γ ∂μ/∂θ]`, which carries the gain
    once. Training fits the child's first stage and the credit maps; measurement holds them fixed.

    The inherited draw changes both the instrument and the weight's derivative, so three forms of
    credit scale the same recorded cotangent: the raw goal, the goal minus its mean, and the goal
    minus the fitted substrate baseline. Under four gains (unit; `0.5 + 0.2 tanh(V) + γ̃`;
    `0.5 + 0.2 tanh(C) + γ̃`; and `0.5 + γ̃` with `γ̃` uniform on `[−0.4, 0.4]`), each form fixes one
    more condition, but none fixes them all. The offset defeats the raw goal everywhere. A constant
    baseline also fails when the gain reads `C`. The substrate baseline removes that level, but
    mean credit pairs the gain-scaled response with the gain again, so it fails when the gain reads
    `C` and, with the hidden level too, when it reads `V`. Observational credit should oppose the
    causal gradient throughout.

    Moment credit is measured alongside. The goal moment map predicts, from the substrate, each
    channel's linear goal moment per unit of gain; its prediction is gated by the emission's gain
    and fitted to the linear experiment (instrument mean times precision) times the
    substrate-baseline residual. Moment credit pulls back that gated prediction. No goal level
    multiplies the pullback, and the moment per unit of gain counts the gain once, so moment credit
    should follow the causal gradient under all four gains.

    Experiment 10 has two commands:
    - `sip-inherited-credit` runs the comparison above: per-emission mean credit, its
      baseline variants, observational credit, and moment credit under the four gains.
    - `sip-inherited-credit-limits` runs the same setup with unit gain where a learned map may fail,
      comparing moment credit with per-emission mean credit. A curved goal `G'(x) = 1 + x/2` makes
      the slope vary with the hidden part of the value; mean credit should follow the target
      gradient while moment credit misses the slope's covariance with the pullback. A goal whose
      slope flips to −1 for `C ≥ 0`, where the parent's noise shrinks to a tenth or to zero, tests
      regions with weak or no experiments: both rules should make almost no update there.

11. **Precision credit.** Check that precision credit settles the raw precision at the goal's
    downward curvature along the experiment. Use the operating-point setups of experiments 9 and
    10: train only the credit maps, then measure on held-out emissions. Give the goal a known
    curvature `k` along the emitted value, with a response that scales with gain:
    `G = γ (βx − k (x − x̄)² / 2) + level`.

    Precision credit's expected cotangent on the raw precision, `E[−γ (q + κc² / 2) / 2]`, is
    affine in the precision `κ`, where `q` is the fitted quadratic goal moment and `c` the
    quadratic experiment. Its zero, `κ* = −2 E[γq] / E[γc²]` floored at zero, is the precision the
    circuit would settle at. Compare `κ*` with `k`, and compute the fixed point of per-emission
    precision credit, which scales the quadratic contribution by the quadratic goal residual, as
    the comparison. Conditions:
    - a controllable feature with unit gain and `k` of 1 and 0.25, where `κ*` should match `k`;
    - a goal that curves upward, `k < 0`, where `κ*` should be zero;
    - a gain that varies independently, where `κ*` should still match `k`, not `k E[γ] / E[γ²]`;
    - a gain that reads a hidden goal level, where `κ*` should still match `k`, while the
      per-emission rule's fixed point overshoots and stays positive for `k < 0`;
    - a non-controllable feature, as in experiment 10, where `κ*` should match `k` times the
      squared first-stage slope, since the instrument is in its own units;
    - the same feature with no experiments where the context is nonnegative. There the quadratic
      experiment is near zero, so any quadratic moment that the map carries across from the
      experimented half pushes the precision, and only precision shrinkage opposes it.

    Precision shrinkage, the precision counterpart of mean shrinkage, pulls the raw precision
    toward a prior with a small weight. It makes `κ*` a weighted average of the fitted curvature
    and the prior, biasing it slightly toward the prior where experiments exist and bounding the
    drift where they do not.

    Each emission's quadratic experiment is its squared instrument mean less the expected total
    variance, which the goal moment map predicts from the substrate without gain or goal, so
    inherited and local experiments both inform precision.

    The local variance tops up to the desired variance, which a separate map predicts from the
    parents' instruments and fits to the raw observation's own variance. The inherited
    instrument's variance would not do: the instrument loss fits it to the raw observation's
    variance plus the part of its mean that the parents' instruments leave unexplained.

    Report, per run, `κ*` overall and on each side of the context, the fitted quadratic moment
    against `−k Var(c) / 2`, and the first-stage slope.

12. **Temporal credit through shared parameters.** Reuse one parameter across two steps and check
    whether credit recovers the parameter's full effect on the goal.

    Set `x₀ = θ + x̃₀`, `x₁ = −θ + x̃₁`, and `G = 2x₀ + x₁`. Use independent centred instruments
    of unit variance, with unit gain and presence. The true expected gradient is `2 − 1 = 1`.
    At `θ = 0`, mean shrinkage vanishes. The old rule that sums the two mean contributions and
    uses only the final step's pullback gives `(2 + 1)(−1) = −3`.

    Report the update from each step and their sum. If credit misses a contribution, check whether
    it is recovered by retaining that step's pullback. The old rule fails even when the trace
    retains both contributions.

13. **Noise generation (emitter test).** At a controllable feature, the emitter sets
    `V_local = max(0, V_desired − μ̃²_inh)`. Hold the predictor instruments fixed and resample the
    local draw. Check that its variance matches the rule, that the same perturbation shifts the
    observation and instrument means, and that the expected square of the noised instrument mean
    before gain is `max(V_desired, μ̃²_inh)`.

    Test contexts on both sides of the top-up threshold. In the overshoot case
    (`μ̃²_inh > V_desired`), verify that both the local variance and the sampled displacement are
    zero. Before gain, the noised observation and instrument should equal the raw observation and
    inherited instrument, respectively.

    As a follow-up to Experiment 11, test precision calibration in a controllable feature whose
    experimental variation is entirely inherited. At a fixed predictor substrate, choose inherited
    draws whose squared displacements differ and all exceed the desired variance. Compare the
    precision fixed point with the known goal curvature, accounting for instrument scale and
    shrinkage as in Experiment 11.

### TD-error circuit

14. **Return moments.** On a Markov chain with known return mean and variance, establish
    calibration without the uncertainty penalty first; then turn it on and measure its effect.
15. **Causal value.** A hidden variable confounds prospect and reward; the witness is active.
16. **Penalty escapes the variance trap.** From a broad, wrong start, compare learning with and
    without the penalty, checking the mean for bias.

### Whole system

17. **Joint learning.** Start with the inherited setup of Experiment 10 and train the observation
    map alongside the instrument and credit maps. Check whether the raw observation mean converges
    to the optimum for the causal goal with mean shrinkage.

    Then train emitters, instruments, and predictions jointly in a multi-layer graph. Measure
    recovery through intervention responses, or align the learned coordinates with the generative
    ones before comparing coefficients.

    Include a region with no experimental variation, as in Experiment 11. Track whether precision
    stays bounded there while the observation map learns. If drift persists, test whether weighting
    the quadratic moment by the expected total variance reduces it.

18. **Causal control.** In an environment whose confounded correlation has the wrong sign, the
    agent learns intentions that increase reward.

## Methodology

- **Notation.** κ is precision.
- **Paired samples** for every ablation.
- **Multiple seeds**, with per-seed and aggregated reports.
- **Held-out intervention measurements** for every recovery claim.
- **Cross-fitting** of learned first stages when they feed a downstream estimate.
