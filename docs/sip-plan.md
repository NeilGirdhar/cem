# SIP rewrite plan

Tracks remaining work for `cem/sip/`. The stable design — classes, module layout, plug points,
tested claims — lives in [`sip.md`](sip.md).

## Recruiter wiring

`SIPFeature` and `ProspectFeature` accept a `gain: InstrumentedMessage | None` but no coupling
supplies one:

- [ ] Specify sensation recruiters' positions, observation content, predictors, and gain targets.
- [ ] Specify intention recruiters' positions, observation content, predictors, and gain targets.
- [ ] Decide whether to add prospect recruiters and how to couple them to the other recruiters.

## Experiments

Each of the 18 numbered claims in [`sip.md`](sip.md#tested-claims) needs:

- A problem and data source in `cem/sip/experiments/`. Use a structural causal model for 1–13
  and an RL problem for 14–18.
- A fast pytest in `tests/sip/experiments/` that checks the claim.
- A CLI entry that runs the full experiment and writes JSON for the thesis figures.

Experiments 1–13 need `Emitter`, `Mismatch`, and `Credit`. Experiments 14–16 add `TDError`,
and 17–18 need the full `SIPAgent`.

- [x] Experiment 1
- [x] Experiment 2
- [x] Experiment 3
- [x] Experiment 4
- [x] Experiment 5
- [x] Experiment 6
- [x] Experiment 7
- [x] Experiment 8
- [x] Experiment 9
- [x] Experiment 10
- [x] Experiment 11
- [x] Experiment 12
- [x] Experiment 13
- [x] Experiment 14
- [x] Experiment 15
- [x] Experiment 16
- [ ] Experiment 17
- [ ] Experiment 18

### Experiment 6. Damping and variance purification

The claim, its arms, and the expected outcomes are in [`sip.md`](sip.md#tested-claims).

- **Check first.** Before fixing the training budget, run two seeds of each comparison:
    - Confirm that integral-only SGD at learning rate 0.003 visibly oscillates. If it settles, the
      result is that damping is unnecessary in this regime; report that rather than assume
      oscillation.
    - Confirm that the variance witness moves the fixed-mean curve within the budget. The variance
      residual contains the squared mean residual, whose standard deviation is about 6.
- **Ablation switches.** Drop the integral or damping term from the prediction's update with a
  flag on the experiment's model (`integral`, `damping`), so the circuit and the thesis keep both
  terms. In every arm, each witness keeps training on its own loss.
- **Matched runs.** Every arm builds the same modules, including witnesses whose output it
  ignores, so arms with the same seed start from identical parameters and see the same batches.
- **Effect telemetry.** Measure the effect as the difference between the predictions at the
  probes `Y = 1` and `Y = 0`, each observed at the training precision of 100. For the affine
  predictor, this is the slope. Record about 200 snapshots per run if snapshots at every episode
  slow training.
- **Variance-only witnesses.** Zero the mean column of both the residuals and the witness outputs
  before computing the witness objectives, so the mean cannot consume the integral witness's norm
  budget. Give each witness a hidden layer at the existing widths so it can detect a dependence on
  `A²`.
- **Figures.**
    - Effect trajectories: one colour and one legend entry per arm, and the true effect dashed. If
      15 lines in one panel are unreadable, use one panel per arm.
    - Variance curves: both runs, with the flat 4.26 reference and the observational curve dashed.
    - Quote the late-training and grid metrics in the text from the JSON.

## Metaparameters

SIP's metaparameters are the weights that no principle fixes. Each is a fixed setting today:

| Where it acts | Metaparameter | Setting | Default | Learned against |
| --- | --- | --- | --- | --- |
| Emitter credit | Mean shrinkage weight | `Credit.mean_shrinkage` | 1 | Fixed; instrument centring should replace it |
| Emitter credit | Precision shrinkage weight $λ_κ$ | `Credit.precision_shrinkage` | 0.025 | A band on the raw precision's log |
| TD-error circuit | Uncertainty weights, one per reward channel | `TDSettings.uncertainty_weight` | 1 | Calibration of each channel's predicted variance |
| Agent drives | Curiosity weight | `SIPAgentSettings.curiosity_weight` | 1 | Long-run environment reward |
| Agent drives | Tracking weight | `SIPAgentSettings.tracking_weight` | 1 | Long-run environment reward |

The discount γ (`SIPAgentSettings.discount`) stays fixed, since it defines the return. The causal
gain $g$ (`SIPAgentSettings.causal_gain`) stays fixed at 1 and weights both witness objectives,
which fixes the balance between them (see below). The prior precision is one, environment reward
has weight one, and the witness norm bound is the mean gain.

Each circuit metaparameter learns like the witness multiplier: a signal measured with gradients
stopped drives it on a slower timescale than the circuit's own parameters, and it stops moving
where the signal is zero. Running averages are written $\bar{x}$ and the meta learning rate $η$.

- **Mean shrinkage weight $λ$: fixed at 1 until instrument centring replaces it.** Mean shrinkage
  exists to centre the inherited instrument, which tracks the raw observation. The noise top-up
  counts a steady offset in the instrument as an experiment, so the emitter injects too little
  noise. Once the squared offset reaches the desired variance, it injects none, and the goal's slope
  is no longer measured.

  Shrinkage is a poor way to centre the instrument, because an action or a gain can need a steady
  nonzero mean. Shrinkage pulls it away from that value, and the offset that remains still reaches
  the instrument.

  _Instrument centring_ removes the offset from the instrument's training target instead. An
  expected observation map reads the predictor substrate $s$ and fits $c(s)$ to the raw mean $μ$
  with the loss $γ(μ - c(s))^2/2$. The instrument map then fits $\mathcal{N}(μ - c(s), 1/κ)$ in
  place of $\mathcal{N}(μ, 1/κ)$. Every target is held fixed, and $c(s)$ enters no outgoing message.
  It reads the substrate because one feature can have a different mean in each context, and the
  parents' gains reveal the context to the instrument map.

  Learning $λ$ instead did not pay off. We trained a parentless three-channel emitter at unit gain
  and fixed precision, on a goal with curvature 4, a goal with curvature 1, and no goal:

    - Learning $λ$ from the size of the mean, by descending $γ(λ(1 + κμ^2) - \log λ)/2$, is
      unstable: a large mean justifies weaker shrinkage. With the strong goal's target at 2, its
      channel's mean wandered over 1.6–3.7, against 0.43 with $λ = 1$. Subtracting the instrument's
      steady offset made it stable at 1.00, with 0.59 for $λ = 1$.
    - Shrinking the instrument's part of the mean at full strength and learning $λ$ only for the
      rest still ran away in 7 of 9 runs.
    - Learning that $λ$ from whether a larger mean improves the goal was stable in all 45 runs, but
      gained little: a mean of ±0.77 against ±0.59 for a target that switches between ±2.

  These goals have a target observation, as an action can. They do not show what a sensation or a
  prospect needs.

- **Precision shrinkage weight $λ_κ ≥ 0$.** Constraint $\overline{|\log κ|} ≤ L$, with
  $L ≈ \log 10$, wide enough to hold a real goal curvature. Update
  $λ_κ ← \max(0, λ_κ + η(\overline{|\log κ|} - L))$.

- **Causal gain $g$: fixed.** It is how strongly a prediction responds to the confounding its
  witnesses detect. Any $g > 0$ drives the prediction to the same causal answer, because the
  integral witness accumulates until the instrument-predictable residual is gone, so $g$ sets only
  how fast it gets there, like a learning rate. Halving it (weights summing to one) failed 5 of 25
  witness experiment tests within their training budgets. Learning it from the integral witness's
  use $u$ of its norm budget, $\log g ← \log g + η(u - τ)$ with $τ = 0.5$, drove it to 5–110 and
  failed 6 of 25: a usage target makes the gain grow with the confounding, until the integral loop
  oscillates. The norm bound is slack at the end of 40 of 42 witness experiment runs, so there is
  no starved purification for a learned gain to fix.

- **Balance $b$: fixed at 0.** With weights $g e^{-b/2}$ on the integral objective and
  $g e^{b/2}$ on the proportional one, $b$ is their log ratio, so $b = 0$ weights both by $g$. A
  sweep over $b ∈ \{-3, …, 3\}$, three seeds each, worst seed reported:

  | $b$ | Causal mean | Exp. 6 bias | Exp. 6 variability | Exp. 6 variance slope | Nonlinear | Exp. 15, no loss | Exp. 15, adaptive |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | −3 | 0.97 | 0.017 | 0.175 | diverged | 0.16 | 0.63 | 0.63 |
  | −2 | 0.10 | 0.013 | 0.085 | 0.84 | 0.52 | 0.44 | 0.44 |
  | −1 | 0.24 | 0.037 | 0.037 | 0.050 | 0.28 | 0.23 | 0.32 |
  | 0 | 0.10 | 0.009 | 0.024 | 0.050 | 0.21 | 0.088 | 0.18 |
  | 1 | 0.15 | 0.059 | 0.023 | 0.063 | 0.31 | 0.066 | 0.073 |
  | 2 | 0.12 | 0.087 | 0.026 | 0.066 | 0.34 | 0.042 | 0.16 |
  | 3 | 0.12 | 0.076 | 0.039 | 0.050 | 0.18 | 0.035 | 0.29 |

  Integral-heavy balances oscillate and then diverge, and proportional-heavy ones leave more of the
  penalty's bias, so $b = 0$ is at or near the best everywhere but experiment 15. There, with five
  seeds, $b = 1$ lowers the mean slope error from 0.050 to 0.040 without the uncertainty loss and
  from 0.081 to 0.041 with the adaptive weight, but loses on one or two seeds each, and it raises
  experiment 6's bias sixfold. Control practice sets this ratio once per plant rather than by
  gradient. If a circuit needs a balance far from 0, autotune it from the residual's lag-one
  autocorrelation: negative (ringing) raises $b$, persistently positive (bias) lowers it, with a
  floor that keeps noise off the integral cliff.

- **Uncertainty weights $k_\text{unc} ≥ 0$, one per reward channel.** Each scales its own channel's
  variance and learns from its own channel's calibration excess, with no averaging over channels.
  The excess is $ρ = -2σ^2 ∂(L_\text{rec} + L_\text{conf})/∂σ^2$ for each step, the natural-gradient
  push of the circuit's other losses on the variance. With reconstruction alone it is
  $((μ_\text{boot} - μ)^2 + σ^2_\text{boot}) / σ^2 - 1$, whose conditional mean is zero when
  calibrated and about $γ^2 - 1$ in the variance trap. Update
  $k_\text{unc} ← \max(0, k_\text{unc} - η ρ)$. Any positive $k_\text{unc}$ makes the variance too
  narrow, which makes $ρ$ positive, so $k_\text{unc}$ needs no margin to decay to zero.

- **Curiosity and tracking weights, in log space.** Emitter credit on environment reward: perturb
  the log weight by $ε \sim \mathcal{N}(0, s^2)$ for a period and ascend
  $\overline{ε A_\text{env}} / s^2$, where $A_\text{env}$ is the environment-reward part of the
  critic's advantage. This needs a credit horizon as long as the learning effects the drives
  cause.

Steps:

- [x] Expose each metaparameter as a fixed setting whose default reproduces the previous
  behaviour.
- [x] Add `MetaParameter`, read with gradients stopped and kept within static bounds: multipliers
  in $[0, 10^3]$ for the shrinkage and uncertainty weights, log weights in $[10^{-3}, 10^3]$ for the
  curiosity and tracking weights. Route them to SGD at a meta
  learning rate. Experiments that keep the default `Solver` routing must add this entry before
  learning a metaparameter.
- [x] Learn the uncertainty weight (unless `TDSettings.fixed_uncertainty_weight`, meta learning rate
  0.01), and add an adaptive arm, starting at 1, to experiments 14–16. Five seeds each:
    - Experiment 16: the prediction escapes at updates 604–631, against 1067–1095 with the fixed
      weight. The weight falls to 0.0008, every late bias is at most 0.016, and the variance ratio
      is 1.000–1.004, against 0.30 with the fixed weight.
    - Experiment 14: the weight falls to 0.0003–0.0027, and the variance error is 0.011–0.029, as
      without the uncertainty loss (0.010–0.031).
    - Experiment 15: the weight first measured calibration against reconstruction alone. The
      variance witness settles the variance above that point, so the weight regrew to 0.3–0.9,
      fought purification, and left the slope at 1.07–1.17. Measuring the excess as the
      natural-gradient push of reconstruction and the confounding objective together,
      $-2σ^2 ∂(L_\text{rec} + L_\text{conf})/∂σ^2$, which equals the variance ratio less one with
      reconstruction alone, fixes this: the weight ends at zero, and the slope reaches 1.34–1.68,
      as without the loss (1.44–1.68), against 0.96–0.98 with the fixed weight. Experiments 14 and
      16 are unchanged, since their witnesses are inactive.
- [x] Scale the TD-error circuit's witness residuals. Reconstruction divides its residuals by the
  predicted variance $σ^2$, but the witnesses read raw residuals, so purification's loop gain grew
  with the variance. With live witnesses and a channel starting at a variance of 100, training
  diverged at fixed uncertainty weights of 0 and 1, and an adaptive weight overshot to about 217.
  Each channel now divides its mean residual by $\sqrt{c}$ and its variance residual by $c$, where
  $c$ learns by descending $\log c + σ^2 / c$ with $σ^2$ held fixed. The weight then peaks near 14,
  and both channels end calibrated. The scale is constant across contexts, since one that varied
  with the predictor could correlate with the confounder.
    - Experiments 14 and 16 are unchanged, since their witnesses are inactive.
    - In experiment 15, $c ≈ 5$, which slows purification about fivefold at the same learning rate.
      Raising the rate from 0.003 to 0.05 makes up for it: with an adaptive weight, the slope ends
      at 1.47–1.49 over five seeds, without overshooting. SGD stays stable up to a rate of 0.2 and
      diverges at 0.4.
    - Under Adam at the agent's rate of 0.003, experiment 15's slope averages 1.50–1.52 late in
      training. It cycles with a standard deviation of 0.05, against 0.17 with raw residuals and
      0.01 without momentum.
- [ ] Test Adam without momentum in the full agent.
- [ ] Check whether the mismatch circuit, whose witnesses also read raw residuals, needs the same
  scaling.
- [x] Try learning the causal weight from its use of the norm budget. It destabilized purification,
  so it is now a fixed causal gain of 1 in the agent settings (see above).
- [x] Sweep the balance. It is fixed at 0, so the causal gain weights both witness objectives
  (see above).
- [ ] Test instrument centring without mean shrinkage, at fixed raw precision. Check that a channel
  without a goal does not drift, that an action with a steady nonzero optimum reaches it and keeps
  its injected noise, that a sensation's offset and scale stay bounded while its children learn to
  read it, and that the instrument averages zero within each context when the parents' gains differ
  between contexts.
- [ ] If it holds, replace mean shrinkage with instrument centring in the emitter. If only
  sensations or prospects drift, keep a small fixed weight for them.
- [ ] Find why raw precision collapses toward zero when the observation map's precision trains
  against its own experiments. It happens with fixed and learned mean shrinkage weights.
- [ ] Learn the precision shrinkage weight; check experiment 11, which measures precision only.
- [ ] Learn the curiosity and tracking weights in the full agent.

## Tests

- [ ] Smoke-test `SIPAgent.step` with `eqx.filter_jit` and with `vmap` over a batch of agents.
- [ ] Test `_predictor_for` with three layers in both `Sensations` and `Intentions`.
- [ ] Test that `SIPAgent` broadcasts each summed TD advantage source to all intention levels
  and sends the TD reconstruction loss and confounding objective to prospects.

## Open design questions

Not blockers; record so they are not lost:

- [ ] Verify the gain-weighted witness norm bound once recruiters supply gain.
- [ ] Check whether high recruiter gain requires a numerical guard in `scale_evidence`.
- [ ] Evaluate a low-rank diffuse readout for prospects.
- [ ] Design a DAG for sensations and intentions with per-feature TD advantage routing.
- [ ] Learn pseudo-rewards maximally controllable by specific intentions from environment reward,
  curiosity, and tracking. See “Controllable pseudo-rewards” in the thesis TODO.
- [ ] Find why the uncertainty loss stalls TD purification. In experiment 15, purification
  approaches the causal value slope of 1.5 without the uncertainty loss but stalls near 0.87 with
  it, while the confounding objective stays positive. Check whether the variance residual, which
  the loss's downward variance bias keeps positive, consumes the integral witness's norm budget.
