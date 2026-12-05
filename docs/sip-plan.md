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
- **Ablation switches.** Allow `damping_weight = 0` in `MismatchSettings`, keeping the default
  of 1 and rejecting negative and non-finite values. Drop the integral term from the prediction's
  update with a flag on the experiment's model, so the circuit and the thesis keep a single
  integral term. In every arm, each witness keeps training on its own loss.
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

## Loss weighting

SIP has three meta-parameters, and each is a fixed weight on one loss term:

| Weight | Symbol | Term it scales | Value | Moves the fixed point? |
| --- | --- | --- | --- | --- |
| Precision shrinkage | ρ | Precision shrinkage loss | 0.025 | Yes, it pulls precision toward one. |
| Uncertainty weight | none in the thesis, implicitly 1 | Uncertainty loss | 1 | Yes, it pulls the variance down. |
| Damping weight | `k_prop` | Proportional witness objective | 1 | No, it only shapes how purification gets there. |

Each weight is relative to the reconstruction loss, whose weight is 1, and to the integral
objective, whose scale the witness norm bound fixes. Experiments 11 and 14–16 show what the two
regularizers cost:

- Precision shrinkage biases precision credit's fixed point toward the prior by about 5%.
- The uncertainty loss frees a broad, wrong prediction (experiment 16). But it holds the variance
  at about 0.3 times the return variance (experiment 14) and stalls TD purification (experiment
  15).

A weight that is large while the main loss has no signal and falls to zero once it does would keep
each regularizer's protection without its bias.

The machinery for adaptive loss balancing already exists in git history. It was added in
`6af882f`, `4929af2`, `946c5de`, `b99e4b8`, and `0a5b26f`, and removed in `0e01346` and
`75a3683`. It consisted of:

- named loss gradients routed per parameter group in the shared trainer;
- MTAdam over the mismatch prediction maps' reconstruction and confounding losses;
- MTAdam over the TD prediction map's reconstruction, confounding, and uncertainty losses.

One step replaces all three weights:

- [ ] Replace the three fixed weights with adaptive balancing.
    - Restore the balancing machinery.
    - Split the proportional objective out of the confounding objective so that it can be balanced
      on its own.
    - Balance the curvature and shrinkage cotangents. These are credit cotangents, not trainer
      losses, so check whether the restored routing reaches them or they need their own balancer.
    - Rerun experiments 6, 11, and 14–16 against the current fixed weights. Check four things:
        - Precision stays calibrated where experiments identify curvature and stays bounded where
          they do not.
        - Experiment 16's prediction still escapes the variance trap.
        - Experiment 14's variance approaches the return variance.
        - Experiment 15's purification reaches the causal slope.
    - Then test the change while the observation map learns.
    - If balancing wins, update the thesis. It currently has the prediction maps descend the
      unweighted sum of their losses.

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
  reaches the causal value slope of 1.5 without the uncertainty loss but stalls near 0.96 with it,
  while the confounding objective stays positive. Check whether the variance residual, which the
  loss's downward variance bias keeps positive, consumes the integral witness's norm budget.
