# ENRG-AI — Intelligence layer of the AXIS ecosystem

ENRG-AI is the **intelligence layer** of the AXIS protocol: a hybrid AI
oracle (anomaly detection, generation forecast, market signals), a
federated learning aggregator, and a coding agent over the ENRG / Axis
codebase.

> **Constitution:** the AI oracle is a **source of signals, not decisions**.
> It produces observations; the **Policy Engine** (ADR-0003) decides.

## Ecosystem

ENRG-AI is **Layer 3** of the Axis ecosystem — the intelligence layer: the AI
oracle produces **signals, not decisions** (constitution C-1), federated
learning trains the global model without data leaving devices, and the DAO
governs model evolution.
One map of all layers: [**Ecosystem map**](https://github.com/AntonGrid/Axis-protocol/blob/main/docs/ECOSYSTEM.md) ·
[**Constitution**](https://github.com/AntonGrid/Axis-protocol/blob/main/docs/CONSTITUTION.md) ·
[**Glossary**](https://github.com/AntonGrid/Axis-protocol/blob/main/docs/GLOSSARY.md).

| Layer | Repo |
|---|---|
| L0 Standard | [Axis-protocol](https://github.com/AntonGrid/Axis-protocol) |
| L1 Reference implementation | [Axis-core](https://github.com/AntonGrid/Axis-core) |
| L2 Domain profile (energy) | [ENRG](https://github.com/AntonGrid/ENRG) |
| **L3 Intelligence** | **ENRG-AI (this repo)** |
| L4 Interfaces | [enrg-landing](https://github.com/AntonGrid/enrg-landing) · [Axis-connect](https://github.com/AntonGrid/Axis-connect) |

## Layout

```
agent/
├── main.py            # entry point
├── cli/               # interactive shell + dispatcher
├── commands/          # user-facing commands (analyze, impact, ...)
├── core/              # intent detection, reasoning, prompts
├── index/             # symbol index over codebase + ranking
├── graph/             # call graph + impact analysis
├── knowledge/         # extraction of nodes (symbols / imports)
├── context/           # building LLM context from search results
├── db/                # SQLite knowledge base (files / symbols / imports)
├── reader/            # raw file reading
├── fed/               # federated learning (signed contributions, FedAvg)
├── hfl/               # hierarchical FL: regions → global (axis-fed/2)
├── digital_feeds/     # universal open-world data feeds
├── digital_train/     # domain-agnostic self-training (trends/anomalies/links)
├── market/            # normalized price feeds (USD/kWh) + price×time model
├── pilot/             # closed-loop DePIN simulation (device→model→action→reward)
├── multidomain/       # shared backbone + per-domain heads (transfer learning)
├── evolution/         # DAO-driven self-evolution (propose→vote→A/B→canonicalize)
├── physics/           # coherence, curiosity, the economic agent, the cognitive physics
└── llm.py             # Ollama client (qwen2.5-coder:7b)
tests/                 # pytest suite
```

## Proof-of-Intelligence (ERS economy & leaderboard)

PoI is the second earning channel of the ecosystem: reputation (ERS) and
influence for **quality federated contributions**, screened by MAD and weighted
by ERS (constitution C-6 — *quality has a price*).

```bash
python -m agent.leaderboard --rounds 5 --gateways 5   # ERS loop simulation
```

- `agent/fed/ers.py` — ERS update after each round: accepted gain, rejected
  outliers decay to a floor; ERS feeds back as the next round's sample weight.
- `agent/fed/ers_loop.py` — AI anomaly signals → on-chain `report_anomaly`
  severity (mirrors the ENRG program's `apply_anomaly_penalty`).
- `agent/fed/digest.py` — contribution SHA-256 digest (base58) + signed
  `axis-fed-commit/1` commitment contract; the on-chain write stays
  oracle-only (ADR-0010).
- `agent/fed/transport.py` — **real FL transport** (audit P3-4): a stdlib HTTP
  aggregator that verifies every Ed25519-signed contribution, collects the
  round, runs FedAvg + MAD screening and serves the global weights; an httpx
  client (`submit_contribution` / `close_round` / `fetch_weights`). Tests:
  `tests/test_fed_transport.py`.
- Tests: `tests/test_ers.py`, `tests/test_ers_loop.py`, `tests/test_leaderboard.py`.

### Live AI-oracle attestation (setup)

The landing widget reads a **signed** attestation from
`https://antongrid.github.io/ENRG-AI/ai/assessments.json`. To make it LIVE:

```bash
# 1. One-time: enable Pages + create the signing secret (needs a token):
GITHUB_TOKEN=ghp_xxx .venv/bin/python scripts/setup_pages.py --key <base64-seed>
# 2. Then run the workflow once, or let the cron (30 min) do it:
#    https://github.com/AntonGrid/ENRG-AI/actions/workflows/signals.yml
```

Manual path: Settings → Pages → branch `gh-pages`; Settings → Secrets →
Actions → `AXIS_AI_SIGNING_KEY` (base64 Ed25519 seed).

## Hybrid AI oracle (signals)

The AI oracle is a **source of signals, not decisions** (ADR-0003 / C-1). One
heartbeat collects uncertainty-aware observations across the ecosystem:

- `generation_forecast` — Wh per bucket + 80% interval (Holt trend, `agent.forecast`);
- `generation_anomaly` — last point outside the model's MAD band;
- `market_forecast` — USD/kWh next steps for dayahead/p2p/spot + 80% intervals.

```bash
python -m agent.signals --source offline --horizon 8            # deterministic demo
python -m agent.signals --source online  --horizon 6            # live oracle, graceful fallback
python -m agent.signals --output signals.json                   # JSON output
```

Bundles are Ed25519-signable (`sign_bundle` / `verify_bundle_signature`,
canonical JSON per `agent.fed.protocol`) so a Policy Engine can verify the
signal source. Tests: `tests/test_signals.py`.

## Coherence physics (entrain, L3)

A park of producers is read as one medium: each producer is an oscillator whose
state is a frequency, and what two producers have in common is written into the
link between them. The maths is a bit-exact port of the oscillator book's
reference implementation (`entrain/julia/kuramoto/basic.jl`), so every number can
be compared with Julia one by one.

```bash
python -m agent.physics --scenario mixed --output coherence.json  # a week with 4 declared changes
python -m agent.physics --scenario clean                          # a park that is fine
python -m agent.physics --source online --output coherence.json   # live oracle, graceful fallback
python -m agent.physics.benchmark                                 # this layer vs the MAD rules
```

Four readings per producer — `silence`, `resonance` (`S(Δω)`), `phase` (`Δθ`
against the park's own drift), `memory` (the written link `W`) — combine into a
`score ∈ [0, 1]`. The reading is a day's reading: a phase is demodulated over
exactly one revolution, so a value at `t` is what the last day sounded like.

Signals leave in the oracle's own `SignalBundle` (`kind="coherence"`), so
`sign_bundle` / `verify_bundle_signature` work unchanged, and `CoherenceSignal`
fits the existing opt-in gate `PolicyEngine.evaluate_ai_anomaly` — no new flag,
no new reason code, no protocol change.

The layer is **blind to level by construction** (a factor does not move a phase)
and quiet in a quiet park; the measured matrix against the MAD rules is in
`tests/test_physics_benchmark.py`. The boundary with the protocol is written
down in `../entrain/docs/ENTRAIN-BOUNDARY.md`.

How to run it, what the 11 functions are and what is inside `coherence.json`:
[`agent/physics/README.md`](agent/physics/README.md). For an outside reader
(investor, partner, auditor): [`docs/PHYSICS_INTEGRATION_SUCCESS.md`](docs/PHYSICS_INTEGRATION_SUCCESS.md).

Tests: `tests/test_physics_oscillator.py` (the port against a Julia fixture),
`tests/test_physics_park.py`, `tests/test_physics_signal.py`,
`tests/test_physics_benchmark.py`.

## Statement #87: is the relief too perfect? (sterility index)

`agent.physics.sterility` ports Statements #87 and #88 of the book
(`entrain/julia/kuramoto/consistency.jl`) and compares with the Julia run in
`tests/fixtures/sterility_reference.json`:

- **#87 — the sterility index.** Residuals of a memory relief against the
  theoretical decay, `δ_t = relief(t) − R₀·e^(−εt)`, are normalised and read
  two ways: Anderson–Darling `A²` (a lived relief leaves non-normal residuals,
  a formula leaves none, so `A² = 0` is *caught*) and `CV(relief)` (below 0.5 %
  the spread is under the physical floor the written 1 % miss puts there). Fail
  — `A² < 0.1` or `CV < 0.005` — and the reading is
  `synthetic_collusion_detected`; the Axis-core Policy Engine can block a mint
  on that reading (`enforce_sterility`, opt-in, see
  `Axis-core/docs/policy-engine.md`).
- **#88 — why the λ\* iteration has a limit.** `smooth_max` is the LogSumExp
  smoothing of the binding requirement, `banach_iteration` is the iteration
  with Banach's estimate read next to the limit.

The picture Anton asked for — counter, coherence and relief against
`e^(−εt)` on one page:

```python
from agent.physics import plot_depin_dynamics

plot_depin_dynamics(timestamps, energy_wh, R, share_spread, relief_trace,
                    memory=1e-3, path="depin_test_plot.png")
```

`matplotlib` is optional: `pip install 'enrg-ai[plot]'`. Tests:
`tests/test_physics_sterility.py`, `tests/test_physics_plots.py`.

## Curiosity: which stream deserves the next look (L3)

Above the park sits the body from `agent.physics.organism` — sensorium, homeostasis,
mirror. The mirror answers *"is this the world, or my own emission?"*. The next
question is cheaper and harder: **which stream is worth another look**, when looking
at all of them at once is not possible. `agent/physics/curiosity.py` answers it with
an expected information gain in four measured factors, each of which can be printed
and disputed on its own:

```
curiosity = reality(R) × 2V/(V + V_ref) × (1 − e^(−Λ/0.25)) × 1/(1 + 0.5·looks)
```

Every factor is a gate, not a bonus: a stream that does not move costs exactly zero
even if it is real, and a stream that moves but does not explain *itself* costs zero
even if it moves more than anything else. Structure is tested against the exact null
`P(R² > r) = (1 − r)^((n−2)/2)` with a Bonferroni correction over lags — measured on
pure noise it fires 0/120 at any α from 0.5 down to 0.01, and 0 of 33 no-repeat
streams (permutations, a random walk, AR(1), a frozen sensor) fire at all.

Measured on the offline sensorium, with no label anywhere: a forgery (a block of a
real feed re-served) ranks **0.815** and a replay **0.807**, while a control copy of
the very same bytes ranks **0.000** — the difference is the repeat, not the
provenance. A frozen sensor ranks 0.000. The organism then asks six questions
(*where*, *what next*, *what is it really*, twice) and stops because curiosity
crossed the threshold (0.815 → 0.546 → 0.410 → 0.326), not because a counter ran out.

```bash
python -m agent.physics.organism --offline --explore --curiosity-plot curiosity.png
```

The limitations are measured, not disclaimed: the detector catches *the same window
again* — the question a forgery actually asks — and does not catch periodicity of a
window summary, nor a forgery shorter than two fixations. Demo:
`notebooks/curious_agent.ipynb` (its rule is declared before the run). Details and
numbers: [`agent/physics/README.md`](agent/physics/README.md). Tests:
`tests/test_physics_curiosity.py`, `tests/test_physics_plots.py`.

## The economic agent: a verdict with a price (L3)

A body that is never hungry never learns to be careful. `agent/physics/economy_sim.py`
is the market the body works in: three streams per contract, one of them synthetic,
**50 credits** for a correct verdict, **30** for a wrong one, and **10 credits of
rent every four iterations** whether or not there is work. Which kind of synthetic
is public; which *stream* is not — the `Contract` object does not carry the answer,
and the truth surfaces only in the settlement, after the verdict is paid for.

Four kinds sit in the mix: `repeat` (a block re-served) and `replay` (a half copied)
are solvable by the structure arm; `surrogate` (phase-randomised, same spectrum) and
`noise` are not, and the whole exercise is discovering which half is which. The
penalty is 30 rather than Anton's 20 for an arithmetic reason: at 50/20 and three
streams a blind guess is worth `+3.33` per contract, so "take everything and guess"
would be the optimal policy and a refusal would be an error rather than caution.
At 50/30 the same guess is `−3.33` and the break-even accuracy is `30/80 = 0.375`.

`agent/physics/worker.py` is the decision. Its confidence is a blend of what this
contract's survey says (`Certainty.probability`, with the epistemic weight being how
often the answer survives five perturbations of the data) and a *pessimistic* bound
on the kind's record (`EpisodicMemory.belief`: the mean minus one standard error).
It bids when `p ≥ 0.375`, refuses when it does not, and buys at most two paid
lessons per kind while the balance can absorb the fine. Both banks are compared
against the policies that do not think: refuse everything dies of rent, guess
everything dies of fines.

Measured, seed 11, 120 iterations: 65 taken, 62 won (95%), 55 refused, the 55
refusals saved **1050 credits** of fines that would have been charged, and the
balance ends at **2760** from a start of 50. The surrogate and noise kinds are
taken twice each — the two paid lessons — and refused forever after; the replay
kind is taken 19 times and won 18.

```bash
python -m agent.physics.worker --iterations 120 --plot economy.png
```

Demo: `notebooks/economic_agent.ipynb` (balance, refusals that saved credits, UCB
and the attention share; the acceptance rule is asserted in the last cell). Tests:
`tests/test_physics_economy.py`, `tests/test_physics_worker.py`. No exchange, no
wallet, no key, no network: credits exist as one float per simulation.

## Energy generation forecasting

Live forecast from the real oracle proof stream (Wh per bucket, Holt linear
trend with horizon-widening prediction intervals, numpy only):

```bash
python -m agent.forecast                        # live oracle, 15-min buckets, 8 steps
python -m agent.forecast --bucket-minutes 10 --horizon 12
python -m agent.forecast --source offline --horizon 6 --output forecast.json
python -m agent.forecast --csv out.csv          # same CSV contract as the TimesFM skill
```

The CLI writes JSON + CSV; the CSV follows the `timesfm-forecasting` skill
contract (`../../skills/`), so the engine can be swapped to TimesFM / aeon on
a beefier machine without changing callers. Unit tests: `tests/test_forecast.py`.

## Digital self-training (background)

The digital layer learns on open-world signals — weather, finance, macro,
news, blockchain, science — with no domain hardcoding:

```bash
# one training cycle on deterministic series (no network)
python -m agent.digital_train.pipeline --once --offline --points 48

# background loop (online: real APIs/RSS/RPC, history accumulates in state)
python -m agent.digital_train.pipeline --loop --interval 3600 --state digital_state.json
```

The trained weights are shaped as a signed federated contribution
(`agent.fed`), ready to join the global model.

## Install & run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m agent.main
```

## Tests

```bash
pytest
```

The full agent suite runs with no network, no key and no chain. A few dependencies
are *workspace* ones and are named rather than hidden: the tests for the sibling
`axis_core` package skip when that package is not installed, and the `entrain_infer`
core plus the scikit-learn datasets are needed by the genome/sensorium/organism
tests — on a box without them those tests say so by name, which is why the full run
is a *workspace* command, not a pip-install one.


## Production Readiness

What is already a property of the code, what an operator must supply, and what
this repository still does not have. Written for one VPS, because that is the
size of the thing: nothing here needs a cluster, a broker or a database.

### What is ready

* **One process, no services of its own.** The package is pure Python
  (`requires-python >= 3.10`, 3.12 tested) and **opens no port**: every entry
  point is a module run (`python -m agent.<module>`). State is a JSON file whose
  path is an argument, so "deploy" is a checkout, a venv and a unit file.
* **A working offline mode.** `--offline` on the self-training loop, the
  coherence CLI and the forecast CLI yields the same numbers every time with no
  egress at all — a box with a broken route still trains, forecasts and reports
  instead of idling.
* **No secrets in the tree.** No endpoint, no key and no address is written in
  the source: anything that needs configuration reads the environment, and `.env`
  is gitignored while `.env.example` documents the names.
* **A suite that runs without a network.** The tests need no network, no key and
  no chain; a full run is a *workspace* command because a few tests import
  sibling packages by name (see above).

### What this is not

An honest list, so nothing above is read as more than it is:

* **no metrics endpoint, no alerts, no tracing.** Logs go to stdout, a supervisor
  (`systemd`, `compose restart`) is the entire availability story, and the health
  check is a state file's mtime. Put the unit behind your own monitoring.
* **no secret manager** — no KMS, no HSM, no multisig, no per-request key
  scoping. An operator who needs those should keep signing in their own service.
* **no lock file** — dependencies are floors in `pyproject.toml`, so a rebuild can
  move them. `pip freeze > constraints.txt` on the box that works, and rebuild
  from that.
* **state is local JSON** (`digital_state.json`, `.cache/`) — back it up or lose
  the accumulated history.



## Roadmap (Phase 0–1)

### Phase 0 — foundation ✅
- [x] Packaging: `pyproject.toml`, `requirements.txt`
- [x] Tests migrated to pytest (`tests/`)
- [x] `axis_core/ai/` scaffold — `SignalProvider` neutral stub (in Axis Core)
- [x] `projects/` — wired ENRG, enrg-landing, Axis-core (symlinks, see `scripts/link_projects.sh`)

### Phase 1 — hybrid AI oracle ✅ (in Axis Core)
- [x] Anomaly detection over device history (energy/power spikes, nonce jumps)
- [x] Production forecast (dependency-free linear model)
- [x] Policy gate `enforce_ai_anomaly` / `ai_anomaly_threshold` (opt-in)
- [x] Oracle integration — `ai_anomaly_flagged` reason, default behavior unchanged

### Phase 2 — federated learning ✅
- [x] `agent/fed/protocol.py` — Ed25519-signed contribution format (canonical JSON)
- [x] `agent/fed/local_train.py` — light model trained on the gateway
- [x] `agent/fed/aggregate.py` — FedAvg + signature verification + MAD outlier removal
- [x] `agent/fed/simulate.py` — N-gateway demo (`python -m agent.fed.simulate`)
- [x] Tests: `tests/test_fed_*.py` — ENRG-AI: 45 passed

### Phase 2.5 — hierarchical FL (HFL) ✅
- [x] `agent/hfl/protocol.py` — `axis-fed/2` (level/domain/region/version/quality signed)
- [x] `agent/hfl/region.py` — `RegionAggregator`: verify + MAD + reputation-weighted FedAvg → signed regional contribution
- [x] `agent/hfl/global_aggregator.py` — `GlobalAggregator`: regions → read-only global model
- [x] `agent/hfl/weights.py` — ERS reputation multipliers (floor for new devices)
- [x] `agent/hfl/simulate.py` — gateways → regions → world demo (`python -m agent.hfl.simulate`)
- [x] Tests: `tests/test_hfl.py` — ENRG-AI: 78 passed

### Phase 3 — market & action (step B) ✅
- [x] `agent/market/feeds.py` — normalized USD/kWh feeds (dayahead/p2p/spot/macro) + TTL cache + offline generators
- [x] `agent/market/model.py` — price×time matrix
- [x] `axis_core/ai/recommender.py` — SELL/STORE/BUY/HOLD ranking (confidence + rationale)
- [x] `PolicyEngine.evaluate_trade` — trade right / volume limits / DAO gate (Axis Core)
- [x] `POST /market/recommend` — end-to-end API (Axis Core)
- [x] Tests: ENRG-AI **84 passed**, Axis Core **141 passed**

### Phase 3 — closed-loop pilot (step C) ✅
- [x] `agent/pilot/sim.py` — full loop: device (solar + storage) → seasonal forecast
      (retrained in-loop) → market price → Recommender → `evaluate_trade` →
      action → USD reward → ERS/forecast feedback
- [x] Recommender learned to sell stored energy above the average price
      (premium SELL rule, Axis Core)
- [x] `python -m agent.pilot.sim` — 50 devices × 168 h demo
- [x] Tests: ENRG-AI **91 passed**, Axis Core **144 passed**

### Phase 3 — multi-domain + DAO evolution (step D) ✅
- [x] `agent/multidomain/` — `MultiDomainModel`: shared temporal backbone +
      per-domain heads; transfer learning (new domain fits only its head,
      few-shot) and failure isolation
- [x] `agent/evolution/` — staked DAO voting (quorum/majority, append-only
      ledger) → A/B arena on the pilot → canonicalize / roll back
- [x] Demo: `python -m agent.evolution.loop` — the system improved itself
      (canonicalized `min_sell_storage_ratio 0.1`, +2.2%) and rejected a bad
      experiment (aggressive premium, rolled back)
- [x] Tests: ENRG-AI **104 passed**

See `GLOBAL_AI_ARCHITECTURE.md` for the full vision.

