# ADR-0001: Use a built-in simulator as the primary data source

- **Status:** Accepted
- **Date:** 2026-12-19
- **Deciders:** aanwwya

## Context

The project needs multivariate industrial time-series data with labelled faults to
demonstrate anomaly detection, fault classification, and root-cause analysis. The obvious
choice is the Tennessee Eastman Process (TEP) benchmark, but the canonical extended TEP
dataset is ~1.3 GB, shipped as `.RData`, and requires a manual download/convert step. The
goal is a project that a reviewer can clone and run with **no manual work**.

## Decision

Ship a deterministic, seeded **process simulator** in the repo as the primary data source.
Provide an optional, non-blocking adapter to auto-download TEP later.

## Consequences

Positive:
- Zero manual setup; no large downloads; small repo.
- Fully reproducible (seeded).
- We know the ground-truth cause sensors, enabling quantitative root-cause evaluation.

Negative:
- Data is synthetic and may be seen as less "real" than TEP.
- Requires care to make dynamics non-trivial (correlation, lag, modes, overlapping faults).

Mitigations:
- Non-trivial dynamics and confusable fault signatures.
- Optional TEP adapter as a stretch goal.
- Honest documentation of the simulated nature of the data.

## Alternatives considered

- **Manual TEP download only:** rejected — violates "no manual work".
- **Commit TEP subset to git:** rejected — large binary data in git.
- **Both required:** rejected — adds fragility to the default path.
