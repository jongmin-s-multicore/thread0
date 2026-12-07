# LC6-patch arms (values)

Made 2026-12-02T19:57:58Z. Steps 4-12. Marks only; the verdict sentences are the Designer's.

## Gate counts (PT by the shared decoder, PV by G3)

| arm | run-checkpoints | G1 | G2 | G3 | passes |
|---|---|---|---|---|---|
| PT-A | 10 | 10 | 0 | 0 | False |
| PT-B | 10 | 10 | 1 | 0 | False |
| PT-C | 10 | 10 | 10 | 10 | True |
| PV-A | 10 | 10 | 0 | 0 | False |
| PV-B | 10 | 10 | 0 | 0 | False |
| PV-C | 10 | 10 | 10 | 0 | False |

## Hypotheses

- H-gate: 거짓
- H-token: 거짓
- H-form: 참
- H-out (small): 읽지 않음
- H-out (large): 읽지 않음

## Out-of-range classes (decoder, judged)

| row | 0.10x u_edge | 4.2x u_rel |
|---|---|---|
| PT-A | 0.165 (kept) | 0.227 (undetermined) |
| PT-B | 0.542 (partial) | 0.228 (kept) |
| PT-C | 0.237 (kept) | 0.085 (kept) |
| DINO-WM all9-lr | 0.456 (partial) | 0.046 (kept) |

## Checks: {"V-complete": true, "inputs_same_after": true}

Diverged: []
