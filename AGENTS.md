# Rules for agents

## Never push to `main` or `exact`

Both are copied to a public GitHub repository within minutes, and a published commit cannot be taken back. Push to them only when the operator has approved that specific release in their own words. A finished task, passing tests or an earlier approval are not enough.

## Where work goes

| Work | Branch |
| --- | --- |
| Engine, adapter or build | your own branch, then `prod` once it is accepted |
| Corrections of the exact variant | your own branch from `exact`, then `exact` |
| Boot checks, fixtures and measurements | `diag` |
| Service files of one machine | `host-<name>` |

- `exact` is release 275 without the rounded kernels of 276. It is public like `main`, so the rule above holds for it too. Never merge `prod` or `main` into it.
- `prod` is the engine in use. Fix it there first, then merge `prod` into `diag` and `host-*`. Never merge those back into `prod`.
- Keep `prod` linear, without merge commits. It is what the next release will be made of.
- No force pushes, and no deleting or rewriting of other people's branches. Fetch before you push.
- Run `bash port/check-branches.sh` before pushing. It needs local `prod`, `diag` and `host-morgul` branches.

## What must not be committed

Credentials, keys, addresses, account names, prompts, answers, routes, scores, request IDs, model weights or build output. This applies to every branch. Host paths belong only on `host-*`.

## Before you change the running service

Ask the operator before you occupy the cards or stop, restart or replace the service. Other people may be using it. Build and test beside it.

## Checks

- Without `build/mode276` tokens and logits must stay bitwise identical to `prod`. With it, compare with `prod` in the same mode and with one user, since the kernels depend on the load. Any further change that is not exact needs the operator's consent first. On `exact` nothing may change a bit.
- Compare performance with the same prompts, settings and power limit for both versions. Report the build, the profile and the spread.
