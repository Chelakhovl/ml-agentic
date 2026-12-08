# Independent engineer pilot

**Status: not conducted.** Automated verification is not a substitute for this
walkthrough. Ask one engineer who has not configured the project to follow
the [setup guide](README.md). Hand them the commit link, a clean host or
checkout, and named operator/approver credentials through an approved secure
channel. Do not provide step-by-step coaching unless necessary; record each
intervention instead.

## Tasks and acceptance checks

- [ ] From the clean checkout, install dependencies, prepare the example and
  start the stage using only the README. Record time to first successful page.
- [ ] As operator, submit **COCO8 – manual review**. Identify which dataset
  version was used and how to see progress and metrics.
- [ ] As approver, record a decision; verify that the audit shows who started
  and who approved/rejected it. Check an operator cannot approve and a
  viewer cannot submit. Confirm that approval did not deploy anything.
- [ ] As operator, submit **COCO8 – quality rejection**. Find the failing
  check without help; verify no approval can be recorded for that run.
- [ ] Repeat the original run with the pinned inputs. Compare dataset version,
  config and outcome to the first run. Report any unexplained difference.
- [ ] With both processes idle, take an offline backup; confirm it contains the
  queue and known run. Restart the stage and confirm the run remains visible.

## Record the results

| Field | Result |
|---|---|
| Date, commit SHA, OS, Python/Torch/Ultralytics | |
| Engineer (initials or anonymous identifier) | |
| Minutes to first working page / run ready for review | |
| Run IDs: first / refused / repeat | |
| First decision, failed quality check and repeated outcome | |
| Tasks independently completed / total | |
| Assistance needed: step, exact symptom, minutes | |
| Data or auth issues; what was not tested | |
| Highest-priority change before the next pilot | |

Treat this as one adoption signal, not a performance benchmark. Use the
observed friction to pick the next backlog item; don't infer team-wide time
savings from one run.
