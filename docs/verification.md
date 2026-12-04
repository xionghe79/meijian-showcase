# Showcase verification

Date: 2026-12-04. This is a separately edited portfolio snapshot from source commit
9f781f6. No source history, private configuration, photos, restricted knowledge or
derived retrieval corpus was copied. The original repository is not modified.

## Reproduction environment

A new Python 3.12 virtual environment was created in the showcase directory.
Locked requirements and the editable project were installed there; pip check found
no broken requirements. npm ci installed frontend dependencies separately. Neither
the original .venv nor original node_modules was copied. Runtime ports are 8870/5273,
so the original local application need not be stopped.

## Observed checks

| Check | Observed result |
|---|---|
| Initial public demo acceptance | 3 failed / 1 passed before implementation, then 4 passed |
| Demo source permissions / tampering / real-report isolation | Added failing isolation test, then relevant gates passed; 9 public acceptance cases in the final suite |
| Relevant backend APIs and source boundaries after demo write protection | 13 passed |
| Final Web acceptance script | 132 passed in 10.98s; includes final 9 public snapshot cases |
| Browser workflows | 8 passed, including 390px layout, report, explanation, QA evidence, explicit background and clear |
| Frontend build | TypeScript and Vite passed |
| Launcher self-test | Passed syntax, missing-dependency, occupied-port refusal and import preflight; did not start processes |
| Git-index export | Package loaded under core.autocrlf=false and true; protected text stays LF |
| Final package and path scan | No forbidden reference/data paths or high-confidence token patterns in staged candidate files; only one explicitly generated PNG |

The complete retained backend suite was run during preparation. The initial run
had 3764 passes and four failures: one assertion still expected the original port,
and three expected private knowledge that is intentionally excluded. These public
snapshot expectations were corrected without changing the original tests. The
final retained full run produced **3771 passed, 2 setup errors in 375.12s**.
Both errors were legacy Tk window fixtures unable to initialize Tcl/Tk resources
(fonts.tcl / scale.tcl) in that batch. The two failing cases independently reran
as **2 passed in 2.92s**. This does not prove full-batch stability or fix the host's
Tk resources, and the full suite is not labeled all green. The Web-only acceptance
script avoids desktop-window initialization while leaving every retained test in
place. The final Web acceptance script separately passed all 132 selected tests.

## Independent review

A read-only reviewer found synthetic explanations/advice could apply to the
optional real-analysis flow. A failing test reproduced this. Server-only demo
gates now keep synthetic content out of real reports, and demo sessions reject
upload/prepare/execute. The reviewer independently ran 11 related tests and the
local verification script, closed the finding and found no further issue in that
reviewed scope. A follow-up independently verified both Git-index export modes
and checked the publication wording. The reviewer did not certify legal ownership,
all dependencies or the final full suite.

## Interpretation and limits

All model calls in this task were HTTP MockTransport or absent; real external
model calls: 0. The full demo constructs a fixed report and draws diagrams. It does
not run visual inference. Structural tests, mock tests, browser success and fixture
counts are not real-face accuracy, medical validity or provider-reliability metrics.

The initial snapshot preparation performed no external deployment, remote creation,
push, original-history rewrite or commit. The owner subsequently explicitly authorized
the first commit and public upload to xionghe79/meijian-showcase. This standalone
showcase starts with its own initial commit; the original development history remains
local. License remains limited portfolio evaluation permission, not an OSI open-source
license. GitHub source publication does not deploy the application as a public service.

This verifies a fresh local dependency installation and staged-byte exports on the
same Windows machine, not a clean separate operating system, all possible Git
settings or cross-platform support. Source permissions have been handled by exclusion
and new original demo content, not by obtaining approval for excluded documents.
