# Architecture

```mermaid
flowchart LR
    UI[React workbench] --> API[Loopback FastAPI]
    API --> SESSION[Bounded in-memory session]
    SESSION --> DEMO[Explicit synthetic report fixture]
    SESSION --> LIVE[Optional single-confirmation provider adapter]
    LIVE --> CHECK[Strict candidate and evidence validation]
    CHECK --> REPORT[Immutable report projection]
    DEMO --> REPORT
    REPORT --> KNOWLEDGE[Exact demo-knowledge lookup and hash checks]
    REPORT --> QA[Finite report-question router]
    KNOWLEDGE --> QA
    REPORT --> BACKGROUND[Optional consented background]
    BACKGROUND --> PROSE[Deterministic four-section report]
```

The two input paths have different meanings. Synthetic demo reports are explicitly
constructed fixtures. They exercise report, knowledge, QA and evidence APIs but
do not demonstrate visual inference. The optional real path accepts untrusted
model candidates and performs independent structural/relationship checks.

The browser never holds a provider key. Real configuration is read only during
explicit preparation, not during the no-key demo. Paid calls are not retried.
Pictures and backgrounds are bounded in-memory and are not application logs.

Result identity, source tokens, conversation revisions and knowledge hashes prevent
old evidence or answers from silently surviving a source/background change.
Unknown side or unsupported question semantics lead to clarification or absence.
Knowledge withdrawal never changes the underlying visual observation.

Text files use explicit LF checkout rules. The newly authored public package
records hashes of the actual showcase contract files, not private working-tree
bytes. Changing a protected file requires a reviewed new public package version;
hash checks must not be bypassed to make a demo pass.
