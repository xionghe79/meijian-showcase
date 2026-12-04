# Public showcase implementation plan

Goal: Produce a local public-ready demonstration snapshot without changing the original repository or publishing anything.
Architecture: Keep the existing React/FastAPI code and deterministic report gates. Replace restricted knowledge and internal documents with original, explicitly synthetic demonstration material. Preserve source bytes with LF attributes and verify package hashes against Git-index bytes.

- [x] Copy only approved project code/configuration and synthetic tests from source commit 9f781f6. Never copy .git, .env, photos, original Word, private drafts or frozen derived retrieval data.
- [x] Add failing tests for public package loading, byte stability, offline demo lifecycle and privacy boundaries; observe failures.
- [x] Build a small original public demo package, public-use notices, concise docs and a no-key demo entry reusing report/QA/background/evidence services.
- [x] Run relevant tests and browser checks, validate a fresh exported snapshot and scan the final candidate tree. Preserve original source status and history. Do not commit, push or create a remote.

Ruling: The user selected the independent snapshot approach in the approved audit. Use a separate showcase directory; do not create a linked worktree or copy original history.
Ruling: Copyright remains reserved for project code and new demo content. Do not choose MIT or another redistribution license on the user's behalf; explain public-display scope and separate dependency licenses.
Ruling: Public demo knowledge is new synthetic workflow text, not a repackaging or approval of the restricted 72 explanations. Demo results are preconstructed, not visual inference. The original private application and knowledge remain unchanged.
Ruling: Support Windows local use first. No CI/CD, cloud service, account system, database or external model call is required for this showcase.
