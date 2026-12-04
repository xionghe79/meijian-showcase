# Three engineering cases for interview discussion

## Candidate schema success is not evidence success

A model can return valid JSON while referring to a photo that does not support
the claimed feature or view. The backend checks graph relationships after parsing,
rejects inconsistent candidates and returns bounded diagnostic codes. Empty output,
unassessable regions and execution failures have different meanings. The tradeoff
is more honest rejection, with visual recall still requiring real-world evaluation.

## A valid knowledge entry can still answer the wrong question

A report contained a concave label while a question explicitly asked about convex.
Matching only the region could return irrelevant knowledge. The question router now
checks explicit appearance vocabulary and clarifies conflicts, negation or comparison
before reading an actual observation. Matching words and generic followups still
work. Finite rules do not provide general natural-language understanding.

An offline keyword/BM25 comparison in the private development project did not justify
runtime adoption: eligible pools contained zero or one item, and text ranking did
not itself resolve question/observation semantic support. Its restricted corpus and
results text are not redistributed here; this is a design lesson, not a reproducible
public benchmark or an accuracy claim.

## Reproducibility includes the bytes being verified

The private project loaded knowledge on its Windows working tree but failed a
committed-LF export: source file hashes had been captured from different line endings.
This snapshot pins text checkout to LF and creates a new original demo release from
those source bytes. Verification checks an index export and Windows-style checkout.
The old packages and original history are not rewritten. Integrity checks stay active,
including a tampering rejection test, rather than being removed for convenience.
