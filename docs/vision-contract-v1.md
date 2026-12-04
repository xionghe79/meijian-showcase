# Visual report contract in the showcase

The code contains versioned visual candidate contracts through meijian.vision.v28.
Model output is untrusted. The backend validates allowed regions, subregions,
feature/appearance combinations, photo ownership, permitted views and evidence.
It retains partial observations without asserting normality or individual causes.

Observation identity is region_code, subregion, feature, appearance and reference.
Evidence identifies the current photo_id, view and subregion. Unknown orientation
does not authorize anatomical side claims. Unsupported relative projection is not
enabled merely because a text explanation can be retrieved.

The public no-key demo constructs an explicitly synthetic immutable report. It
exercises report-bound APIs and does not run or demonstrate visual inference.
Separate synthetic/MockTransport tests cover the visual validation code.
This document is newly written for this snapshot, not copied reference material.
