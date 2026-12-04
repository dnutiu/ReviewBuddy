---
name: review-compatibility
description: Review schema and data migrations, public APIs, configuration, and mixed-version deployments.
---

# Compatibility review

1. Follow existing data and callers through the new code. Check omitted fields,
   defaults, old serialized formats, and established error or return contracts.
2. For migrations, check how existing rows are backfilled and what happens
   during staggered rollout, rollback, or restart after partial completion.
3. For changed configuration or public interfaces, compare the documented
   defaults and the actual production entry point.
4. Report a concrete affected data shape, caller, or deployment sequence.
   Suggest a compatible transition where applicable.
