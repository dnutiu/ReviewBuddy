---
name: review-correctness
description: Review behavioral changes, edge cases, concurrency, error handling, and regression coverage.
---

# Correctness review

1. Establish the behavior at base and head. Trace changed functions through
   callers and tests when the patch omits their contracts.
2. Walk normal and failure paths. Check empty or missing data, boundaries,
   ordering, cancellation, and partial success. If state changes can be retried
   or run concurrently, check atomicity, idempotency, and cleanup.
3. Check changed assertions and fixtures against public behavior. Raise a test
   gap only when it leaves a specific, consequential regression unguarded.
4. Explain the input or state that reaches the changed path and its observable
   consequence. Anchor the issue where the author can fix it.
