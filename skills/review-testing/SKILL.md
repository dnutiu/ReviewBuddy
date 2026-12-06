---
name: review-testing
description: Review unit and integration test coverage for new or changed functionality, edge cases, and regressions.
---

# Test coverage review

1. Identify every behavioral change, new branch, bug fix, or public contract
   added in the diff. Inspect the repository's existing unit and integration
   test suites to see how similar functionality is tested.
2. Check whether the new or modified behavior is exercised by automated unit or
   integration tests. Pay particular attention to failure paths, boundary
   conditions, state transitions, and regressions introduced by fixes.
3. Verify that new or updated tests actually assert observable outcomes rather
   than mirroring implementation details, mocking away the unit under test, or
   leaving assertions weak enough to pass when the behavior breaks.
4. Flag missing or inadequate test coverage when an untested behavior could
   silently regress. Name the uncovered scenario, suggest whether a unit or
   integration test fits best, and point to the closest existing test module.
