---
name: review-structure
description: Review code organization, modularity, separation of concerns, and architectural boundaries to prevent spaghetti code.
---

# Code structure review

1. Check how the change fits the repository's existing architecture and module
   boundaries. Flag misplaced responsibilities such as business rules mixed into
   transport handlers, raw persistence queries leaking into domain logic, or
   circular and reversed layer dependencies.
2. Look for oversized, tangled functions or classes that combine unrelated
   concerns, deeply nested control flow, hidden global state, or duplicated
   logic that is likely to drift across call sites.
3. Check that public interfaces, helpers, and data models have clear single
   responsibilities and explicit dependencies rather than long parameter lists,
   flag-driven branching, or tight coupling to internal details of other modules.
4. Report only structural problems introduced or worsened by the change that
   meaningfully hurt maintainability or testability. Propose the smallest
   practical extraction, boundary, or reorganization that resolves the issue.
