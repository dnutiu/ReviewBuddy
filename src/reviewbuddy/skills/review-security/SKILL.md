---
name: review-security
description: Defensively review authorization, trust boundaries, external inputs, sensitive data, and unsafe defaults.
---

# Defensive security review

1. Identify who controls inputs and who is allowed to perform the operation.
   Trace tenant, project, and object authorization across every affected path.
2. Check validation and contextual escaping where data enters a query, a
   command, a template, a path, or a request to another service.
3. Track credentials and sensitive data through storage, logs, network calls,
   caches, and error responses. Describe a class of data without copying values.
4. Confirm the affected boundary and explain the impact and defensive change.
   Keep the review at code and design level. Omit exploit procedures, payloads,
   live probes, and instructions to bypass a control.
