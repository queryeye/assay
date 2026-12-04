---
name: False positive or missed detection
about: A finding that should not have been raised, or a difference Assay did not report
labels: detection
---

**Which one**

- [ ] False positive (a finding was raised for something ordinary)
- [ ] Missed detection (a difference was not reported)

**Finding**

Reason code and level from the report (for example `warning` / the `kind` field), or what you expected to see.

**Command line**

```
assay ...
```

**Files**

Format, where the derived model and the base model are published, and the commit if you know it.
Please do not attach model files, and do not state that a published model is malicious; describe what differs.

If describing a missed detection would give others a working way to get a harmful file past the checks,
do not post it here. Use private vulnerability reporting instead (see SECURITY.md).

**Assay version** (`assay --version`):
