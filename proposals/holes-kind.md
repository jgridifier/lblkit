# holes: register the `coverage_hole` kind

**What.** Add one entry to `KINDS` in `lblkit/schema.py`:

```diff
     # label-free calibration (lblkit.calib): P(link is wrong), label right / unsure / likely wrong
     "calib": {"link_verdict"},
+    # coverage holes (lblkit.holes): a region of neighbouring source clauses that all lack a
+    # convincing counterpart, with its ring (covered neighbours) and shore (where it would sit)
+    "holes": {"coverage_hole"},
 }
```

**Why.** `HolesResult.to_result()` returns `Result(tool="holes", ...)` with one `coverage_hole`
finding per hole at q <= alpha (label `likely_gap_region`). Without the entry `validate` warns
on an unknown kind. Nothing else in the shared files changes.
