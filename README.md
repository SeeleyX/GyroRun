

## Units

`units: <code>` names the convention a scan's values are written in (see
`architecture.md`). **Changed:** if it names the base input's own code (`units:
gs2` on a GS2 template) it means that file's own convention, so `beta` etc. are
written unchanged even where `r_geo != rmaj` or the n/T reference is not the
electron. Any other code name is pyro's standard convention for it.

