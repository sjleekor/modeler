"""P6′ correction block 1 — record-only control baskets (b), (b′), (c) inside the "worth buying" set U*.

Spec: ``my/milestones/kr/modeling/plan/20261102_p6prime_prereg/02_bundle_record.md``
"정정 블록 1" (2026-11-12). Record only: nothing here enters a P6′ judgement, stop proposal or
operating-candidate decision. Calculation code is *not* frozen (the definitions in the block are).

Nothing in ``_03_kr_next`` / ``_04_kr_next_p6prime`` is modified; the G basket, turnover, cost and
holding-return functions are imported from ``_03_kr_next.evaluate``, the ledger reader from
``_03_kr_next.shadow``, and conditions ①-③ come from ``modeler.serving.screen.screen_kr`` (branch
``briefing-screen``) through a thin wrapper.

Modules: :mod:`.exclusions` (①-⑤), :mod:`.baskets` (U*, b, b′, c), :mod:`.evaluate` (points),
:mod:`.inputs` (loaders), :mod:`.manifest`, :mod:`.run` (orchestration and CLI).
"""
