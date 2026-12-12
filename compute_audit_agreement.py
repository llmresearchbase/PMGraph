#!/usr/bin/env python3
"""
Run AFTER audit_sample_manufacturer_image_AB.csv has been filled in (via the
xlsx workflow). Computes:
  1. Per-bucket lenient-pass rate over the FULL 200-item sample, using each
     item's assigned annotator (A for assigned_to in {A_only, both}, B for
     assigned_to == B_only) -- a single combined judgment per item, not just
     "Annotator A's answers" (A no longer covers all 200 under the balanced
     split).
  2. Inter-annotator agreement on the assigned_to == "both" subset (40
     items, both A and B independently annotated): simple percent agreement
     + Cohen's kappa for q1, q2, and the derived pass_lenient indicator.
Does NOT compute a population-weighted overall pass rate -- that needs the
true per-bucket share of the full 4,484-manufacturer / 28,986-image
population, which hasn't been tabulated yet (`[TODO]`, flagged in
QUALITY_AUDIT_PROTOCOL.md's reporting-format section); add it before citing
one single "overall" pass-rate number in the paper.
"""
import csv

IN = "audit_sample_manufacturer_image_AB.csv"


def yn(v):
    v = (v or "").strip().lower()
    if v in ("y", "yes", "1", "true"):
        return True
    if v in ("n", "no", "0", "false"):
        return False
    return None  # blank / not yet filled in / n/a


def combined_answer(r, field):
    """Each item has exactly one designated annotator for non-'both' rows;
    for 'both' rows, use A's answer as the canonical single judgment (the
    second annotator's answer on those rows is for agreement only, not a
    second vote to reconcile)."""
    tag = r["assigned_to"]
    prefix = "B" if tag == "B_only" else "A"
    return yn(r[f"{prefix}_{field}"])


def main():
    rows = list(csv.DictReader(open(IN, encoding="utf-8")))

    print("=== Per-bucket lenient-pass rate (combined: each item's assigned annotator) ===")
    by_bucket = {}
    for r in rows:
        by_bucket.setdefault(r["bucket"], []).append(r)
    any_filled = False
    for bucket, rs in sorted(by_bucket.items()):
        q1 = [combined_answer(r, "q1_wellposed") for r in rs]
        q2 = [combined_answer(r, "q2_correct") for r in rs]
        n_total = len(rs)
        n_well_posed = sum(1 for v in q1 if v is True)
        n_pass = sum(1 for a, b in zip(q1, q2) if a is True and b is True)
        if n_well_posed == 0:
            print(f"  {bucket:<12} n={n_total}  -- not yet annotated")
            continue
        any_filled = True
        print(f"  {bucket:<12} n={n_total}  well-posed={n_well_posed}  "
              f"lenient_pass_rate={n_pass/n_well_posed:.4f}")
    if not any_filled:
        print("  (no rows filled in yet -- nothing to report)")

    print("\n=== Inter-annotator agreement, 'both' subset (assigned_to == both) ===")
    both_rows = [r for r in rows if r["assigned_to"] == "both"]
    print(f"'both' subset n={len(both_rows)}")

    for field_a, field_b, label in [
        ("A_q1_wellposed", "B_q1_wellposed", "q1_wellposed"),
        ("A_q2_correct", "B_q2_correct", "q2_correct"),
    ]:
        pairs = [(yn(r[field_a]), yn(r[field_b])) for r in both_rows]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        if not pairs:
            print(f"  {label}: not yet annotated by both A and B")
            continue
        n = len(pairs)
        n_agree = sum(1 for a, b in pairs if a == b)
        simple_agreement = n_agree / n
        p_a_yes = sum(1 for a, _ in pairs if a) / n
        p_b_yes = sum(1 for _, b in pairs if b) / n
        p_e = p_a_yes * p_b_yes + (1 - p_a_yes) * (1 - p_b_yes)
        kappa = (simple_agreement - p_e) / (1 - p_e) if p_e < 1 else float("nan")
        print(f"  {label}: n={n}  simple_agreement={simple_agreement:.4f}  "
              f"Cohen's_kappa={kappa:.4f}")

    def lenient(r, prefix):
        q1v, q2v = yn(r[f"{prefix}_q1_wellposed"]), yn(r[f"{prefix}_q2_correct"])
        if q1v is None or q2v is None:
            return None
        if q1v is False:
            return None  # excluded from pass-rate denominator, not a pass/fail
        return q2v is True

    pairs = [(lenient(r, "A"), lenient(r, "B")) for r in both_rows]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if pairs:
        n = len(pairs)
        n_agree = sum(1 for a, b in pairs if a == b)
        simple_agreement = n_agree / n
        p_a_yes = sum(1 for a, _ in pairs if a) / n
        p_b_yes = sum(1 for _, b in pairs if b) / n
        p_e = p_a_yes * p_b_yes + (1 - p_a_yes) * (1 - p_b_yes)
        kappa = (simple_agreement - p_e) / (1 - p_e) if p_e < 1 else float("nan")
        print(f"  pass_lenient (derived, q1=Yes items only): n={n}  "
              f"simple_agreement={simple_agreement:.4f}  Cohen's_kappa={kappa:.4f}")
    else:
        print("  pass_lenient (derived): not yet computable")

    n_a = sum(1 for r in rows if r["assigned_to"] in ("A_only", "both"))
    n_b = sum(1 for r in rows if r["assigned_to"] in ("B_only", "both"))
    print(f"\n=== Workload check ===\nAnnotator A: {n_a} items   Annotator B: {n_b} items")


if __name__ == "__main__":
    main()
