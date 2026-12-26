"""Post-evaluation diagnostic contrasts. Report as exploratory and unadjusted."""

from benchmark_new import OUT, stats, pd


def main():
    p = pd.read_csv(OUT / "performance.csv")
    m = p.pivot(index="project", columns="model", values="hits")
    s = p.pivot(index="project", columns="model", values="shortfall")
    r = pd.read_csv(OUT / "project_risk.csv").pivot(
        index="project", columns="model", values="brier"
    )
    rows = dict(
        reduced_minus_product=r.simplified - r.marginal,
        pooled_minus_product=r.pooled - r.marginal,
        primary_minus_product=r.multirank - r.marginal,
        matched_minus_ridge=m.same_count - m.ridge,
        matched_minus_unguarded=m.same_count - m.unrestricted,
        matched_minus_guarded=m.same_count - m.guarded,
        matched_minus_primary=m.same_count - m.multirank,
        shortfall_fixed_minus_matched=s.constant - s.same_count,
        ten_learned_minus_fixed=m.learned_ten - m.fixed_ten,
    )
    df = pd.DataFrame([dict(contrast=k, **stats(v)) for k, v in rows.items()])
    df.to_csv(OUT / "exploratory.csv", index=False, float_format="%.12g")
    print(
        df[["contrast", "mean", "lower", "upper", "positive", "negative", "two_sided"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
