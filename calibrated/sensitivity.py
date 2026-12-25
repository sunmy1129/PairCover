"""Post hoc fixed-grid sensitivity. The primary budget remains 100 hundredths."""

from inference import inputs, uniform, OUT, pd
from paircover.risk import select


def curve(d, e):
    groups = e.groupby(["project", "draw"])
    rows = []
    for budget in [0, 25, 50, 75, 100]:
        for draw in d.itertuples():
            key = (draw.project, draw.draw)
            a = groups.get_group(key) if key in groups.groups else e.iloc[:0]
            prob = a[["selected_loss", "selected_tie", "selected_gain"]].values
            ids = select(prob, budget=budget)
            changes = a.change.values
            n = len(a)
            k = len(ids)
            gains = (changes > 0).sum()
            losses = (changes < 0).sum()
            loss, decline = uniform(n, k, gains, losses)
            delta = changes[ids].sum()
            if budget == 100:
                assert delta == draw.revised - draw.ridge and k == draw.retained
            rows.append(
                dict(
                    project=draw.project,
                    budget=budget / 100,
                    k=k,
                    hits=draw.ridge + delta,
                    shortfall=max(0, -delta),
                    decline=delta < 0,
                    uniform_hits=draw.ridge + (k * changes.mean() if n else 0.0),
                    uniform_shortfall=loss,
                    uniform_decline=decline,
                )
            )
    u = (
        pd.DataFrame(rows)
        .groupby(["project", "budget"], as_index=False)
        .mean(numeric_only=True)
    )
    m = (
        u.drop(columns="project")
        .groupby("budget", as_index=False)
        .mean()
        .assign(project="Mean")
    )
    return pd.concat([u, m], ignore_index=True)


if __name__ == "__main__":
    a = curve(*inputs()[:2])
    a.to_csv(OUT / "sensitivity.csv", index=False, float_format="%.12g")
    print(a.tail().to_string(index=False))
