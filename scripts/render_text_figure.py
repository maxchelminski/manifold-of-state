"""Render the actual public text geometry as a documentation figure (offline)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "public/data/text-atlas.json").read_text(encoding="utf-8"))
background, foreground, muted = "#10191c", "#e5e9df", "#a0b3ad"
palette = {"CHN": "#e7b685", "IND": "#97b5df", "RWA": "#a7ceb8", "UKR": "#ccabd5"}
names = {c["id"]: c["name"] for c in data["countries"]}
extent = data["global_scale_extent"] * 1.25
fig = plt.figure(figsize=(12, 6.4), facecolor=background)
for index, channel in enumerate(["news", "official"], 1):
    axis = fig.add_subplot(1, 2, index, projection="3d", facecolor=background)
    axis.view_init(elev=20, azim=-52)
    axis.set_box_aspect((1, 1, 1))
    for dimension in [axis.xaxis, axis.yaxis, axis.zaxis]:
        dimension.set_pane_color((0.08, 0.13, 0.14, 0.25))
        dimension.line.set_color("#486159")
        dimension._axinfo["grid"]["color"] = (0.3, 0.4, 0.37, 0.3)
    for label, setter in [("PC1", axis.set_xlabel), ("PC2", axis.set_ylabel), ("PC3", axis.set_zlabel)]:
        setter(label, color=muted, labelpad=7, fontsize=9)
    axis.tick_params(colors=muted, labelsize=7)
    axis.set(xlim=(-extent, extent), ylim=(-extent, extent), zlim=(-extent, extent))
    for row in data["channels"][channel]["observations"]:
        x, y, z = row["positions"]["pca"]
        axis.scatter(x, y, z, s=110, color=palette[row["country"]], edgecolors=foreground, linewidths=0.8, depthshade=False)
        axis.text(x + extent * 0.04, y + extent * 0.04, z + extent * 0.08,
                  names[row["country"]], color=foreground, fontsize=9)
    count = sum(row["documents"] for row in data["channels"][channel]["observations"])
    label = "NEWS" if channel == "news" else "OFFICIAL TEXTS"
    axis.set_title(f"{label} · {count} EXCERPTS", color=muted, fontsize=11, loc="left", pad=6)
fig.text(0.06, 0.94, "Selected texts in semantic space", color=foreground, fontsize=22)
fig.text(0.06, 0.89, f"{data['meta']['year']} pilot · {data['meta']['dimensions']:,} embedding dimensions · shared PCA axes", color=muted, fontsize=11)
variance = sum(data["meta"]["projection"]["explained_variance"])
fig.text(0.06, 0.075, f"Three axes retain {variance:.1%} of document-reference variance. Equal axis limits and camera in both panels.", color=muted, fontsize=9)
fig.text(0.06, 0.04, "Bubbles summarize selected source texts; they are not validated national traits. News and official channels remain separate.", color=muted, fontsize=9)
fig.subplots_adjust(left=0.04, right=0.97, top=0.8, bottom=0.16, wspace=0.08)
output = ROOT / "docs/images/text-space.png"
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=180, facecolor=background)
plt.close(fig)
print("Wrote docs/images/text-space.png from the actual public geometry.")
