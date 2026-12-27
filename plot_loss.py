import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("runs/w2_char/log.csv")
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(df["iter"], df["train_loss"], label="train loss")
ax.plot(df["iter"], df["val_loss"], label="val loss")
ax.axhline(2.0, ls="--", c="gray", label="target val loss 2.0")
ax.set_xlabel("iteration")
ax.set_ylabel("cross-entropy loss (nats)")
ax2 = ax.twinx()
ax2.plot(df["iter"], df["lr"], c="tab:green", alpha=0.5, label="learning rate")
ax2.set_ylabel("learning rate")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right")
ax.set_title("Week 2: char-level Shakespeare (4 layers, 4 heads, 128-dim)")
plt.tight_layout()
plt.savefig("report/figures/w2_loss.png", dpi=150)
print("saved")