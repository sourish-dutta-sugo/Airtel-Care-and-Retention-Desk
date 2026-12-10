import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def chart_city_bar(tickets):
    cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(cities)]
    means = [closed.loc[closed["city"] == city, "resolution_hours"].mean() for city in cities]
    fig, ax = plt.subplots()
    ax.bar(cities, means)
    ax.set_ylim(bottom=0)
    ax.set_title("Mean resolution hours: %.2f city average" % np.mean(means))
    ax.set_ylabel("Resolution hours")
    return fig


def chart_resolution_hist(tickets):
    values = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots()
    ax.hist(values, bins=20)
    ax.set_title("Resolution hours: median %.1f" % values.median())
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include=["number"]).corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(numeric, aspect="auto")
    ax.set_xticks(range(len(numeric.columns)))
    ax.set_xticklabels(numeric.columns, rotation=90)
    ax.set_yticks(range(len(numeric.columns)))
    ax.set_yticklabels(numeric.columns)
    ax.set_title("Feature correlation: %d variables" % len(numeric.columns))
    fig.colorbar(image, ax=ax)
    return fig