#!/usr/bin/env python3
"""
STAGE 1 - Synthetic chart + QA generator for the ChartQA dataset.

Generates N charts with matplotlib using randomized styling and realistic
topics. For every chart, the QA pairs are COMPUTED FROM THE UNDERLYING DATA
ARRAYS, never read from the rendered image, so answers are correct by
construction.

Usage:
    python generate_synthetic.py --count 10 --outdir ~/workspace/chartqa_dataset
    python generate_synthetic.py --count 2000 --outdir ~/workspace/chartqa_dataset

Outputs:
    <outdir>/images/synthetic_XXXX.png
    <outdir>/metadata.jsonl   (one row per question, schema from the dataset spec)
"""

import argparse
import json
import math
import os
import random

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_SEED = 20261022
DATASET_TAG = "v2"

# ---------------------------------------------------------------------------
# Topics
# ---------------------------------------------------------------------------
TOPICS = [
    {"key": "population", "short": "population", "ylabel": "Population (millions)",
     "cat_kind": "city", "decimals": 1, "vmin": 0.5, "vmax": 12.0,
     "cats": ["Tokyo", "Delhi", "Shanghai", "Sao Paulo", "Cairo", "Mexico City",
              "Beijing", "Mumbai", "Osaka", "Dhaka", "Karachi", "Lagos",
              "Istanbul", "Buenos Aires", "Manila"],
     "titles": ["Population of Major Cities", "City Populations",
                "Urban Population by City", "Population Across Major Cities"]},
    {"key": "sales", "short": "revenue", "ylabel": "Revenue ($M)",
     "cat_kind": "product", "decimals": 1, "vmin": 5.0, "vmax": 120.0,
     "cats": ["Electronics", "Clothing", "Furniture", "Groceries", "Books",
              "Toys", "Sports Gear", "Beauty", "Automotive", "Pharmacy",
              "Jewelry", "Footwear"],
     "titles": ["Revenue by Product Category", "Product Category Revenue",
                "Sales Revenue by Category", "Annual Revenue by Product"]},
    {"key": "temperature", "short": "temperature", "ylabel": "Avg Temperature (C)",
     "cat_kind": "city", "decimals": 1, "vmin": -5.0, "vmax": 38.0,
     "cats": ["Oslo", "Cairo", "Mumbai", "Toronto", "Sydney", "Moscow",
              "Nairobi", "Lima", "Beijing", "Reykjavik", "Dubai", "Berlin"],
     "titles": ["Average Temperature by City", "City Temperature Comparison",
                "Mean Annual Temperature by City"]},
    {"key": "exam", "short": "score", "ylabel": "Score (out of 100)",
     "cat_kind": "subject", "decimals": 0, "vmin": 40, "vmax": 98,
     "cats": ["Math", "Physics", "Chemistry", "Biology", "English", "History",
              "Geography", "Computer Science", "Economics", "Statistics"],
     "titles": ["Average Exam Scores by Subject", "Subject-wise Exam Scores",
                "Mean Scores Across Subjects"]},
    {"key": "rainfall", "short": "rainfall", "ylabel": "Annual Rainfall (mm)",
     "cat_kind": "city", "decimals": 0, "vmin": 50, "vmax": 900,
     "cats": ["London", "Mumbai", "Cairo", "Singapore", "Seattle", "Lagos",
              "Sydney", "Tokyo", "Lima", "Karachi", "Oslo", "Bangkok"],
     "titles": ["Annual Rainfall by City", "Rainfall Comparison Across Cities",
                "Yearly Rainfall by City"]},
    {"key": "unemployment", "short": "unemployment rate",
     "ylabel": "Unemployment Rate (%)", "cat_kind": "country",
     "decimals": 1, "vmin": 2.0, "vmax": 15.0,
     "cats": ["Germany", "Spain", "Greece", "Poland", "France", "Italy",
              "Sweden", "Portugal", "Netherlands", "Austria", "Belgium",
              "Ireland"],
     "titles": ["Unemployment Rate by Country", "Country-wise Unemployment Rates",
                "Unemployment Comparison Across Countries"]},
    {"key": "electricity", "short": "electricity use",
     "ylabel": "Electricity Use (GWh)", "cat_kind": "sector",
     "decimals": 0, "vmin": 200, "vmax": 5000,
     "cats": ["Residential", "Industrial", "Commercial", "Agriculture",
              "Transport", "Public Services", "Healthcare", "Education"],
     "titles": ["Electricity Consumption by Sector", "Sector-wise Electricity Use",
                "Power Consumption Across Sectors"]},
    {"key": "internet", "short": "internet users",
     "ylabel": "Internet Users (millions)", "cat_kind": "country",
     "decimals": 1, "vmin": 10.0, "vmax": 350.0,
     "cats": ["USA", "India", "China", "Brazil", "Indonesia", "Pakistan",
              "Nigeria", "Bangladesh", "Russia", "Mexico", "Japan", "Germany"],
     "titles": ["Internet Users by Country", "Country-wise Internet Users",
                "Internet Users Across Countries"]},
]

TOPICS += [
    {"key": "tourism", "short": "tourist arrivals", "ylabel": "Tourist Arrivals (millions)",
     "cat_kind": "country", "decimals": 1, "vmin": 1.0, "vmax": 90.0,
     "cats": ["France", "Spain", "United States", "Thailand", "Italy", "Turkey",
              "United Kingdom", "Germany", "Mexico", "Austria", "Greece", "Malaysia"],
     "titles": ["International Tourist Arrivals by Country", "Tourism Arrivals by Destination",
                "Visitor Numbers Across Countries"]},
    {"key": "co2", "short": "CO2 emissions", "ylabel": "CO2 Emissions (million tonnes)",
     "cat_kind": "country", "decimals": 0, "vmin": 15, "vmax": 1100,
     "cats": ["China", "United States", "India", "Russia", "Japan", "Germany",
              "Iran", "South Korea", "Indonesia", "Saudi Arabia", "Canada", "Brazil"],
     "titles": ["Annual CO2 Emissions by Country", "Carbon Emissions Across Countries",
                "Country-wise CO2 Emissions"]},
    {"key": "smartphones", "short": "smartphone shipments", "ylabel": "Shipments (million units)",
     "cat_kind": "brand", "decimals": 1, "vmin": 8.0, "vmax": 240.0,
     "cats": ["Samsung", "Apple", "Xiaomi", "Oppo", "Vivo", "Transsion",
              "Honor", "Motorola", "Realme", "Huawei", "Google Pixel", "OnePlus"],
     "titles": ["Smartphone Shipments by Brand", "Brand-wise Phone Shipments",
                "Global Smartphone Shipments"]},
    {"key": "hospital", "short": "hospital beds", "ylabel": "Hospital Beds (per 10,000 people)",
     "cat_kind": "country", "decimals": 1, "vmin": 5.0, "vmax": 130.0,
     "cats": ["Japan", "South Korea", "Germany", "Russia", "France", "Italy",
              "United States", "Brazil", "India", "Pakistan", "Nigeria", "Egypt"],
     "titles": ["Hospital Beds per 10,000 People by Country", "Hospital Capacity by Country",
                "Beds per Capita Across Countries"]},
    {"key": "wheat", "short": "wheat production", "ylabel": "Wheat Production (million tonnes)",
     "cat_kind": "country", "decimals": 1, "vmin": 3.0, "vmax": 135.0,
     "cats": ["China", "India", "Russia", "United States", "France", "Canada",
              "Pakistan", "Ukraine", "Germany", "Turkey", "United Kingdom", "Australia"],
     "titles": ["Wheat Production by Country", "Country-wise Wheat Output",
                "Annual Wheat Production"]},
    {"key": "library", "short": "books borrowed", "ylabel": "Books Borrowed (thousands)",
     "cat_kind": "library branch", "decimals": 0, "vmin": 20, "vmax": 480,
     "cats": ["Central Library", "North Branch", "Riverside Branch", "University Branch",
              "Old Town Branch", "Hillcrest Branch", "Lakeside Branch", "Market Street Branch"],
     "titles": ["Books Borrowed by Library Branch", "Library Loans by Branch",
                "Borrowing Across Library Branches"]},
]

SCATTER_TOPICS = [
    {"xlabel": "Study Hours per Week", "xshort": "study hours",
     "yshort": "exam score", "ylabel": "Exam Score (out of 100)",
     "xmin": 2, "xmax": 20, "ymin": 40, "ymax": 98, "ydec": 0,
     "title": "Study Hours vs Exam Score"},
    {"xlabel": "Years of Experience", "xshort": "experience",
     "yshort": "salary", "ylabel": "Monthly Salary ($K)",
     "xmin": 0, "xmax": 30, "ymin": 2, "ymax": 25, "ydec": 1,
     "title": "Experience vs Salary"},
    {"xlabel": "Daily Screen Time (hours)", "xshort": "screen time",
     "yshort": "sleep", "ylabel": "Sleep (hours)",
     "xmin": 1, "xmax": 12, "ymin": 4, "ymax": 10, "ydec": 1,
     "title": "Screen Time vs Sleep"},
    {"xlabel": "Avg Temperature (C)", "xshort": "temperature",
     "yshort": "ice cream sales", "ylabel": "Ice Cream Sales ($K)",
     "xmin": -2, "xmax": 35, "ymin": 5, "ymax": 90, "ydec": 1,
     "title": "Temperature vs Ice Cream Sales"},
    {"xlabel": "Advertising Spend ($K)", "xshort": "advertising spend",
     "yshort": "revenue", "ylabel": "Revenue ($K)",
     "xmin": 10, "xmax": 200, "ymin": 50, "ymax": 900, "ydec": 0,
     "title": "Advertising Spend vs Revenue"},
    {"xlabel": "Rainfall (mm)", "xshort": "rainfall",
     "yshort": "crop yield", "ylabel": "Crop Yield (tons/ha)",
     "xmin": 200, "xmax": 1200, "ymin": 1, "ymax": 9, "ydec": 1,
     "title": "Rainfall vs Crop Yield"},
]

SERIES_PAIRS = [
    (["2022", "2023"], "Year"),
    (["2023", "2024"], "Year"),
    (["Urban", "Rural"], "Area"),
    (["Online", "In-Store"], "Channel"),
    (["2021", "2022", "2023"], "Year"),
    (["Q1", "Q2", "Q3"], "Quarter"),
    (["North", "South", "East"], "Region"),
]

# ---------------------------------------------------------------------------
# Question phrasings (at least 3 per question type)
# ---------------------------------------------------------------------------
LOOKUP_T = [
    "What is the value for {cat}?",
    "How much is the {short} of {cat}?",
    "What is the {short} of {cat}?",
    "Report the {short} for {cat}.",
    "What {short} is recorded for {cat}?",
    "Give the {short} for {cat}.",
    "For {cat}, what is the {short}?",
    "What value does the chart show for {cat}?",
    "How high is the {short} for {cat}?",
    "State the {short} of {cat}.",
]
MAX_T = [
    "Which {cat_kind} has the highest {short}?",
    "Name the {cat_kind} with the maximum {short}.",
    "Identify the {cat_kind} with the greatest {short}.",
    "Which {cat_kind} tops the chart for {short}?",
    "Which {cat_kind} shows the largest {short}?",
    "Among all entries, which {cat_kind} has the most {short}?",
    "What is the {cat_kind} with the highest {short}?",
]
MIN_T = [
    "Which {cat_kind} has the lowest {short}?",
    "Name the {cat_kind} with the minimum {short}.",
    "Identify the {cat_kind} with the smallest {short}.",
    "Which {cat_kind} is at the bottom for {short}?",
    "Which {cat_kind} shows the smallest {short}?",
    "Among all entries, which {cat_kind} has the least {short}?",
    "What is the {cat_kind} with the lowest {short}?",
]
COMPARISON_T = [
    "Is {a} higher than {b}?",
    "Is the {short} of {a} greater than that of {b}?",
    "Does {a} have a higher {short} than {b}?",
    "Is {b} lower than {a}?",
    "True or false: {a} exceeds {b} in {short}. Answer Yes or No.",
    "Comparing {a} and {b}, is {a} the larger one?",
    "Does {b} have less {short} than {a}?",
    "Is {a}'s {short} above {b}'s?",
]
ARITHMETIC_T = [
    "What is the difference between {a} and {b}?",
    "What is {a}'s {short} minus {b}'s {short}?",
    "Calculate the difference in {short} between {a} and {b}.",
    "How far apart are {a} and {b} in {short}?",
    "Subtract {b}'s {short} from {a}'s {short}. What do you get?",
    "What is the gap in {short} between {a} and {b}?",
    "By how much do {a} and {b} differ in {short}?",
]
ARITHMETIC_ORDERED_T = "How much higher is {a} than {b}?"
ARITHMETIC_ORDERED_T_SWAP = "How much higher is {b} than {a}?"
TREND_T = [
    "Does the value increase or decrease over time?",
    "Is the overall trend increasing or decreasing?",
    "Over time, does the {short} go up or down?",
    "Is the {short} trending upward or downward?",
    "Looking at the whole period, is the {short} rising or falling?",
    "What is the general direction of the {short} over time, increase or decrease?",
    "From the first year to the last, does the {short} rise or fall overall?",
]
PIE_LOOKUP_T = [
    "What is the share of {cat}?",
    "What percentage does {cat} account for?",
    "How large is {cat}'s share?",
    "What percent of the total belongs to {cat}?",
    "Give the percentage share of {cat}.",
    "How much of the whole does {cat} represent, in percent?",
]
S_LOOKUP_T = [
    "What is the {yshort} of point {p}?",
    "How much {yshort} does point {p} have?",
    "Report the {yshort} for point {p}.",
]
S_MAX_T = [
    "Which point has the highest {yshort}?",
    "Name the point with the maximum {yshort}.",
    "Identify the point with the greatest {yshort}.",
]
S_MIN_T = [
    "Which point has the lowest {yshort}?",
    "Name the point with the minimum {yshort}.",
    "Identify the point with the smallest {yshort}.",
]
S_COMP_T = [
    "Is point {a}'s {yshort} higher than point {b}'s?",
    "Does point {a} have a higher {yshort} than point {b}?",
    "Is point {b}'s {yshort} lower than point {a}'s?",
]
S_TREND_T = [
    "As {xshort} increases, does {yshort} increase or decrease?",
    "Do higher {xshort} values correspond to higher or lower {yshort}?",
    "Is the relationship between {xshort} and {yshort} increasing or decreasing?",
]
G_LOOKUP_T = [
    "What is {series}'s {short} for {cat}?",
    "How much {short} does {series} have for {cat}?",
    "Report {series}'s {short} for {cat}.",
]
G_MAX_T = [
    "For {cat}, which series has the highest {short}?",
    "For {cat}, name the series with the maximum {short}.",
    "Which series has the greatest {short} for {cat}?",
]
G_MIN_T = [
    "For {cat}, which series has the lowest {short}?",
    "For {cat}, name the series with the minimum {short}.",
]
G_COMP_T = [
    "Is {s1}'s {short} for {cat} higher than {s2}'s?",
    "Does {s1} have a higher {short} than {s2} for {cat}?",
    "For {cat}, is {s2} lower than {s1}?",
]
G_ARITH_T = [
    "What is the difference between {s1} and {s2} for {cat}?",
    "For {cat}, calculate {s1} minus {s2}.",
    "What is {s1}'s {short} minus {s2}'s {short} for {cat}?",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt(v, dec):
    """Short numeric formatting: 8.40 -> '8.4', 42.0 -> '42'."""
    s = f"{v:.{dec}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def unique_values(pyrng, n, vmin, vmax, dec, tries=2000):
    """Sample n unique rounded values (avoids ambiguous max/min answers).

    V2: 30% of the time the values cluster inside a random sub-window, so
    bars/lines sit close together the way real charts often do."""
    if pyrng.random() < 0.30 and vmax > vmin:
        width = (vmax - vmin) * pyrng.uniform(0.25, 0.5)
        lo = pyrng.uniform(vmin, vmax - width)
        vmin, vmax = lo, lo + width
    vals, seen = [], set()
    for _ in range(tries):
        if len(vals) >= n:
            break
        v = round(pyrng.uniform(vmin, vmax), dec)
        if v in seen:
            continue
        seen.add(v)
        vals.append(v)
    while len(vals) < n:  # practically unreachable; last-resort filler
        vals.append(round(pyrng.uniform(vmin, vmax), dec))
    return vals


def to_percentages(pyrng, n):
    """Integer percentages summing to 100 with no zero shares."""
    while True:
        weights = [pyrng.uniform(1, 10) for _ in range(n)]
        total = sum(weights)
        raw = [w / total * 100.0 for w in weights]
        base = [int(math.floor(x)) for x in raw]
        rem = 100 - sum(base)
        order = sorted(range(n), key=lambda i: raw[i] - base[i], reverse=True)
        for i in order[:rem]:
            base[i] += 1
        if all(p > 0 for p in base):
            return base


def apply_style(pyrng):
    plt.rcdefaults()
    try:
        import matplotlib.style  # noqa
        plt.style.use(pyrng.choice(
            ["default", "ggplot", "bmh", "seaborn-v0_8", "fivethirtyeight",
             "seaborn-v0_8-whitegrid", "seaborn-v0_8-muted",
             "tableau-colorblind10", "classic", "Solarize_Light2"]))
    except Exception:
        plt.style.use("default")
    plt.rcParams["font.family"] = pyrng.choice(
        ["DejaVu Sans", "DejaVu Serif", "STIXGeneral", "DejaVu Sans Mono"])
    plt.rcParams["font.size"] = pyrng.choice([9, 10, 11, 12, 13])
    plt.rcParams["figure.facecolor"] = pyrng.choice(
        ["white", "white", "white", "#fafafa", "#f5f5f0", "#fdf6e3"])


FIGSIZES = [(6, 4), (7, 5), (8, 5), (6.4, 4.8), (9, 5), (7, 6), (10, 5.5), (5.5, 5.5)]
SOURCES = ["Source: National statistics office", "Source: Annual survey data",
           "Source: Company annual report", "Data: World indicators database",
           "Source: Ministry report, latest edition", "Source: Research survey 2024"]


def finish(fig, ax, outpath, pyrng):
    if pyrng.random() < 0.5:
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    if pyrng.random() < 0.30:
        fig.text(0.01, -0.01, pyrng.choice(SOURCES), fontsize=8, color="#555555")
    fig.tight_layout()
    fig.savefig(outpath, dpi=pyrng.choice([90, 100, 100, 120, 150]),
                bbox_inches="tight")
    plt.close(fig)


class QA:
    """Collects (question_type, question, answer); answers computed from data."""

    def __init__(self, pyrng):
        self.pyrng = pyrng
        self.items = []

    def add(self, qtype, templates, answer, **slots):
        t = templates[self.pyrng.randrange(len(templates))]
        self.items.append((qtype, t.format(**slots), str(answer)))

    def add_one(self, qtype, template, answer, **slots):
        self.items.append((qtype, template.format(**slots), str(answer)))


def comparison_qa(qa, a_name, b_name, a_val, b_val, short, templates=COMPARISON_T):
    qa.add("comparison", templates, "Yes" if a_val > b_val else "No",
           a=a_name, b=b_name, short=short)


def arithmetic_qa(qa, a_name, b_name, a_val, b_val, short, dec,
                  templates=ARITHMETIC_T, ordered=ARITHMETIC_ORDERED_T):
    t = list(templates)
    if a_val > b_val:
        t = t + [ordered]
    elif b_val > a_val:
        t = t + [ARITHMETIC_ORDERED_T_SWAP]
    qa.add("arithmetic", t, fmt(abs(a_val - b_val), dec),
           a=a_name, b=b_name, short=short)

# ---------------------------------------------------------------------------
# Chart generators. Each returns (chart_type, title, qa_items).
# ---------------------------------------------------------------------------

def gen_bar(pyrng, nprng, topic, outpath):
    apply_style(pyrng)
    n = pyrng.randint(3, min(12, len(topic["cats"])))
    cats = pyrng.sample(topic["cats"], n)
    vals = unique_values(pyrng, n, topic["vmin"], topic["vmax"], topic["decimals"])
    pairs = list(zip(cats, vals))
    pyrng.shuffle(pairs)
    cats = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]
    dec = topic["decimals"]

    horizontal = pyrng.random() < 0.35
    fig, ax = plt.subplots(figsize=pyrng.choice(FIGSIZES))
    cmap = plt.get_cmap(pyrng.choice(
        ["tab10", "tab20", "Set2", "Set3", "Paired", "viridis", "Accent"]))
    single = pyrng.random() < 0.35
    colors = ([cmap(pyrng.uniform(0.15, 0.85))] * n if single
              else [cmap(i / max(n - 1, 1)) for i in range(n)])
    edge = pyrng.choice(["black", "white", "none"])
    bars = None
    if horizontal:
        bars = ax.barh(cats, vals, color=colors,
                       edgecolor=edge, linewidth=0.5)
        ax.set_xlabel(topic["ylabel"], fontsize=11)
        ax.set_ylabel(topic["cat_kind"].capitalize(), fontsize=11)
        if pyrng.random() < 0.5:
            ax.xaxis.grid(True, alpha=pyrng.choice([0.2, 0.3, 0.5]),
                          linestyle=pyrng.choice(["-", "--", ":"]))
    else:
        bars = ax.bar(cats, vals, color=colors,
                      edgecolor=edge, linewidth=0.5)
        ax.set_xlabel(topic["cat_kind"].capitalize(), fontsize=11)
        ax.set_ylabel(topic["ylabel"], fontsize=11)
        plt.setp(ax.get_xticklabels(),
                 rotation=pyrng.choice([0, 15, 30, 45, 60, 75]),
                 ha="right" if pyrng.random() < 0.6 else "center")
        if pyrng.random() < 0.5:
            ax.yaxis.grid(True, alpha=pyrng.choice([0.2, 0.3, 0.5]),
                          linestyle=pyrng.choice(["-", "--", ":"]))
        # V2: truncated axis sometimes, like real news charts
        if (pyrng.random() < 0.20 and min(vals) > 0
                and topic["vmin"] >= 0):
            ax.set_ylim(min(vals) * 0.75, max(vals) * 1.08)
    # V2: printed value labels on some charts (a very common real style)
    if bars is not None and pyrng.random() < 0.35:
        ax.bar_label(bars, fmt="%.4g", fontsize=9, padding=2)
    title = pyrng.choice(topic["titles"])
    ax.set_title(title, fontsize=pyrng.choice([12, 13, 14, 15, 16]))

    qa = QA(pyrng)
    i = pyrng.randrange(n)
    qa.add("lookup", LOOKUP_T, fmt(vals[i], dec),
           cat=cats[i], short=topic["short"])
    if pyrng.random() < 0.5:
        j = int(np.argmax(vals))
        qa.add("max", MAX_T, cats[j], cat_kind=topic["cat_kind"],
               short=topic["short"])
    else:
        j = int(np.argmin(vals))
        qa.add("min", MIN_T, cats[j], cat_kind=topic["cat_kind"],
               short=topic["short"])
    a, b = pyrng.sample(range(n), 2)
    comparison_qa(qa, cats[a], cats[b], vals[a], vals[b], topic["short"])
    x, y = pyrng.sample(range(n), 2)
    arithmetic_qa(qa, cats[x], cats[y], vals[x], vals[y],
                  topic["short"], dec)

    finish(fig, ax, outpath, pyrng)
    return ("bar", title, qa.items)


def gen_line(pyrng, nprng, topic, outpath):
    apply_style(pyrng)
    n = pyrng.randint(5, 10)
    start_year = pyrng.randint(2000, 2018)
    years = [start_year + i for i in range(n)]
    dec = topic["decimals"]
    vmin, vmax = topic["vmin"], topic["vmax"]

    direction = pyrng.choice(["up", "down"])
    vals = None
    for _ in range(80):
        base = pyrng.uniform(vmin, vmin + 0.4 * (vmax - vmin))
        span = pyrng.uniform(0.25, 0.6) * (vmax - vmin)
        trend = np.linspace(0, span if direction == "up" else -span, n)
        noise = nprng.normal(0, 0.10 * (vmax - vmin), n)
        cand = np.clip(base + trend + noise, vmin, vmax)
        cand = [round(float(v), dec) for v in cand]
        if len(set(cand)) < n:
            continue
        first, second = np.mean(cand[:n // 2]), np.mean(cand[n // 2:])
        if second - first >= 0.04 * (vmax - vmin):
            vals, actual = cand, "up"
            break
        if first - second >= 0.04 * (vmax - vmin):
            vals, actual = cand, "down"
            break
    if vals is None:  # fallback: clean monotonic series
        actual = direction
        span = 0.4 * (vmax - vmin)
        base = vmin + 0.2 * (vmax - vmin)
        trend = np.linspace(0, span if direction == "up" else -span, n)
        vals = [round(float(base + t), dec) for t in trend]

    fig, ax = plt.subplots(figsize=pyrng.choice(FIGSIZES))
    cmap = plt.get_cmap(pyrng.choice(["tab10", "tab20", "Set2", "viridis", "plasma"]))
    color = cmap(pyrng.random())
    ax.plot(years, vals, color=color,
            marker=pyrng.choice(["o", "s", "^", "D", None, None]),
            linestyle=pyrng.choice(["-", "--", "-."]),
            linewidth=pyrng.choice([1.5, 2, 2.5, 3]))
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel(topic["ylabel"], fontsize=11)
    if pyrng.random() < 0.6:
        ax.grid(True, alpha=0.3)
    title = pyrng.choice([
        f"{topic['short'].capitalize()} Over Time",
        f"Yearly {topic['short'].capitalize()}",
        f"{topic['short'].capitalize()} Trend",
        f"{pyrng.choice(topic['titles'])} Over Time",
    ])
    ax.set_title(title, fontsize=pyrng.choice([12, 13, 14, 15, 16]))

    qa = QA(pyrng)
    i = pyrng.randrange(n)
    qa.add("lookup", LOOKUP_T, fmt(vals[i], dec),
           cat=str(years[i]), short=topic["short"])
    if pyrng.random() < 0.5:
        j = int(np.argmax(vals))
        qa.add("max", MAX_T, str(years[j]), cat_kind="year",
               short=topic["short"])
    else:
        j = int(np.argmin(vals))
        qa.add("min", MIN_T, str(years[j]), cat_kind="year",
               short=topic["short"])
    qa.add("trend", TREND_T, "Increase" if actual == "up" else "Decrease",
           short=topic["short"])
    x, y = pyrng.sample(range(n), 2)
    arithmetic_qa(qa, str(years[x]), str(years[y]), vals[x], vals[y],
                  topic["short"], dec)

    finish(fig, ax, outpath, pyrng)
    return ("line", title, qa.items)



LM_TREND_T = [
    "Does {series} increase or decrease over time?",
    "Is {series} trending upward or downward?",
    "Over time, does {series}'s {short} go up or down?",
    "Looking at the whole period, is {series} rising or falling?",
    "What is the general direction of {series}, increase or decrease?",
]


def _make_series(pyrng, nprng, n, vmin, vmax, dec):
    """One noisy series with a weak-but-real trend (v2 rules)."""
    direction = pyrng.choice(["up", "down"])
    for _ in range(80):
        base = pyrng.uniform(vmin, vmin + 0.5 * (vmax - vmin))
        span = pyrng.uniform(0.15, 0.55) * (vmax - vmin)
        trend = np.linspace(0, span if direction == "up" else -span, n)
        noise = nprng.normal(0, 0.10 * (vmax - vmin), n)
        cand = np.clip(base + trend + noise, vmin, vmax)
        cand = [round(float(v), dec) for v in cand]
        if len(set(cand)) < n:
            continue
        first, second = np.mean(cand[:n // 2]), np.mean(cand[n // 2:])
        if second - first >= 0.04 * (vmax - vmin):
            return cand, "up"
        if first - second >= 0.04 * (vmax - vmin):
            return cand, "down"
    span = 0.35 * (vmax - vmin)
    base = vmin + 0.25 * (vmax - vmin)
    trend = np.linspace(0, span if direction == "up" else -span, n)
    return [round(float(base + t), dec) for t in trend], direction


def gen_line_multi(pyrng, nprng, topic, outpath):
    """V2 addition: 2-3 series on one line chart, legend-identified,
    the dominant real-world line-chart form that v1 never taught."""
    apply_style(pyrng)
    series, dim = pyrng.choice(SERIES_PAIRS)
    n = pyrng.randint(5, 10)
    start_year = pyrng.randint(2000, 2018)
    years = [start_year + i for i in range(n)]
    dec = topic["decimals"]
    vmin, vmax = topic["vmin"], topic["vmax"]
    data, dirs = {}, {}
    for sname in series:
        data[sname], dirs[sname] = _make_series(pyrng, nprng, n, vmin, vmax, dec)

    fig, ax = plt.subplots(figsize=pyrng.choice(FIGSIZES))
    cmap = plt.get_cmap(pyrng.choice(["tab10", "tab20", "Set2", "viridis", "plasma"]))
    for k, sname in enumerate(series):
        ax.plot(years, data[sname], color=cmap(k / max(len(series) - 1, 1)),
                marker=pyrng.choice(["o", "s", "^", "D", None, None]),
                linestyle=pyrng.choice(["-", "--", "-."]),
                linewidth=pyrng.choice([1.5, 2, 2.5]),
                label=sname)
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel(topic["ylabel"], fontsize=11)
    if pyrng.random() < 0.6:
        ax.grid(True, alpha=0.3)
    ax.legend(loc=pyrng.choice(["best", "upper left", "upper right",
                                "lower left", "lower right"]), fontsize=9)
    title = (f"{topic['short'].capitalize()} by {dim} Over Time")
    ax.set_title(title, fontsize=pyrng.choice([12, 13, 14, 15, 16]))

    qa = QA(pyrng)
    i = pyrng.randrange(n)
    s_pick = pyrng.choice(series)
    qa.add("lookup", G_LOOKUP_T, fmt(data[s_pick][i], dec),
           series=s_pick, cat=str(years[i]), short=topic["short"])
    s_tr = pyrng.choice(series)
    qa.add("trend", LM_TREND_T, "Increase" if dirs[s_tr] == "up" else "Decrease",
           series=s_tr, short=topic["short"])
    k = pyrng.randrange(n)
    s1, s2 = pyrng.sample(series, 2)
    qa.add("comparison", G_COMP_T, "Yes" if data[s1][k] > data[s2][k] else "No",
           s1=s1, s2=s2, cat=str(years[k]), short=topic["short"])
    t = pyrng.randrange(n)
    qa.add("arithmetic", G_ARITH_T,
           fmt(abs(data[s1][t] - data[s2][t]), dec),
           s1=s1, s2=s2, cat=str(years[t]), short=topic["short"])

    finish(fig, ax, outpath, pyrng)
    return ("line", title, qa.items)


def gen_pie(pyrng, nprng, topic, outpath):
    apply_style(pyrng)
    n = pyrng.randint(3, min(9, len(topic["cats"])))
    cats = pyrng.sample(topic["cats"], n)
    pct = to_percentages(pyrng, n)
    pairs = list(zip(cats, pct))
    pyrng.shuffle(pairs)
    cats = [p[0] for p in pairs]
    pct = [p[1] for p in pairs]

    fig, ax = plt.subplots(figsize=pyrng.choice(FIGSIZES))
    cmap = plt.get_cmap(pyrng.choice(
        ["tab10", "tab20", "Set2", "Set3", "Paired", "Pastel1", "Accent"]))
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]
    show_pct = pyrng.random() < 0.45
    show_labels = pyrng.random() < 0.45
    donut = pyrng.random() < 0.30
    pie_result = ax.pie(
        pct, colors=colors,
        labels=cats if show_labels else None,
        autopct="%1.0f%%" if show_pct else None,
        startangle=pyrng.choice([0, 45, 90, 135, 180]),
        shadow=pyrng.random() < 0.15,
        wedgeprops={"width": 0.45} if donut else None,
        textprops={"fontsize": pyrng.choice([9, 10, 11])})
    wedges = pie_result[0]  # ax.pie returns 2 or 3 values depending on autopct
    # the share must be readable SOMEWHERE: if neither percentages nor
    # labels are printed on the pie, the legend is mandatory
    if (not show_pct and not show_labels) or pyrng.random() < 0.5:
        ax.legend(wedges, [f"{c} ({p}%)" for c, p in zip(cats, pct)] if pyrng.random() < 0.5 else cats,
                  loc=pyrng.choice(["best", "upper left", "upper right",
                                    "lower left", "lower right"]),
                  fontsize=9)
    title = pyrng.choice([
        f"Share of {topic['short']} by {topic['cat_kind']}",
        f"{topic['short'].capitalize()} Distribution",
        f"{topic['short'].capitalize()} Share by {topic['cat_kind'].capitalize()}",
    ])
    ax.set_title(title, fontsize=pyrng.choice([12, 13, 14, 15, 16]))

    qa = QA(pyrng)
    i = pyrng.randrange(n)
    qa.add("lookup", PIE_LOOKUP_T, f"{pct[i]}%", cat=cats[i])
    if pyrng.random() < 0.5:
        j = int(np.argmax(pct))
        qa.add("max", MAX_T, cats[j], cat_kind=topic["cat_kind"],
               short="share")
    else:
        j = int(np.argmin(pct))
        qa.add("min", MIN_T, cats[j], cat_kind=topic["cat_kind"],
               short="share")
    a, b = pyrng.sample(range(n), 2)
    qa.add("comparison", COMPARISON_T, "Yes" if pct[a] > pct[b] else "No",
           a=cats[a], b=cats[b], short="share")
    x, y = pyrng.sample(range(n), 2)
    qa.add("arithmetic", ARITHMETIC_T, f"{abs(pct[x] - pct[y])}%",
           a=cats[x], b=cats[y], short="share")

    finish(fig, ax, outpath, pyrng)
    return ("pie", title, qa.items)


def gen_scatter(pyrng, nprng, st, outpath):
    apply_style(pyrng)
    n = pyrng.randint(6, 14)
    letters = [chr(65 + i) for i in range(n)]
    direction = pyrng.choice(["up", "down"])

    xs = ys = r = None
    for _ in range(120):
        xc = nprng.uniform(st["xmin"], st["xmax"], n)
        slope = ((st["ymax"] - st["ymin"]) / (st["xmax"] - st["xmin"])
                 * pyrng.uniform(0.5, 0.9))
        slope = slope if direction == "up" else -slope
        intercept = (pyrng.uniform(st["ymin"], st["ymax"])
                     - slope * (st["xmin"] + st["xmax"]) / 2)
        noise = nprng.normal(0, 0.08 * (st["ymax"] - st["ymin"]), n)
        yc = intercept + slope * xc + noise
        if np.any(yc < st["ymin"]) or np.any(yc > st["ymax"]):
            continue
        if len(set(np.round(yc, st["ydec"]))) < n:
            continue
        rc = float(np.corrcoef(xc, yc)[0, 1])
        if abs(rc) > 0.45:
            xs, ys, r = xc, yc, rc
            break
    if xs is None:  # fallback: clean linear data
        xs = np.linspace(st["xmin"], st["xmax"], n)
        slope = (st["ymax"] - st["ymin"]) / (st["xmax"] - st["xmin"]) * 0.7
        slope = slope if direction == "up" else -slope
        ys = (st["ymin"] + 0.15 * (st["ymax"] - st["ymin"])
              + slope * (xs - st["xmin"]))
        r = 1.0 if direction == "up" else -1.0
    ys = [round(float(v), st["ydec"]) for v in ys]

    fig, ax = plt.subplots(figsize=pyrng.choice([(6, 4), (7, 5), (6.4, 4.8)]))
    cmap = plt.get_cmap(pyrng.choice(["tab10", "tab20", "Set2", "viridis", "plasma"]))
    ax.scatter(xs, ys, s=pyrng.choice([40, 60, 80]),
               color=cmap(pyrng.random()), edgecolor="black", linewidth=0.6)
    for x, y, L in zip(xs, ys, letters):
        ax.text(x, y, f" {L}", fontsize=8,
                va="bottom", ha="left")
    ax.set_xlabel(st["xlabel"], fontsize=11)
    ax.set_ylabel(st["ylabel"], fontsize=11)
    if pyrng.random() < 0.6:
        ax.grid(True, alpha=0.3)
    ax.set_title(st["title"], fontsize=pyrng.choice([12, 13, 14, 15, 16]))

    qa = QA(pyrng)
    i = pyrng.randrange(n)
    qa.add("lookup", S_LOOKUP_T, fmt(ys[i], st["ydec"]),
           p=letters[i], yshort=st["yshort"])
    if pyrng.random() < 0.5:
        j = int(np.argmax(ys))
        qa.add("max", S_MAX_T, letters[j], yshort=st["yshort"])
    else:
        j = int(np.argmin(ys))
        qa.add("min", S_MIN_T, letters[j], yshort=st["yshort"])
    a, b = pyrng.sample(range(n), 2)
    qa.add("comparison", S_COMP_T, "Yes" if ys[a] > ys[b] else "No",
           a=letters[a], b=letters[b], yshort=st["yshort"])
    qa.add("trend", S_TREND_T, "Increase" if r > 0 else "Decrease",
           xshort=st["xshort"], yshort=st["yshort"])

    finish(fig, ax, outpath, pyrng)
    return ("scatter", st["title"], qa.items)


def gen_grouped(pyrng, nprng, topic, outpath):
    apply_style(pyrng)
    series, dim = pyrng.choice(SERIES_PAIRS)
    m = len(series)
    n = pyrng.randint(3, min(8, len(topic["cats"])))
    cats = pyrng.sample(topic["cats"], n)
    dec = topic["decimals"]
    flat = unique_values(pyrng, n * m, topic["vmin"], topic["vmax"], dec)
    data = {s: flat[k * n:(k + 1) * n] for k, s in enumerate(series)}
    # data[series][cat_index]

    fig, ax = plt.subplots(figsize=pyrng.choice([(6.5, 4), (7, 5), (8, 5)]))
    cmap = plt.get_cmap(pyrng.choice(["tab10", "tab20", "Set2", "Paired", "Accent"]))
    x = np.arange(n)
    width = 0.8 / m
    for k, s in enumerate(series):
        ax.bar(x + (k - (m - 1) / 2) * width, [data[s][i] for i in range(n)],
               width=width, label=s, color=cmap(k / max(m - 1, 1)),
               edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=pyrng.choice([0, 15, 30, 45]), ha="right")
    ax.set_xlabel(topic["cat_kind"].capitalize(), fontsize=11)
    ax.set_ylabel(topic["ylabel"], fontsize=11)
    if pyrng.random() < 0.5:
        ax.yaxis.grid(True, alpha=0.3)
    ax.legend(loc=pyrng.choice(["best", "upper left", "upper right",
                                "lower left", "lower right"]), fontsize=9)
    title = (f"{topic['short'].capitalize()} by "
             f"{topic['cat_kind'].capitalize()} and {dim}")
    ax.set_title(title, fontsize=pyrng.choice([12, 13, 14, 15, 16]))

    qa = QA(pyrng)
    i = pyrng.randrange(n)
    s = pyrng.choice(series)
    qa.add("lookup", G_LOOKUP_T, fmt(data[s][i], dec),
           series=s, cat=cats[i], short=topic["short"])
    j = pyrng.randrange(n)
    if pyrng.random() < 0.5:
        best = max(series, key=lambda s2: data[s2][j])
        qa.add("max", G_MAX_T, best, cat=cats[j], short=topic["short"])
    else:
        worst = min(series, key=lambda s2: data[s2][j])
        qa.add("min", G_MIN_T, worst, cat=cats[j], short=topic["short"])
    k = pyrng.randrange(n)
    s1, s2 = pyrng.sample(series, 2)
    qa.add("comparison", G_COMP_T, "Yes" if data[s1][k] > data[s2][k] else "No",
           s1=s1, s2=s2, cat=cats[k], short=topic["short"])
    t = pyrng.randrange(n)
    u1, u2 = pyrng.sample(series, 2)
    tmpl = list(G_ARITH_T)
    if data[u1][t] > data[u2][t]:
        tmpl.append("For {cat}, how much higher is {s1} than {s2}?")
    elif data[u2][t] > data[u1][t]:
        tmpl.append("For {cat}, how much higher is {s2} than {s1}?")
    qa.add("arithmetic", tmpl, fmt(abs(data[u1][t] - data[u2][t]), dec),
           s1=u1, s2=u2, cat=cats[t], short=topic["short"])

    finish(fig, ax, outpath, pyrng)
    return ("grouped_bar", title, qa.items)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def type_sequence(count):
    base = (["bar"] * 35 + ["line"] * 25 + ["pie"] * 20
            + ["scatter"] * 10 + ["grouped"] * 10)
    seq = []
    b = 0
    while len(seq) < count:
        blk = base[:]
        r = random.Random(BASE_SEED + b)
        r.shuffle(blk)
        seq.extend(blk)
        b += 1
    return seq[:count]


def split_assignment(count):
    idxs = list(range(count))
    r = random.Random(BASE_SEED + 999)
    r.shuffle(idxs)
    n_train = int(0.8 * count)
    n_val = int(0.1 * count)
    split = {}
    for i in idxs[:n_train]:
        split[i] = "train"
    for i in idxs[n_train:n_train + n_val]:
        split[i] = "validation"
    for i in idxs[n_train + n_val:]:
        split[i] = "test"
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--outdir", type=str,
                    default=os.path.expanduser("~/workspace/chartqa_dataset_v2"))
    args = ap.parse_args()

    imgdir = os.path.join(args.outdir, "images")
    os.makedirs(imgdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "scripts"), exist_ok=True)

    seq = type_sequence(args.count)
    splits = split_assignment(args.count)

    rows = []
    type_counts = {}
    for i in range(args.count):
        seed = BASE_SEED + 1000 + i
        pyrng = random.Random(seed)
        nprng = np.random.default_rng(seed)
        fname = f"images/{DATASET_TAG}_{i + 1:04d}.png"
        outpath = os.path.join(args.outdir, fname)
        ctype = seq[i]

        if ctype == "bar":
            topic = pyrng.choice(TOPICS)
            ctype_out, title, items = gen_bar(pyrng, nprng, topic, outpath)
        elif ctype == "line":
            topic = pyrng.choice(TOPICS)
            if pyrng.random() < 0.35:
                ctype_out, title, items = gen_line_multi(pyrng, nprng, topic, outpath)
            else:
                ctype_out, title, items = gen_line(pyrng, nprng, topic, outpath)
        elif ctype == "pie":
            topic = pyrng.choice(TOPICS)
            ctype_out, title, items = gen_pie(pyrng, nprng, topic, outpath)
        elif ctype == "scatter":
            st = pyrng.choice(SCATTER_TOPICS)
            ctype_out, title, items = gen_scatter(pyrng, nprng, st, outpath)
        else:
            topic = pyrng.choice(TOPICS)
            ctype_out, title, items = gen_grouped(pyrng, nprng, topic, outpath)

        type_counts[ctype_out] = type_counts.get(ctype_out, 0) + 1
        for qtype, question, answer in items:
            rows.append({
                "file_name": fname,
                "question": question,
                "answer": answer,
                "chart_type": ctype_out,
                "question_type": qtype,
                "origin": "synthetic_v2",
                "source": "synthetic v2 (matplotlib, style-diversified)",
                "license": "CC0-1.0",
                "split": splits[i],
                "needs_human_check": False,
            })

    meta_path = os.path.join(args.outdir, "metadata.jsonl")
    with open(meta_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"charts: {args.count} -> {imgdir}")
    print(f"questions: {len(rows)} -> {meta_path}")
    print("chart types:", type_counts)
    qtypes = {}
    for r in rows:
        qtypes[r["question_type"]] = qtypes.get(r["question_type"], 0) + 1
    print("question types:", qtypes)
    sp = {}
    for r in rows:
        sp[r["split"]] = sp.get(r["split"], 0) + 1
    print("splits (by question):", sp)


if __name__ == "__main__":
    main()
