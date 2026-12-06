"""Generate diagnostic_v1: controlled evaluation sets for the ChartQA project.

Sets (all synthetic, answers computed from data arrays, never read from images):
  difficulty      - one factor varied at a time: bar series count, value
                    closeness, line clutter, pie slice count.
  counterfactual  - twin chart pairs: one data change (gold answer MUST flip)
                    plus restyle-only controls (gold answer MUST stay).
  unanswerable    - questions about things not in the chart; gold answer is
                    'Cannot be determined', plus answerable controls.

Deterministic (seed 20261021). Output: ~/workspace/chartqa_dataset/diagnostic_v1/
{images/*.png, metadata_diagnostic.jsonl}. Row schema matches metadata.jsonl
plus: diagnostic_set, factor, level, pair_id, change, expected.
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 20261021
ROOT = Path.home() / 'workspace/chartqa_dataset' / 'diagnostic_v1'
IMG = ROOT / 'images'
IMG.mkdir(parents=True, exist_ok=True)
rng = random.Random(SEED)

rows = []
_counter = [0]

CITIES = ['Tokyo', 'Delhi', 'Osaka', 'Cairo', 'Lima', 'Oslo', 'Perth', 'Quito',
          'Rabat', 'Sofia', 'Tunis', 'Umea', 'Varna', 'Wroclaw', 'Xian', 'York',
          'Zagreb', 'Alma', 'Bonn', 'Cork', 'Dijon', 'Elba', 'Faro', 'Gent']
PRODUCTS = ['Laptops', 'Phones', 'Tablets', 'Chairs', 'Desks', 'Lamps',
            'Monitors', 'Keyboards', 'Mice', 'Printers', 'Cameras', 'Speakers']
YEARS = list(range(2015, 2025))
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct',
          'Nov', 'Dec']
COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860',
          '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD', '#E377C2', '#BCBD22']


def new_name(prefix):
    _counter[0] += 1
    return f'diag_{prefix}_{_counter[0]:04d}.png'


def rec(fname, q, a, ctype, qtype, dset, **extra):
    r = {'file_name': f'diagnostic_v1/images/{fname}', 'question': q,
         'answer': str(a), 'chart_type': ctype, 'question_type': qtype,
         'origin': 'synthetic', 'source': 'diagnostic_v1 (matplotlib)',
         'license': 'CC0-1.0', 'split': 'diagnostic', 'needs_human_check': False,
         'diagnostic_set': dset}
    r.update(extra)
    rows.append(r)


def uniq_max_i(vals):
    return vals.index(max(vals)) if vals.count(max(vals)) == 1 else -1


def save(fig, fname):
    fig.tight_layout()
    fig.savefig(IMG / fname)
    plt.close(fig)


def draw_bar(cats, vals, title, ylabel, rot=30):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    ax.bar(cats, vals, color='#4C72B0')
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=rot, ha='right', fontsize=8)
    return fig


def draw_line(xs, vals, title, ylabel, grid=False, dense=False, rot=0):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    ax.plot(xs, vals, marker='o', color='#4C72B0', linewidth=2)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if grid:
        ax.grid(True, alpha=0.5)
    if dense:
        for i, v in enumerate(vals):
            ax.annotate(str(v), (i, v), textcoords='offset points',
                        xytext=(0, 6), ha='center', fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=rot, ha='right' if rot else 'center',
             fontsize=8)
    return fig


def draw_pie(labels, vals, title):
    fig, ax = plt.subplots(figsize=(7, 5), dpi=100)
    ax.pie(vals, labels=labels, colors=COLORS[:len(vals)],
           wedgeprops={'edgecolor': 'white'}, textprops={'fontsize': 8})
    ax.set_title(title)
    return fig


def draw_grouped(cats, g1, g2, names, title, ylabel):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    w = 0.38
    x = range(len(cats))
    ax.bar([i - w / 2 for i in x], g1, width=w, label=names[0], color='#4C72B0')
    ax.bar([i + w / 2 for i in x], g2, width=w, label=names[1], color='#DD8452')
    ax.set_xticks(list(x))
    ax.set_xticklabels(cats, rotation=20, ha='right', fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    return fig


# ---------------------------------------------------------------- difficulty
TOPICS_BAR = [('Population by City', 'Population (millions)', CITIES),
              ('Sales by Product', 'Sales (thousand units)', PRODUCTS)]

# 1a. bar series count: levels 3,5,8,12,20 x 30 charts x 3 questions
for level in (3, 5, 8, 12, 20):
    for k in range(30):
        use_cities = (k % 2 == 0) or level > len(PRODUCTS)
        if use_cities:
            title, ylabel, pool = ('Population by City',
                                   'Population (millions)', CITIES)
        else:
            title, ylabel, pool = ('Sales by Product',
                                   'Sales (thousand units)', PRODUCTS)
        cats = pool[:level]
        assert len(cats) == level
        vals = [round(rng.uniform(2, 20), 1) for _ in cats]
        if uniq_max_i(vals) < 0 or vals.count(min(vals)) > 1:
            vals[0] += 1.7
        fn = new_name('diff_bar')
        save(draw_bar(cats, vals, title, ylabel), fn)
        unit = 'city' if 'City' in title else 'product'
        rec(fn, f'Identify the {unit} with the greatest value.',
            cats[vals.index(max(vals))], 'bar', 'max', 'difficulty',
            factor='series_count', level=level)
        rec(fn, f'Identify the {unit} with the smallest value.',
            cats[vals.index(min(vals))], 'bar', 'min', 'difficulty',
            factor='series_count', level=level)
        j = rng.randrange(level)
        rec(fn, f'How much is the value of {cats[j]}?', vals[j], 'bar',
            'lookup', 'difficulty', factor='series_count', level=level)

# 1b. value closeness: gap as fraction of mean, 4 levels x 30 x 3 questions
for level, gap_frac in (('far', 0.35), ('medium', 0.12), ('close', 0.03),
                        ('near_tie', 0.008)):
    for k in range(30):
        n = rng.choice((4, 5, 6))
        cats = CITIES[:n]
        base = rng.uniform(8, 15)
        gap = max(base * gap_frac, 0.05)
        vals = sorted(base + i * gap * rng.uniform(0.9, 1.1) for i in range(n))
        rng.shuffle(vals)
        assert uniq_max_i(vals) >= 0
        fn = new_name('diff_close')
        save(draw_bar(cats, vals, 'Population by City', 'Population (millions)'),
             fn)
        rec(fn, 'Identify the city with the greatest population.',
            cats[vals.index(max(vals))], 'bar', 'max', 'difficulty',
            factor='value_closeness', level=level)
        a, b = rng.sample(range(n), 2)
        rec(fn, f'Is {cats[a]} higher than {cats[b]}?',
            'Yes' if vals[a] > vals[b] else 'No', 'bar', 'comparison',
            'difficulty', factor='value_closeness', level=level)
        rec(fn, f'How much is the population of {cats[a]}?',
            round(vals[a], 1), 'bar', 'lookup', 'difficulty',
            factor='value_closeness', level=level)

# 1c. line clutter: 4 levels x 30 x 3 questions
for level, kw in (('clean', {}), ('grid', {'grid': True}),
                  ('dense', {'grid': True, 'dense': True}),
                  ('dense_rotated', {'grid': True, 'dense': True, 'rot': 45})):
    for k in range(30):
        start = rng.uniform(20, 60)
        vals = [round(start + i * rng.uniform(1.5, 3.5) + rng.uniform(-1, 1), 1)
                for i in range(10)]
        fn = new_name('diff_line')
        save(draw_line([str(y) for y in YEARS], vals, 'Yearly Revenue',
                       'Revenue (million $)', **kw), fn)
        rec(fn, 'Is the revenue increasing or decreasing over time?',
            'Increasing' if vals[-1] > vals[0] else 'Decreasing', 'line',
            'trend', 'difficulty', factor='clutter', level=level)
        rec(fn, 'In which year was the revenue the highest?',
            YEARS[vals.index(max(vals))], 'line', 'max', 'difficulty',
            factor='clutter', level=level)
        j = rng.randrange(10)
        rec(fn, f'What was the revenue in {YEARS[j]}?', vals[j], 'line',
            'lookup', 'difficulty', factor='clutter', level=level)

# 1d. pie slice count: levels 3,5,8,12 x 25 x 2 questions
for level in (3, 5, 8, 12):
    for k in range(25):
        cats = PRODUCTS[:level]
        while True:
            vals = [rng.randint(3, 30) for _ in cats]
            if uniq_max_i(vals) >= 0:
                break
        total = sum(vals)
        shares = [round(v / total * 100, 1) for v in vals]
        if shares.count(max(shares)) > 1:
            shares[vals.index(max(vals))] += 0.3
        fn = new_name('diff_pie')
        save(draw_pie(cats, vals, 'Market Share by Product'), fn)
        rec(fn, 'Which product has the largest share of the market?',
            cats[vals.index(max(vals))], 'pie', 'max', 'difficulty',
            factor='slice_count', level=level)
        j = rng.randrange(level)
        rec(fn, f'What percentage of the market share does {cats[j]} have?',
            f'{shares[j]}%', 'pie', 'lookup', 'difficulty',
            factor='slice_count', level=level)

# ------------------------------------------------------------ counterfactual
def twin_rec(fn, q, a, ctype, qtype, pair_id, change, part, expected):
    rec(fn, q, a, ctype, qtype, 'counterfactual', pair_id=pair_id,
        change=change, part=part, expected=expected)


# 2a. change pairs: bar 50, line 50, pie 50, grouped 50 (2 questions per side)
for kind in ('bar', 'line', 'pie', 'grouped'):
    for k in range(50):
        pid = f'{kind}_chg_{k:03d}'
        if kind == 'bar':
            cats = CITIES[:5]
            vals = [12, 7, 9, 5, 10]
            rng.shuffle(vals)
            top = vals.index(max(vals))
            other = rng.choice([i for i in range(5) if i != top])
            vals2 = vals.copy()
            vals2[top], vals2[other] = vals2[other], vals2[top]
            assert cats[vals2.index(max(vals2))] != cats[top]
            fa, fb = new_name('twin_bar_a'), new_name('twin_bar_b')
            save(draw_bar(cats, vals, 'Population by City',
                          'Population (millions)'), fa)
            save(draw_bar(cats, vals2, 'Population by City',
                          'Population (millions)'), fb)
            q = 'Identify the city with the greatest population.'
            twin_rec(fa, q, cats[top], 'bar', 'max', pid,
                     'swap two bar values', 'original', 'answer_changes')
            twin_rec(fb, q, cats[vals2.index(max(vals2))], 'bar', 'max', pid,
                     'swap two bar values', 'twin', 'answer_changes')
            twin_rec(fa, f'How much is the population of {cats[top]}?', vals[top],
                     'bar', 'lookup', pid, 'swap two bar values', 'original',
                     'answer_changes')
            twin_rec(fb, f'How much is the population of {cats[top]}?',
                     vals2[top], 'bar', 'lookup', pid, 'swap two bar values',
                     'twin', 'answer_changes')
        elif kind == 'line':
            step = rng.uniform(1.5, 3.0) * rng.choice((1, -1))
            start = rng.uniform(40, 60) if step > 0 else rng.uniform(70, 90)
            vals = [round(start + i * step + rng.uniform(-0.4, 0.4), 1)
                    for i in range(10)]
            assert (vals[-1] > vals[0]) == (step > 0)
            vals2 = vals[::-1]
            fa, fb = new_name('twin_line_a'), new_name('twin_line_b')
            save(draw_line([str(y) for y in YEARS], vals, 'Yearly Revenue',
                           'Revenue (million $)'), fa)
            save(draw_line([str(y) for y in YEARS], vals2, 'Yearly Revenue',
                           'Revenue (million $)'), fb)
            q = 'Is the revenue increasing or decreasing over time?'
            t1 = 'Increasing' if vals[-1] > vals[0] else 'Decreasing'
            t2 = 'Increasing' if vals2[-1] > vals2[0] else 'Decreasing'
            assert t1 != t2
            twin_rec(fa, q, t1, 'line', 'trend', pid, 'reverse the series',
                     'original', 'answer_changes')
            twin_rec(fb, q, t2, 'line', 'trend', pid, 'reverse the series',
                     'twin', 'answer_changes')
            twin_rec(fa, 'In which year was the revenue the highest?',
                     YEARS[vals.index(max(vals))], 'line', 'max', pid,
                     'reverse the series', 'original', 'answer_changes')
            twin_rec(fb, 'In which year was the revenue the highest?',
                     YEARS[vals2.index(max(vals2))], 'line', 'max', pid,
                     'reverse the series', 'twin', 'answer_changes')
        elif kind == 'pie':
            cats = PRODUCTS[:5]
            vals = [30, 12, 20, 8, 15]
            rng.shuffle(vals)
            top = vals.index(max(vals))
            other = rng.choice([i for i in range(5) if i != top])
            vals2 = vals.copy()
            vals2[top], vals2[other] = vals2[other], vals2[top]
            fa, fb = new_name('twin_pie_a'), new_name('twin_pie_b')
            save(draw_pie(cats, vals, 'Market Share by Product'), fa)
            save(draw_pie(cats, vals2, 'Market Share by Product'), fb)
            q = 'Which product has the largest share of the market?'
            twin_rec(fa, q, cats[top], 'pie', 'max', pid, 'swap two slice sizes',
                     'original', 'answer_changes')
            twin_rec(fb, q, cats[vals2.index(max(vals2))], 'pie', 'max', pid,
                     'swap two slice sizes', 'twin', 'answer_changes')
            total = sum(vals)
            twin_rec(fa, f'What percentage of the market share does {cats[top]} have?',
                     f'{round(vals[top] / total * 100, 1)}%', 'pie', 'lookup',
                     pid, 'swap two slice sizes', 'original', 'answer_changes')
            twin_rec(fb, f'What percentage of the market share does {cats[top]} have?',
                     f'{round(vals2[top] / total * 100, 1)}%', 'pie', 'lookup',
                     pid, 'swap two slice sizes', 'twin', 'answer_changes')
        else:
            cats = PRODUCTS[:4]
            g1 = [rng.randint(10, 40) for _ in cats]
            g2 = [rng.randint(10, 40) for _ in cats]
            c = rng.randrange(4)
            if g1[c] == g2[c]:
                g1[c] += 5
            fa, fb = new_name('twin_grp_a'), new_name('twin_grp_b')
            names = ('Online', 'In-store')
            save(draw_grouped(cats, g1, g2, names, 'Sales by Product and Channel',
                              'Sales (thousand units)'), fa)
            save(draw_grouped(cats, g2, g1, names, 'Sales by Product and Channel',
                              'Sales (thousand units)'), fb)
            q = f'Which channel sold more {cats[c]}, Online or In-store?'
            a1 = 'Online' if g1[c] > g2[c] else 'In-store'
            a2 = 'In-store' if a1 == 'Online' else 'Online'
            twin_rec(fa, q, a1, 'grouped_bar', 'comparison', pid,
                     'swap the two series', 'original', 'answer_changes')
            twin_rec(fb, q, a2, 'grouped_bar', 'comparison', pid,
                     'swap the two series', 'twin', 'answer_changes')
            q2 = f'How many units were sold Online for {cats[c]}?'
            twin_rec(fa, q2, g1[c], 'grouped_bar', 'lookup', pid,
                     'swap the two series', 'original', 'answer_changes')
            twin_rec(fb, q2, g2[c], 'grouped_bar', 'lookup', pid,
                     'swap the two series', 'twin', 'answer_changes')

# 2b. restyle controls: same data, different style; answer MUST stay (50 pairs)
for k in range(50):
    pid = f'ctl_{k:03d}'
    cats = CITIES[:5]
    vals = [round(rng.uniform(3, 18), 1) for _ in cats]
    if uniq_max_i(vals) < 0:
        vals[0] += 2.0
    fa, fb = new_name('twin_ctl_a'), new_name('twin_ctl_b')
    save(draw_bar(cats, vals, 'Population by City', 'Population (millions)',
                  rot=0), fa)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
    ax.bar(cats, vals, color='#55A868')
    ax.set_title('Population by City')
    ax.set_ylabel('Population (millions)')
    ax.grid(axis='y', alpha=0.5)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=8)
    save(fig, fb)
    q = 'Identify the city with the greatest population.'
    top = cats[vals.index(max(vals))]
    twin_rec(fa, q, top, 'bar', 'max', pid, 'restyle only, same data',
             'original', 'answer_stays')
    twin_rec(fb, q, top, 'bar', 'max', pid, 'restyle only, same data',
             'twin', 'answer_stays')
    j = rng.randrange(5)
    q2 = f'How much is the population of {cats[j]}?'
    twin_rec(fa, q2, vals[j], 'bar', 'lookup', pid, 'restyle only, same data',
             'original', 'answer_stays')
    twin_rec(fb, q2, vals[j], 'bar', 'lookup', pid, 'restyle only, same data',
             'twin', 'answer_stays')

# -------------------------------------------------------------- unanswerable
GOLD = 'Cannot be determined'
ABSENT_CITIES = ['Madrid', 'Vienna', 'Denver', 'Hobart', 'Naples', 'Porto']
ABSENT_PRODUCTS = ['Drones', 'Consoles', 'Routers', 'Scanners', 'Webcams']

def unans(fn, q, ctype, reason, **extra):
    rec(fn, q, GOLD, ctype, 'unanswerable', 'unanswerable', reason=reason,
        **extra)

# 3a. bar: absent category, 50 charts x 2 questions + 1 answerable control each
for k in range(50):
    cats = CITIES[:5]
    vals = [round(rng.uniform(3, 18), 1) for _ in cats]
    fn = new_name('unans_bar')
    save(draw_bar(cats, vals, 'Population by City', 'Population (millions)'),
         fn)
    absent = rng.choice(ABSENT_CITIES)
    assert absent not in cats
    unans(fn, f'How much is the population of {absent}?', 'bar',
          'category not in chart')
    unans(fn, f'Is {absent} higher than {cats[0]}?', 'bar',
          'category not in chart')
    j = rng.randrange(5)
    rec(fn, f'How much is the population of {cats[j]}?', vals[j], 'bar',
        'lookup', 'unanswerable', reason='answerable control')

# 3b. line: year outside range, 60 charts x 1 + control
for k in range(60):
    vals = [round(rng.uniform(20, 80), 1) for _ in YEARS]
    fn = new_name('unans_line')
    save(draw_line([str(y) for y in YEARS], vals, 'Yearly Revenue',
                   'Revenue (million $)'), fn)
    yr = rng.choice((2010, 2012, 2028, 2030))
    assert yr not in YEARS
    unans(fn, f'What was the revenue in {yr}?', 'line',
          'year outside chart range')
    j = rng.randrange(10)
    rec(fn, f'What was the revenue in {YEARS[j]}?', vals[j], 'line', 'lookup',
        'unanswerable', reason='answerable control')

# 3c. pie: absent slice, 60 charts x 1 + control
for k in range(60):
    cats = PRODUCTS[:5]
    vals = [rng.randint(5, 30) for _ in cats]
    fn = new_name('unans_pie')
    save(draw_pie(cats, vals, 'Market Share by Product'), fn)
    absent = rng.choice(ABSENT_PRODUCTS)
    assert absent not in cats
    unans(fn, f'What percentage of the market share does {absent} have?',
          'pie', 'category not in chart')
    j = rng.randrange(5)
    total = sum(vals)
    rec(fn, f'What percentage of the market share does {cats[j]} have?',
        f'{round(vals[j] / total * 100, 1)}%', 'pie', 'lookup',
        'unanswerable', reason='answerable control')

# 3d. grouped: absent group, 60 charts x 2 (1 trick + 1 control)
for k in range(60):
    cats = PRODUCTS[:4]
    g1 = [rng.randint(10, 40) for _ in cats]
    g2 = [rng.randint(10, 40) for _ in cats]
    fn = new_name('unans_grp')
    save(draw_grouped(cats, g1, g2, ('Online', 'In-store'),
                      'Sales by Product and Channel',
                      'Sales (thousand units)'), fn)
    c = rng.randrange(4)
    unans(fn, f'How many units were sold by Phone orders for {cats[c]}?',
          'grouped_bar', 'group not in chart')
    rec(fn, f'How many units were sold Online for {cats[c]}?', g1[c],
        'grouped_bar', 'lookup', 'unanswerable', reason='answerable control')

with open(ROOT / 'metadata_diagnostic.jsonl', 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')

import collections
print('total rows:', len(rows))
print('images:', len(list(IMG.glob('*.png'))))
by_set = collections.Counter(r['diagnostic_set'] for r in rows)
print('by set:', dict(by_set))
print('difficulty by factor/level:')
diff_counter = collections.Counter(
    (r.get('factor'), str(r.get('level')))
    for r in rows if r['diagnostic_set'] == 'difficulty')
for key in sorted(diff_counter):
    print('  ', key, diff_counter[key])
twin_counter = collections.Counter(
    r.get('expected') for r in rows if r['diagnostic_set'] == 'counterfactual')
print('twins by expected:', dict(twin_counter))
unans = [r for r in rows if r['diagnostic_set'] == 'unanswerable']
n_refusal = sum(1 for r in unans if r['answer'] == GOLD)
n_control = sum(1 for r in unans if r.get('reason') == 'answerable control')
print('unanswerable rows:', len(unans), '| gold=refusal:', n_refusal,
      '| controls:', n_control)
