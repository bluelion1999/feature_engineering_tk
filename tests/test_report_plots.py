"""Tests for exported reports: plots inside HTML files, and the same content in both formats."""

import base64
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from feature_engineering_tk import TargetAnalyzer


@pytest.fixture(params=['classification', 'regression'])
def analyzer(request):
    rng = np.random.default_rng(0)
    n = 150
    x = rng.normal(size=n)
    df = pd.DataFrame({'x': x, 'flag': rng.random(n) < 0.5, 'plan': rng.choice(['a', '<b>'], n),
                       'name': [f'name {i}' for i in range(n)], 'constant': 1, 'skewed': rng.lognormal(0, 2, n)})
    df.loc[:20, 'skewed'] = np.nan
    y = x + rng.normal(size=n)
    return TargetAnalyzer(df.assign(y=y if request.param == 'regression' else np.where(y > 0, 'yes', 'no')), 'y')


def export(analyzer, tmp_path, format='html', **options):
    analyzer.export_report(str(tmp_path / 'report'), format=format, **options)
    return (tmp_path / 'report').read_text(encoding='utf-8')


def pictures(text):
    return [base64.b64decode(data) for data in re.findall(r'src="data:image/png;base64,([^"]+)"', text)]


def test_html_holds_the_plots(analyzer, tmp_path):
    before = plt.get_fignums()
    images = pictures(export(analyzer, tmp_path))
    # Distribution, then one plot with all features, or one for each feature with few values
    assert len(images) == (2 if analyzer.task == 'regression' else 6)
    assert all(image.startswith(b'\x89PNG') for image in images)
    assert plt.get_fignums() == before


def test_plots_can_be_left_out(analyzer, tmp_path):
    with_plots, without = export(analyzer, tmp_path), export(analyzer, tmp_path, plots=False)
    assert not pictures(without) and '<img' not in without
    assert len(without) < len(with_plots) / 2


def test_html_needs_no_other_files(analyzer, tmp_path):
    text = export(analyzer, tmp_path)
    text = re.sub(r'base64,[^"]+', '', text)  # the data of a picture can hold any letters
    assert not re.search(r'(src|href)="(?!data:)', text) and 'http' not in text
    assert text.count('<details') == text.count('</details>') and text.count('<div') == text.count('</div>')


def test_both_formats_hold_the_same_sections_and_numbers(analyzer, tmp_path):
    html, markdown = export(analyzer, tmp_path), export(analyzer, tmp_path, 'markdown')
    sections = re.findall(r'<summary>(.*?)</summary>', html)
    assert sections == re.findall(r'^## (?!Table of)(.*)$', markdown, re.M)
    numbers = re.findall(r'<td class="number">(.*?)</td>', html)
    assert numbers and all(f' {number} |' in markdown for number in numbers)
    for title in sections:  # every entry of the table of contents leads somewhere
        anchor = re.sub('[^a-z -]', '', title.lower()).replace(' ', '-')
        assert f'](#{anchor})' in markdown
    assert '![' not in markdown


@pytest.mark.parametrize('task', ['classification', 'regression'])
def test_nothing_to_plot(tmp_path, task):
    df = pd.DataFrame({'empty': [np.nan] * 30, 'name': [f'n{i}' for i in range(30)], 'y': [0, 1, 2] * 10})
    assert 'Recommendations' in export(TargetAnalyzer(df, 'y', task=task), tmp_path)
