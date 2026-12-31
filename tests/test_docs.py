"""Checks that keep the documentation true: examples run, links resolve, the API reference is current."""

import importlib.util
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).parent.parent
DOCS = ROOT / 'docs'
EXECUTABLE = [ROOT / 'README.md'] + sorted((DOCS / 'guides').glob('*.md'))
LINKED = [ROOT / 'README.md', ROOT / 'CLAUDE.md', ROOT / 'CONTRIBUTING.md', DOCS / 'README.md', DOCS / 'upgrading.md',
          DOCS / 'roadmap.md',
          *sorted((DOCS / 'guides').glob('*.md')), *sorted((DOCS / 'development').glob('*.md'))]
# Examples must not teach what 4.0 changes. The warning about old versions of Python and pandas isn't about them
NEXT_VERSION = r'In version 4\.0, (?!feature-engineering-tk needs)'
REPO_URL = 'https://github.com/bluelion1999/feature_engineering_tk/blob/master/'


def _read(path):
    return path.read_text(encoding='utf-8')


@pytest.mark.parametrize('path', EXECUTABLE, ids=lambda p: p.stem)
def test_examples_run(path, tmp_path, monkeypatch):
    """Run a page's Python blocks in order, as a reader would."""
    monkeypatch.chdir(tmp_path)  # examples write files
    matplotlib.use('Agg')
    blocks = re.findall(r'^```python\n(.*?)^```', _read(path), re.MULTILINE | re.DOTALL)
    assert blocks
    namespace = {}
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('error', NEXT_VERSION, FutureWarning)
            for i, block in enumerate(blocks, 1):
                exec(compile(block, f'{path.name} example {i}', 'exec'), namespace)
    finally:
        plt.close('all')


@pytest.mark.parametrize('path', sorted((ROOT / 'examples').glob('*.ipynb')), ids=lambda p: p.stem)
def test_notebooks_run(path, tmp_path):
    """Run a notebook's code cells in their own process and folder, because they write files."""
    cells = [''.join(cell['source']) for cell in json.loads(_read(path))['cells'] if cell['cell_type'] == 'code']
    assert cells
    script = tmp_path / 'notebook.py'
    strict = f'import warnings\nwarnings.filterwarnings("error", {NEXT_VERSION!r}, FutureWarning)'
    script.write_text('\n\n'.join([strict, *cells]), encoding='utf-8')
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONIOENCODING': 'utf-8', 'PYTHONPATH': str(ROOT / 'src')}
    result = subprocess.run([sys.executable, '-W', 'ignore', str(script)], cwd=tmp_path, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
    assert result.returncode == 0, result.stderr[-3000:]


def _anchors(path):
    headings = re.findall(r'^#+ (.+)$', _read(path), re.MULTILINE)
    return {re.sub(r'[^\w\- ]', '', h.lower()).strip().replace(' ', '-') for h in headings}


@pytest.mark.parametrize('path', LINKED, ids=lambda p: str(p.relative_to(ROOT).as_posix()))
def test_links_resolve(path):
    broken = []
    for link in re.findall(r'\]\(([^)\s]+)\)', _read(path)):
        if link.startswith(REPO_URL):
            base, link = ROOT, link[len(REPO_URL):]
        elif re.match(r'[a-z]+:', link):
            continue
        else:
            base = path.parent
            assert path.name != 'README.md' or path.parent != ROOT, f'README needs full URLs for PyPI: {link}'
        target, _, anchor = link.partition('#')
        file = (base / target) if target else path
        if not file.exists() or (anchor and anchor not in _anchors(file)):
            broken.append(link)
    assert not broken


@pytest.mark.parametrize('script, page', [('generate_api', 'api.md'), ('generate_code_map', 'development/code-map.md')])
def test_generated_pages_are_current(script, page):
    spec = importlib.util.spec_from_file_location(script, DOCS / f'{script}.py')
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    assert _read(DOCS / page) == generator.render(), f'Run: python docs/{script}.py'


def test_claude_md_stays_short():
    """It is loaded in every session; details belong in docs/development/."""
    assert len(_read(ROOT / 'CLAUDE.md').splitlines()) <= 100
