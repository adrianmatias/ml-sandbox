# financial

Macro correlation notebooks.

## JupyterLab

JupyterLab 4.6.7 is installed in `.venv`. Start it locally:

```
cd ~/pro/ml-sandbox/financial
.venv/bin/jupyter lab --no-browser --ip=127.0.0.1 --port=8888
```

The token is printed in the URL. The server is localhost-only; do not bind it to `0.0.0.0`.

To stop a detached server:

```
pkill -f 'jupyter-lab.*8888'
```

## Notebooks

- `financial_correlation.ipynb`: the 2023 baseline.
- `financial_correlation_2026.ipynb`: refreshed 2026 analysis; the write-up is `data/refresh/findings.md`.

## Refresh

```
uv run --with pandas --with openpyxl --with xlrd python refresh_data.py
uv run --with pandas python macro_analysis.py
uv run --with pandas python macro_report.py
```
