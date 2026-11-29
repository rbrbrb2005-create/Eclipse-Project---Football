# NFL Draft Steals & Busts

This Streamlit dashboard uses the same Eclipse Analytics dataset and model outputs as the hosted dashboard. It includes QB, WR, and RB views, draft-season and round filters, a scatterplot with player selection, rankings, comparisons for up to three players, and held-out model errors.

## Run locally

Use Python 3.11, 3.12, or 3.13. In Terminal, enter this folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

The dashboard opens at http://127.0.0.1:8501. The bundled `draft-data.json` contains the validated 2000–2021 data and predictions and works without downloading any CSVs.

## Rebuild from the original repo

To change the model or rebuild the snapshot from the project CSVs, use `build_data.py`. Replace the input directory below with the path to the football project's `data` folder, which contains `draft_picks.csv` and `player_season_stats.csv`.

```bash
python build_data.py /path/to/Eclipse-Project---Football/data draft-data.json
```

Run that command from this folder and restart Streamlit to reload the snapshot. For a copy inside the original repo, put these files and the optional `.streamlit` theme folder in its root. Use `data` as the input path to rebuild.

[Original Eclipse Analytics project](https://github.com/rbrbrb2005-create/Eclipse-Project---Football/tree/79158b5eb5f7c34e44e127ea7bac249a959604fa)
