# Tennis Match Prediction

This project explores ATP singles match prediction with logistic regression, XGBoost, and LightGBM. The [training notebook](model_training.ipynb) records the modeling experiments. The [Streamlit app](app.py) uses a saved LightGBM model to show a predicted winner and estimated win probability from manually entered player and match details.

## Run the Streamlit app

From the repository root, install the app dependencies and start Streamlit:

```bash
python -m pip install streamlit pandas joblib lightgbm scikit-learn
python -m streamlit run app.py
```

Enter rankings, ranking points, ages, and days since the last match for two players, then choose the surface, tournament level, and date. The app model was evaluated on a shuffled split. See [Recorded results](#recorded-results) for the chronological experiments and [Limitations and next steps](#limitations-and-next-steps) for known issues.

## Dataset

| Stage | Recorded size |
| --- | --- |
| Combined input | 968,048 rows, 81 columns |
| After the singles filter | 946,791 rows |
| Early temporal experiment: training | 789,032 rows |
| Early temporal experiment: test | 152,617 rows |

These counts describe the committed notebook outputs, rather than a newly reproduced run. Some rows have missing or malformed values; later cells apply additional date filtering. The saved date range includes values earlier than 1968, so the cleaned date coverage needs auditing before making a definitive coverage claim.

## Modeling approach

### Target

Each match is assigned a Player 1 / Player 2 ordering randomly:

- `target = 1`: Player 1 won.
- `target = 0`: Player 2 won.

This avoids always assigning the recorded winner to Player 1. The assignment step currently has no fixed random seed.

### Feature experiments

The early models use rank, ranking-point, age, and handedness differences, plus one-hot encodings for surface and tournament category. Later experiments add recent-form and surface-history features.

The final LightGBM model exported for the app uses these **12 inputs**, in this order:

| Inputs | Meaning |
| --- | --- |
| `p1_rank`, `p2_rank` | Player rankings |
| `p1_rank_points`, `p2_rank_points` | Ranking points |
| `p1_age`, `p2_age` | Ages in years |
| `p1_days_since_last`, `p2_days_since_last` | Calculated rest-interval features; see limitations below |
| `tourney_level_num` | Tournament category encoding |
| `surface_num` | Surface encoding |
| `month`, `day` | Calendar fields derived from the tournament date |

The app encodes surfaces as Hard = 1, Clay = 2, Grass = 3, and Carpet = 4. Its tournament menu uses G = 4, M = 3, A = 2, and F = 1. The training mapping handles these four category codes; other codes become missing values. The app groups Futures / Challenger under F, so this label and its relationship to the source dataset's categories should be reviewed.

## Recorded results

**The notebook contains two different evaluation setups. Their scores should be read separately.**

### Time-based split

Training uses tournament years **through 2018**; testing uses years **after 2018**.

| Model | ROC-AUC ↑ | Log loss ↓ |
| --- | ---: | ---: |
| Logistic regression | 0.6745 | 0.6479 |
| LightGBM | 0.6947 | 0.6327 |
| XGBoost | 0.6925 | 0.6343 |

The logistic regression baseline and tree models use different feature sets. These results describe the corresponding notebook experiments, rather than a controlled comparison with identical inputs.

### Later random-split experiment

The final 12-feature LightGBM model uses an **80/20 shuffled split** with `random_state=42`. Its saved output reports **ROC-AUC 0.7276** and **log loss 0.6078**.

This is the model exported as `lgb_model.pkl` for the Streamlit app. Its score is not a forward-in-time evaluation and should not be presented as directly comparable to the temporal scores above. The notebook's final comparison chart mixes these evaluation setups.

All metrics above are transcribed from committed notebook outputs; they have not been independently reproduced for this documentation update.

## Explore the notebook

Install the additional analysis dependencies:

```bash
python -m pip install numpy matplotlib seaborn xgboost jupyterlab
python -m jupyter lab model_training.ipynb
```

Run from the repository root so that relative dataset paths resolve. The notebook contains exploratory cells that reuse variables across experiments, and a LightGBM installation cell. Review cell order and environment setup before a full rerun. Training and the row-by-row feature loops can take time on the bundled dataset.

## Repository structure

```text
tennis-match-prediction/
├── app.py                    # Streamlit prediction interface
├── model_training.ipynb      # Data preparation, training, evaluation, export
├── lgb_model.pkl             # Saved 12-feature LightGBM model
├── tennis_atp-master/        # Bundled source dataset and documentation
└── README.md
```

## Limitations and next steps

- **Player history:** form, surface history, and rest-interval features group records by ranking rather than stable player IDs. Rankings change and can belong to different players, so these features do not reliably track an individual's history.
- **Chronology:** history calculations need a consistent chronological ordering across both player positions. The current rest-interval calculation sorts by Player 1 rank/date before grouping Player 2 records; saved outputs include negative intervals. Tournament dates also represent event dates rather than exact match dates.
- **Data validation:** audit CSV schemas, malformed categories and dates, missing fields, and possible duplicate records before retraining.
- **Evaluation:** rebuild history features using player IDs and only information available before each match; fit preprocessing on training data and evaluate every model on the same chronological split.
- **Reproducibility:** seed player ordering, separate experiments, pin dependencies, and save the preprocessing configuration alongside the model.
- **Interface:** align tournament labels with training codes, validate calendar dates, and evaluate probability calibration.

## Attribution

Dataset: **Jeff Sackmann / Tennis Abstract**, [ATP Tennis Rankings, Results, and Stats](https://github.com/JeffSackmann/tennis_atp). The included dataset documentation identifies its license as **CC BY-NC-SA 4.0**; consult the [dataset README](tennis_atp-master/README.md#license) for its terms. No separate project-code license was found in the reviewed repository tree.

