# SQL Practice: Stroke Data

Beginner SQL practice on a public health dataset. Each query answers a question a ward manager might ask.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adebayomoyin/myproject/blob/main/sql-practice-stroke-data/sql_practice_stroke_data.ipynb)

## Data

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) on Kaggle: 5,110 patients. The notebook loads it into a SQLite database.

## What I practised

`SELECT`, `FROM`, `WHERE`, `AND`, `COUNT`, `AVG` and `GROUP BY`

## What the queries showed

- 23 of the 116 patients over 80 had a stroke (19.8%), against 4.9% of all patients.
- More women than men had a stroke (141 and 108), but the rate was slightly higher in men (5.1% and 4.7%). Counts and rates can tell different stories.
- People who used to smoke had the highest rate (7.9%). This does not show that giving up smoking causes strokes. Age may explain it, and I plan to check that next.
- Smoking status is unknown for about 30% of patients.

## How it was made

I wrote and ran the queries in Google Colab while learning, with an AI tutor (Claude) setting the questions and giving hints.
