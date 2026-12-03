# Movie rating classifier

A multinomial Naive Bayes classifier implemented in Python. It predicts whether a film's IMDb rating is at least 7 using its director and up to four starring actors. The command-line program reports evaluation metrics and accepts interactive predictions.

## Example evaluation

Output from the included dataset with the default weights:

```text
Priors: P(good)=0.359, P(bad)=0.641 | N=30312
Evaluare finala pe test set:
Accuracy=87.93% Precision=82.31% Recall=84.79% F1=83.53%
```

See the [project report](docs/project-report.pdf) for methodology and results.

## Run

```sh
python3 -m pip install -r requirements.txt
python3 ClasificatorFilme/main.py
```

The program uses [the included cleaned CSV](data/cleaned_movies.csv) by default. A `cleaned_movies.csv` in the current working directory can override it.

To recreate the cleaned data, obtain the source file named `IMDB TMDB Movie Metadata Big Dataset (1M).csv`, place it in your working directory, and run `python3 ClasificatorFilme/create_cleaned_csv.py` from the repository root. The raw dataset is a separate download. Consult its original terms before redistributing the data.
