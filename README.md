# Sandhill Crane Migration Over Time (CSCI 5612 project, Part 4)

Static website (plain HTML/CSS) plus the Python code that gathers, cleans, explores, clusters,
reduces the dimensionality of, classifies (Naive Bayes and Decision Trees), and regresses/boosts
(Linear/Logistic Regression and AdaBoost) the data.

## Run the pipeline

```bash
cd code
pip install -r requirements.txt

# 1. free eBird API key: https://ebird.org/api/keygen  (optional but recommended)
export EBIRD_API_KEY="your-key"          # Windows PowerShell: $env:EBIRD_API_KEY="your-key"

python 00_intro_schematic.py             # Introduction image (already included)
python 01_gather_data.py --quick         # test run: 2020-2024 sightings. Drop --quick for 2010-2024 (the GBIF copy of eBird has no 2025 records yet).
                                         # (also downloads NOAA station lists, ~40 MB, on first run)
python 02_clean_data.py                  # writes data/clean/*.csv and cleaning_log.json
python 03_eda_figures.py                 # writes images/eda/*.png (22 figures + 4 previews)
                                         # (figures 23 and 24 for the Introduction's Q&A come from
                                         # 16_qna_prep_eda.py, run after 02_clean_data.py as well)
python 04_clustering_pca.py              # writes data/clean/cluster_features.csv, clustering_pca_log.json,
                                         # images/clustering/*.png, images/pca/*.png (Part 2: k-means,
                                         # hierarchical clustering, and PCA on unlabeled numeric features)
python 05_concept_diagrams.py            # writes the made-up/illustrative Overview diagrams used on the
                                         # Clustering and PCA tabs (not run on project data)
python 06_naive_bayes.py                 # writes the shared labeled train/test split (data/clean/nb_dt_*.csv,
                                         # stratified by season, reused by 07) and fits Multinomial + Bernoulli
                                         # NB; writes images/naivebayes/*.png and naive_bayes_log.json
python 07_decision_trees.py              # loads the split written by 06, runs the max_depth sweep, fits three
                                         # trees (gini/entropy shallow + practical-depth gini), and reproduces a
                                         # real Gini/Entropy/Information-Gain worked example from the fitted root
                                         # split; writes images/dectrees/*.png and decision_trees_log.json
python 08_concept_diagrams2.py           # writes the made-up/illustrative Overview diagrams used on the
                                         # NaiveBayes and DecTrees tabs (not run on project data)
python 09_regression.py                  # fits a linear regression (site-days with a sighting record,
                                         # target log10(total_count), six weather features + day of year)
                                         # and a logistic regression reusing the 06/07 split (target
                                         # is_winter); writes images/regression/*.png and regression_log.json
python 10_adaboost.py                    # reuses the 06/07 split for a headline AdaBoost-vs-DecisionTree
                                         # comparison (validation curve over learning_rate/n_estimators,
                                         # a worked round-1 example, and a one-hot-encoded stateProvince
                                         # variant); writes images/adaboost/*.png and adaboost_log.json
python 11_concept_diagrams3.py           # writes the made-up/illustrative Overview diagrams used on the
                                         # Regression and AdaBoost tabs (not run on project data)
python 12_gradientboosting.py            # reuses the 06/07 split; tunes max_depth x learning_rate with a
                                         # staged validation curve, compares the final test score against
                                         # the Decision Tree and AdaBoost; writes images/gradientboosting/*.png
                                         # and gradientboosting_log.json
python 13_xgboost.py                     # reuses the 06/07 split; tunes max_depth x learning_rate with real
                                         # early stopping on a validation set, compares the final test score
                                         # against the Decision Tree and Gradient Boosting, computes gain and
                                         # permutation feature importance, and reruns a one-hot-encoded
                                         # stateProvince variant; writes images/xgboost/*.png and
                                         # xgboost_log.json (needs the `xgboost` package)
python 14_concept_diagrams4.py           # writes the made-up/illustrative Overview diagrams used on the
                                         # GradientBoosting and XGBoost tabs (not run on project data)
python 15_nb_smoothing_check.py          # verifies, against scikit-learn's own fitted MultinomialNB
                                         # internals, the training-from-counts and Laplace-smoothing
                                         # numbers added to the NaiveBayes tab after Part 3 grading
                                         # feedback; writes nb_smoothing_check_log.json
python 16_qna_prep_eda.py                # writes images/eda/fig23-24 and qna_prep_eda_log.json,
                                         # the two extra EDA figures (and two numeric-only checks)
                                         # that ground the Introduction's Q&A subheading
```

`01_gather_data.py` is resumable (progress is cached in `data/raw/.gbif_cells.jsonl` and `.gbif_site_cells.jsonl`) and can run one
source at a time: `--only gbif | gbif_sites | ebird | ncei | openmeteo | landcover | effort | sites` (`gbif` = continent-wide sample, `gbif_sites` = every record near each
reference site, `ncei` = NOAA station weather, `openmeteo` = modelled snowfall, wind and snow depth, `landcover` = NLCD land cover around each site, `effort` = all-species eBird record counts used to adjust for birdwatching effort).
The Open-Meteo step caches each finished site in `data/raw/.openmeteo_cache/`; its hourly snow-depth request is much larger than the daily one and the free service may refuse it once a daily allowance is used up. Re-run the step later and it resumes. If the connection is unreliable, `--countries` / `--years` / `--sites` split the GBIF pulls into pieces that can run side by side. Run `--only ebird` again every few weeks to
extend the eBird API time series (the API only looks back 30 days).

## Publish with GitHub Pages

1. Create a GitHub repository and push this folder to it (`data/`, `images/`, `code/` included).
2. Repository **Settings -> Pages -> Deploy from a branch -> main / (root)**.
3. The site URL (`https://<user>.github.io/<repo>/`) is what gets submitted.

Raw/clean CSV links on the site are relative paths, so they work once the files are committed.
Keep every file under 100 MB (GitHub's limit); lower `RECORDS_PER_CELL` in `code/config.py` if needed.

## Layout

| Path | Contents |
|------|----------|
| `index.html` ... `about.html` | One page per tab: Introduction, DataPrep/EDA, Clustering, PCA, NaiveBayes, DecTrees, Regression, AdaBoost, GradientBoosting, XGBoost, Conclusions, About Me |
| `code/` | Python scripts (`config.py` holds all settings) |
| `data/raw`, `data/clean` | Raw API output (never edited) and cleaned files, including `cluster_features.csv` (unlabeled numeric data used by Clustering/PCA), the labeled Part 3 split (`nb_dt_all_labeled.csv`, `nb_dt_sample.csv`, `nb_dt_train.csv`, `nb_dt_test.csv`, `naive_bayes_log.json`, `decision_trees_log.json`, reused as-is by Regression's logistic model and every boosting tab's headline model), the Part 4 files (`reg_sample.csv`, `reg_train.csv`, `reg_test.csv`, `regression_log.json`, `adaboost_log.json`), the Part 5 model files (`gradientboosting_log.json`, `xgboost_log.json`), and the Part 5 Q&A/fix files (`nb_smoothing_check_log.json`, `qna_prep_eda_log.json`) |
| `images/` | Introduction image; `images/eda/` holds EDA figures, `images/clustering/` and `images/pca/` hold the Part 2 figures, `images/naivebayes/` and `images/dectrees/` hold the Part 3 figures, `images/regression/` and `images/adaboost/` hold the Part 4 figures, `images/gradientboosting/` and `images/xgboost/` hold the Part 5 figures |

## Project parts

- **Part 1** - topic, data gathering/cleaning, DataPrep/EDA tab, site skeleton.
- **Part 2** - Clustering tab (k-means + hierarchical/cosine) and PCA tab, both run on
  `cluster_features.csv` (normalized latitude, longitude, day of year, year, and flock size - no
  season/site/label columns).
- **Part 3** - NaiveBayes and DecTrees tabs, both supervised and both run on the same
  disjoint, stratified train/test split of labeled data (label: `season`; features: `lat_norm`,
  `lon_norm`, `log10_count` - date-derived columns are excluded since `season` is defined from the
  month). Also added a fifth paragraph to the Introduction. Per a later review pass (see Part 5),
  NaiveBayes now also chooses its smoothing strength `alpha` on a validation split carved from the
  training rows only, rather than leaving it at the library default unchecked; the sweep confirmed
  `alpha=1.0` was already the right, honestly-checked choice (validation accuracy is flat to within
  noise across every `alpha` from 0.001 to 50), so no headline numbers changed.
- **Part 4** - Regression and AdaBoost tabs. Regression fits a linear model (target
  `log10(total_count)` on site-days with a sighting record, from six weather features plus day of
  year) and a logistic model (target `is_winter`, reusing the Part 3 NB/DT split and features).
  AdaBoost reuses that same NB/DT split and features for a direct, same-rows comparison against
  Part 3's Decision Tree, tunes `learning_rate`/`n_estimators` on a validation split carved out of
  the training rows only, and demonstrates one-hot encoding `stateProvince` as a supplementary
  experiment. Also added a sixth paragraph to the Introduction. Per Part 4 grading feedback ("no
  validation set or cross-validation step is described"), Regression was fixed to match: the linear
  model now chooses Ridge's `alpha` and the logistic model now chooses `C`, each on its own
  validation split carved from training rows only, with both searches' validation curves shown on
  the tab; the chosen settings (`alpha=0.001`, effectively unregularized, and `C=1.0`, scikit-learn's
  own default) reproduce the exact same final test numbers as before, now honestly arrived at
  instead of left at the library default unchecked.
- **Part 5** (complete) - GradientBoosting and XGBoost tabs are built: both reuse the Part 3/4
  NB/DT/AdaBoost split and features, each tunes `max_depth` plus `learning_rate` on a validation
  split carved from the training rows only (XGBoost's validation set also drives its own real
  early stopping), and each closes with a same-rows comparison against the earlier classifiers.
  XGBoost additionally reports gain vs. permutation feature importance and ends with a table
  comparing every supervised model on this site on the identical test rows. The NaiveBayes tab was
  also fixed per Part 3 grading feedback, adding an explanation of training from counts and why
  Laplace smoothing matters, verified against scikit-learn's own fitted model by
  `15_nb_smoothing_check.py`. A later review pass caught `07_decision_trees.py` choosing its
  `max_depth` by reading accuracy directly off the held-out test set across all 30 candidate
  depths - exactly the test-set leakage the course's "keep the final test set untouched while you
  choose settings" rule warns against. It was fixed to pick `max_depth` from a validation split
  carved out of the training rows only (100,606 train / 33,536 validation), the same discipline
  AdaBoost, GradientBoosting, and XGBoost already used on this split; the chosen depth (12) and its
  final once-only test accuracy (53.2%) came out numerically unchanged, so only the DecTrees tab's
  methodology description and its raw-peak figure needed updating, and AdaBoost/GradientBoosting/
  XGBoost were rerun to refresh their logged Decision-Tree comparison number (also unchanged). A
  second finishing-up pass, checking the whole site against the Part 4 feedback and the "no test-set
  leakage" rule one more time, confirmed GradientBoosting, XGBoost, and AdaBoost already describe
  their validation step in prose, and found two real gaps of the same kind: Regression (Part 4,
  fixed as described above) and NaiveBayes (Part 3, fixed as described above) were both using a
  hyperparameter (Ridge/logistic `alpha`/`C`, Naive Bayes smoothing `alpha`) without ever describing
  - or, for Naive Bayes, even running - a validation step to choose it; every supervised script was
  also re-grepped for any other place a sweep might touch `Xte`/`yte`/`df_te` before the final
  refit, and none was found beyond the two now fixed and the one fixed earlier. The
  Introduction now has a "Q&A" subheading posting and answering all ten research questions from
  across the site, grounded in two new DataPrep/EDA figures (`16_qna_prep_eda.py`, figures 23-24)
  built specifically to close two of the questions (off-season reporting at the traditional spring
  sites; which states/provinces concentrate each season); question 9 was reworded to match what
  was actually tested (season recognition without ever being given the sighting's date) and flagged
  as revised inline; one question (whether the Platte and San Luis Valley respond to the same
  conditions) is left explicitly open, since answering it would need a joint model of both sites
  that nothing built so far attempts. The Conclusions tab now holds nine plain-language paragraphs
  with supporting figures and a closing photo, synthesizing findings across every tab with no
  model names, methods, or jargon, and closing with a paragraph of concrete suggestions for
  refuge/habitat managers, fall-migration funders, citizen birdwatchers, and general readers, as
  the assignment asks. A first-person-pronoun sweep of every tab except About Me turned up no
  first-person language to remove (a check with the pattern `\b(I|me|my|myself|we|our|us)\b`,
  case-insensitive, against every page but `about.html` returned only false positives: `<i>`
  italic tags and "US"/"About Me" matches), confirming the rest of the site was already written in
  third person throughout. Still pending before Part 5 is fully submitted: the separate 5-minute
  presentation video (due Fri Dec 4, full-credit window through Mon Dec 7 at 7:00 PM, the same
  deadline as the finished site).

The site's tab bar already reflects the final structure: the old SVMs and NN tabs have been
replaced with Regression, AdaBoost, GradientBoosting, and XGBoost (`regression.html`,
`adaboost.html`, `gradientboosting.html`, `xgboost.html`), all four now fully built, and every
tab's footer reads "Project Part 5".

Each part was built on its own git branch off `main` and merged in once finished, so earlier
submissions are never modified by later work.
