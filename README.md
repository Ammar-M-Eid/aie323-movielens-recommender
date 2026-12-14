# Movie Recommendation and Audience Mining

AIE323 Data Mining · Guided Project 5 · Alamein International University

The project combines an exploratory MovieLens study, user and item collaborative filtering, genre and tag profiles, K-means segmentation, a validation-tuned hybrid, and an interactive Streamlit app.

## Open the deployed app

[MovieLens Recommender](https://ammar-m-eid.github.io/aie323-movielens-recommender/) opens a quick browser interface using the project’s trained catalog genre vectors and training popularity counts. Choose a title or enter ratings to compute a real recommendation list. [Open the full Streamlit dashboard](https://ammar-m-eid.github.io/aie323-movielens-recommender/?full=1) for the additional algorithms, audience charts, and model evaluation. The dashboard also includes an Ask & what-if tab. The full dashboard downloads its Python runtime on first visit and takes longer to start.

[Open the public bonus page](https://ammar-m-eid.github.io/aie323-movielens-recommender/bonus.html) for the data assistant and what-if simulator. It loads the fitted content vectors and project evidence directly in the browser.

## Run on your computer

Keep the originals together in the project folder. Use Python 3.12. Install the dependencies and launch the app from that folder.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. For the analysis notebook, install JupyterLab separately and open `Phase5_Evaluation_Tuning_Limitations.ipynb` from the Phase 5 archive. If you extract it, place it in the project folder or one level below.

### Try the full Streamlit dashboard

1. **Find movies** opens with real matches for Toy Story. Search for another title to update the list. **Why it appears** explains genre matches, related metadata, or a popular fallback.
2. **Rate movies you’ve seen** lets you add up to five titles. Ratings of at least 3.5 stars build your preference profile. If every rating is lower, the app shows popular titles. It excludes all selected films.
3. **Audience insights** explains the team’s three viewer groups. The second chart shows what each group rates above or below its usual star rating.
4. **Compare models** explains five ranking measures, provides the full rating and ranking tables, and lets you test six methods with an anonymous sample viewer. No MovieLens account is required.
5. **Ask & what-if** answers from the project’s benchmarks, catalog, and audience groups. Two movie selections, four ratings, and the feature-source controls determine the two recommendation lists.


## Reproduce the analysis

1. **EDA**. Open `Movie_Recommendation_EDA_final.ipynb` in the project folder. All 12 visualizations read the supplied archive.
2. **Preprocessing**. The original `dataset prep.ipynb` and the GroupLens files are inside `Data mining.zip`. For a clean rebuild, extract that archive into a scratch folder and run the preparation notebook from its data directory. The supplied preprocessing artifacts already include the prepared split, sparse matrices, encoded movie features, and scaled/reduced user features.
3. **Model development**. The original collaborative and content/K-means notebooks read the supplied prepared artifacts. Their historic per-model checks used the outer holdout for exploratory tuning and may use different candidate/relevance rules.
4. **Final benchmark**. Open this archive's Phase 5 notebook and run the code under **Recompute the benchmark**. It selects settings on an inner chronological validation split and compares them on the supplied outer partition. Earlier team experiments already consulted that outer partition, so treat the final scores as a retrospective comparison. The CSV tables and figures under `results/` and `figures/` show the final comparisons.

## Main results

On 19,938 held-out movie ratings, User CF achieved the lowest RMSE (0.9191) and MAE (0.7048). Across 591 evaluable users, Hybrid CF had the highest NDCG@10 (0.1004), versus 0.0740 for popularity. Item CF reached 17.77% catalog coverage. The consolidated PDF report documents the protocol, EDA, findings and limitations.

## Rubric evidence

| Criterion | Marks | Where to find the evidence |
|---|---:|---|
| Data understanding and EDA | 4 | Report pp. 1–2 and the EDA notebook. The notebook contains 12 plots with interpretations, including distributions, popularity, correlation, time patterns and interaction sparsity. |
| Preprocessing and feature engineering | 4 | The original preparation notebook and artifacts in the data archive and report p. 3. Includes cleaning, sparse ratings, genres, TF-IDF, train-only aggregate features, scaling and feature-reduction comparison. |
| Data mining algorithms | 6 | Team development notebooks and the final benchmark. Includes user/item collaborative filtering, genre and tag profiles, popularity and mean baselines, hybrid CF and K-means. |
| Evaluation, tuning and insights | 4 | Final benchmark and report pp. 4–5. Includes validation tuning, held-out rating and ranking metrics, catalog coverage and variety, error by item support and five actionable findings. |
| Deployment | 6 | Public Streamlit app with live recommendations, input validation, explained results and interactive model and audience charts. |
| Limitations and future work | 2 | Report p. 5 and presentation. Four prioritized improvements identify a concrete implementation and an evaluation measure. |
| Report, repository and documentation | 1 | This repository and README, final PDF, notebooks, dependency list, presentation and recorded demonstration. |
| Individual understanding and discussion | 3 | Week 13 discussion. Each of the six students is assessed individually. |

**EDA chart index** — genre distribution, rating distribution, most-rated movies, highest-rated movies, mean rating by genre, ratings per user, ratings per movie, release years, rating activity over time, most-used tags, popularity versus average rating, and interaction sparsity.

## Bonus testing

The public [Ask MovieLens and compare scenarios](https://ammar-m-eid.github.io/aie323-movielens-recommender/bonus.html) page includes the natural-language assistant and what-if simulator. Both also appear in the Streamlit app. The browser assistant uses weighted intent matching on example questions, identifies named MovieLens titles, and retrieves supported project evidence. It declines out-of-scope questions and uses no external language service.

| Tested question | Answer verified against |
|---|---|
| Which model had the best ranking quality? | Phase 5 ranking CSV: **Hybrid CF**, NDCG@10 **0.1004** across **591** viewers. |
| Which model predicts star ratings most accurately? | Phase 5 rating CSV: **User CF**, RMSE **0.9191** and MAE **0.7048** across **19,938** ratings. |
| What are the audience groups like? | Original team cluster labels: **195** Active Classic & Niche, **98** Crime & Thriller, and **317** Mainstream & Modern viewers. |
| What movies match Toy Story? | Fitted genre/tag vectors: **Monsters, Inc. (2001)** is the first metadata match. |

| Preset | Measured change in the top ten | Interpretation |
|---|---|---|
| Raise Toy Story from 3 to 5 stars | **0/10** shared titles | Toy Story crosses the threshold and joins the profile, alongside Jurassic Park. |
| Add tags while keeping both ratings at 4 | **0/10** shared titles | The same ratings are used in a different feature space. |
| Lower Jumanji from 4 to 2 | **0/10** shared titles | Both ratings fall below 3.5, so training popularity supplies the new list. |

The simulator shows both ranked lists, shared and moved titles, and comparative genre bars. These scenario results describe model sensitivity. They do not establish causation.

Rebuild the bonus snapshot and verify both implementations:

    python export_bonus_data.py
    python verify_bonus.py

Verification requires Node.js in addition to the Python project dependencies.

## Week 13 submission

- [Consolidated report](MovieLens_Final_Report.pdf)
- [Presentation](MovieLens_Presentation.pptx)
- [Recorded demo](MovieLens_Demo.mp4)
- [Final evaluation notebook and results](Phase5_Deliverables.zip)

| Member | Full name | Student ID |
|---|---|---|
| 1 | Omar Ali Abdelhafiz Morsi | 23102382 |
| 2 | Ammar Mahmoud Eid | 23102389 |
| 3 | Mohamed Ibrahim Mohamed Aly | 23102390 |
| 4 | Haneen Wael Abdelhamed | 24100540 |
| 5 | Manar Samir Mohamed | 24100644 |
| 6 | Rodina Mahmoud Adel Ghanem | 24100549 |

Each student should be ready to explain the complete workflow and run the demo. Use the discussion prompts in the final evaluation notebook.

## Hosting

GitHub Pages serves `index.html` from the repository root. The lightweight interface reads `recommendation_catalog.json`, generated from the original genre features and training counts by the export cell in the final evaluation notebook. The `?full=1` route runs the complete Streamlit source through Stlite. For a server-hosted alternative on Streamlit Community Cloud, create an app from the GitHub repository, choose the main branch and use `streamlit_app.py` as the entry point. Select Python 3.12 under Advanced settings. The service installs `requirements.txt`. The application reads prepared data from `Data mining.zip`, segment labels from `user_clusters.csv` and verified metrics from `Phase5_Deliverables.zip`.

## Dataset and license

GroupLens MovieLens ml-latest-small, September 2018 release. The complete dataset license and field definitions are in `Data mining/README.txt` in the supplied data archive. The original data and transformations remain subject to those terms.

Harper, F. M., and Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19. https://doi.org/10.1145/2827872
