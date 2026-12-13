# Movie Recommendation and Audience Mining

AIE323 Data Mining · Guided Project 5 · Alamein International University

The project combines an exploratory MovieLens study, user and item collaborative filtering, genre and tag profiles, K-means segmentation, a validation-tuned hybrid, and an interactive Streamlit app.

## Open the deployed app

[MovieLens Recommender](https://ammar-m-eid.github.io/aie323-movielens-recommender/) runs on GitHub Pages through Stlite. Allow time for the first visit to download Python, its libraries, and the MovieLens data. Recommendations are computed in the browser from the same training data and model code used locally.

## Run on your computer

Keep the originals together in the project folder. Use Python 3.12. Install the dependencies and start JupyterLab from that folder.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. For the analysis notebook, install JupyterLab separately and open `Phase5_Evaluation_Tuning_Limitations.ipynb` from the Phase 5 archive. If you extract it, place it in the project folder or one level below.

- **Similar to a movie** matches genre and tag profiles, with a genre-only option.
- **Use my ratings** combines the feature vectors of the selected movies rated at least 3.5 stars. If all ratings are below 3.5 stars, it shows popular unseen titles.
- **MovieLens user history** scores unseen titles using collaborative, content or popularity models. These are anonymous dataset profiles.
- **Audience segments** shows the cluster sizes and preference profiles. **Model evaluation** displays the measured held-out scores.

## Reproduce the analysis

1. **EDA**. Open `Movie_Recommendation_EDA_final.ipynb` in the project folder. All 12 visualizations read the supplied archive.
2. **Preprocessing**. The original `dataset prep.ipynb` and the GroupLens files are inside `Data mining.zip`. For a clean rebuild, extract that archive into a scratch folder and run the preparation notebook from its data directory. The supplied preprocessing artifacts already include the prepared split, sparse matrices, encoded movie features, and scaled/reduced user features.
3. **Model development**. The original collaborative and content/K-means notebooks read the supplied prepared artifacts. Their historic per-model checks used the outer holdout for exploratory tuning and may use different candidate/relevance rules.
4. **Final benchmark**. Open this archive's Phase 5 notebook and run the code under **Recompute the benchmark**. It uses an inner chronological validation split and the supplied outer test split. The CSV tables and figures under `results/` and `figures/` show the final comparisons.

## Main results

On 19,938 held-out movie ratings, User CF achieved the lowest RMSE (0.9191) and MAE (0.7048). Across 591 evaluable users, Hybrid CF had the highest NDCG@10 (0.1004), versus 0.0740 for popularity. Item CF reached 17.77% catalog coverage. The consolidated PDF report documents the protocol, EDA, findings and limitations.

## Week 13 submission

- [Consolidated report](MovieLens_Final_Report.pdf)
- [Presentation](MovieLens_Presentation.pptx)
- [Recorded demo](MovieLens_Demo.mp4)
- [Final evaluation notebook and results](Phase5_Deliverables.zip)

| Member | Full name | Student ID |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |
| 6 | | |

Each student should be ready to explain the complete workflow and run the demo. Use the discussion prompts in the final evaluation notebook.

## Hosting

GitHub Pages serves `index.html` from the repository root. For a server-hosted alternative on Streamlit Community Cloud, create an app from the GitHub repository, choose the main branch and use `streamlit_app.py` as the entry point. Select Python 3.12 under Advanced settings. The service installs `requirements.txt`. The application reads prepared data from `Data mining.zip`, segment labels from `user_clusters.csv` and verified metrics from `Phase5_Deliverables.zip`.

## Dataset and license

GroupLens MovieLens ml-latest-small, September 2018 release. The complete dataset license and field definitions are in `Data mining/README.txt` in the supplied data archive. The original data and transformations remain subject to those terms.

Harper, F. M., and Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19. https://doi.org/10.1145/2827872
