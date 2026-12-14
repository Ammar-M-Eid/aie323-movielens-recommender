import json,subprocess,tempfile
from pathlib import Path
from sys import executable
import numpy as np
from streamlit_app import load_project,build_training_state,simulate_profile,answer_project_question
from zipfile import ZipFile
import pandas as pd

root=Path.cwd()
node="""import fs from 'node:fs';
import {makeBonusModel,examples,presets} from './bonus_model.mjs';
const read=path=>JSON.parse(fs.readFileSync(path,'utf8'));
const model=makeBonusModel(read('recommendation_catalog.json'),read('bonus_snapshot.json'));
const questions=[...examples,'Which model has the greatest coverage?','How sparse is the train matrix?','Can you surface obscure films?',
'Which model has the best RMSE?','Find movies like Jurassic Park','Who directed Toy Story?'];
const answers=questions.map(q=>model.answer(q));
const cases=presets.map(setting=>{
  const result=model.compare(setting);
  return {setting, original:result.original.items.map(movie=>movie.id), changed:result.changed.items.map(movie=>movie.id),
    fallback:[result.original.fallback,result.changed.fallback],overlap:result.overlap,moved:result.moved};
});
console.log(JSON.stringify({questions,answers,cases}));
"""
process=subprocess.run(["node","--input-type=module","-e",node],cwd=root,check=True,capture_output=True,text=True,encoding="utf-8")
audit=json.loads(process.stdout)
sources=[a["source"] for a in audit["answers"]]
assert sources==["ranking","rating","audience","catalog","ranking","training","ranking","rating","catalog",None],sources
additional = [
    ("how many rows you have ?", "100,832", "training"),
    ("What is the row count of the dataset?", "100,832", "training"),
    ("How big is the dataset?", "100,832", "training"),
    ("What is the total number of observations?", "100,832", "training"),
    ("What is the training set size?", "80,894", "training"),
    ("How many records are in the test set?", "19,938", "rating"),
    ("how many train rows?", "80,894", "training"),
    ("held-out sample size?", "19,938", "rating"),

    ("What is the RMSE for Item CF?", "Item CF", "rating"),
    ("What is the NDCG for User CF?", "User CF", "ranking"),
    ("How many movies are in the catalog?", "9,737", "training"),
    ("How many planets are there?", "don’t have project evidence", None),
    ("What was the lowest Precision?", "had the lowest", "ranking"),
]
node_extra = node.split("const questions=", 1)[0] + (
    "const requests=" + json.dumps([case[0] for case in additional]) +
    "; console.log(JSON.stringify(requests.map(q=>model.answer(q))));"
)
extra_run = subprocess.run(["node","--input-type=module","-e",node_extra],cwd=root,check=True,capture_output=True,text=True,encoding="utf-8")
for (_,expected,source),result in zip(additional,json.loads(extra_run.stdout),strict=True):
    assert result["source"] == source and expected in result["text"], result

movies,genre,tags,train,_=load_project(root)
state=build_training_state(train,movies,genre,tags)
with ZipFile(root/"Phase5_Deliverables.zip") as z:
    ranks=pd.read_csv(z.open("results/phase5_ranking_benchmark.csv"))
    rating=pd.read_csv(z.open("results/phase5_rating_benchmark.csv"))
groups=pd.read_csv("user_clusters.csv")
for question, expected, _ in additional[:8]:
    response = answer_project_question(question, ranks, rating, groups, state, movies)
    assert expected in response, (question, response)
winners=(ranks.loc[ranks.ndcg.idxmax()],rating.loc[rating.rmse.idxmin()])
assert winners[0].model in audit["answers"][0]["text"] and f"{winners[0].ndcg:.4f}" in audit["answers"][0]["text"]
assert winners[1].model in audit["answers"][1]["text"] and f"{winners[1].rmse:.4f}" in audit["answers"][1]["text"]
for label,count in groups.cluster_name.value_counts().items():
    assert f"{label}: {count} viewers" in audit["answers"][2]["text"]
assert "Jurassic Park (1993)" in audit["answers"][8]["text"]
for idx in (0,1,2,3,4,5,7,8,9):
    reply=answer_project_question(audit["questions"][idx],ranks,rating,groups,state,movies)
    if idx in (0,1,7):
        assert (winners[0].model if idx==0 else winners[1].model) in reply
    if idx==8: assert "Jurassic Park (1993)" in reply
    if idx==9: assert "don’t have project evidence" in reply
for i,case in enumerate(audit["cases"],1):
    p=case["setting"]
    pos=state["items"].get_indexer(p["ids"]).tolist()
    for j,cut in enumerate(("before","after")):
        columns="tfidf" if p["sources"][j]=="tags" else "genres"
        choices,fallback=simulate_profile(state,pos,p[cut],columns)
        expected=[int(state["items"][idx]) for idx in choices]
        actual=case["original" if j==0 else "changed"]
        assert actual==expected,(i,j,actual,expected)
        assert fallback == case["fallback"][j]
        assert set(p["ids"]).isdisjoint(actual)
    print(f"Scenario {i}: {case['overlap']}/10 shared, {case['moved']} shared titles moved; fallback={case['fallback']}")
    assert case["original"]!=case["changed"]
print("Verified questions against the actual Phase 5 tables and model, and both implementations match for all three scenarios.")
