const rules = {
  rating: /\b(rmse|mae|rating (error|prediction)|predict(s|ed|ing)? (star )?ratings?|star ratings?|rating accuracy)\b/i,
  ranking: /\b(ndcg|ranking|ranked|precision|recall|best (recommender|model)|top model)\b/i,
  coverage: /\b(coverage|reach|catalog exposure|variety|diversity)\b/i,
  audience: /\b(cluster(s|ing)?|audience|segments?|viewer groups?|silhouette)\b/i,
  dataset: /\b(dataset|sparseness|sparsity|interactions|matrix|train(ing)? (rows|ratings))\b/i,
  movies: /\b(recommend|recommendations?|movies? like|films? like|similar|match(es|ing)?|related|alternatives?)\b/i,
};
export const featureLabels = { genres: "Genres", tags: "Genres and tags" };
export const examples = [
  "Which model had the best ranking quality?",
  "Which model predicts star ratings most accurately?",
  "What are the audience groups like?",
  "What movies match Toy Story?",
];
export const presets = [
  {label:"Raise Toy Story from 3 to 5 stars", ids:[1,480], before:[3,4], after:[5,4], sources:["genres","genres"],
   explanation:"Toy Story crosses the 3.5-star threshold and joins the Jurassic Park profile."},
  {label:"Add tags to the genres baseline", ids:[1,480], before:[4,4], after:[4,4], sources:["genres","tags"],
   explanation:"The same ratings are scored in a different feature space. The changed list can reflect tags as well as genres."},
  {label:"Lower Jumanji from 4 to 2 stars", ids:[2,1], before:[4,2], after:[2,2], sources:["genres","genres"],
   explanation:"Both inputs fall below 3.5 stars, so the model switches to the training-popularity fallback."},
];
const num = value => Number(value).toLocaleString("en-US");
const aliases = {
  "Hybrid CF": /\b(hybrid cf|hybrid collaborative filtering|the hybrid)\b/i,
  "User CF": /\b(user cf|user.based collaborative filtering|similar viewers)\b/i,
  "Item CF": /\b(item cf|item.based collaborative filtering)\b/i,
  "Popularity": /\b(popularity|most.rated movies)\b/i,
  "Genre profile": /\b(genre profile|genres.only)\b/i,
  "Genre + tag TF-IDF": /\b(tf.idf|genres and tags)\b/i,
  "Global mean": /\b(global mean)\b/i,
  "User mean": /\b(user mean)\b/i,
  "Item mean": /\b(item mean)\b/i,
};
const normalize = text => text.normalize("NFKD").toLowerCase().replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9]+/g," ").trim();

const trainingQuestions = {
  rating:["estimates stars with smallest error","predict user scores with minimal root mean square error","accurate star prediction"],
  ranking:["which algorithm puts relevant results first","best ordered recommendation list","evidence for finding useful suggestions first"],
  coverage:["surface obscure films from more of the catalogue","show a wider portion of the film catalogue","reach long tail titles"],
  audience:["groups of viewers based on preferences","identify patterns in viewing behaviour","meaning of the three segments"],
  dataset:["size of the fitting sample","distribution of observed rating events","how sparse is the table of user feedback"],
};
const ignore=new Set("is was the a an for of to a in with from do does which what how can it by on this that can you model models".split(" "));
const terms=text=>normalize(text).split(" ").filter(term=>term.length>1 && !ignore.has(term));
const examplesVectors=Object.entries(trainingQuestions).flatMap(([intent,questions])=>questions.map(question=>({intent,terms:new Set(terms(question))})));
const vocabulary=[...new Set(examplesVectors.flatMap(row=>[...row.terms]))];
const idf=new Map(vocabulary.map(term=>[
  term, 1+Math.log((examplesVectors.length+1)/(1+examplesVectors.filter(row=>row.terms.has(term)).length)),
]));
const lengthOf=tokens=>Math.hypot(...[...tokens].map(term=>idf.get(term)));
function retrieveIntent(question){
  const query=new Set(terms(question).filter(term=>idf.has(term)));
  if(query.size<2) return null;
  const norm=lengthOf(query);
  const scores=new Map();
  for(const {intent,terms:seed} of examplesVectors){
    const score=[...query].reduce((sum,term)=>sum+(seed.has(term)?idf.get(term)**2:0),0)/(norm*lengthOf(seed));
    scores.set(intent,Math.max(score,scores.get(intent)||0));
  }
  const [best,second]=[...scores].sort((a,b)=>b[1]-a[1]);
  return best[1]>=.55 && best[1]-second[1]>=.09?best[0]:null;
}


export function makeBonusModel(catalog, snapshot) {
  if (catalog.movies.length !== snapshot.tfidf.length || catalog.movies.length !== snapshot.fit.movies ||
      catalog.movies.some(([id], i) => id !== snapshot.tfidf[i][0])) {
    throw new Error("The catalog and model are different versions.");
  }
  const movies = catalog.movies.map(([id, title, mask, count], i) => {
    const genres = catalog.genres.flatMap((_, g) => mask & (1 << g) ? [g] : []);
    const vectors = {genres: genres.flatMap(g => [g, 1/Math.sqrt(genres.length)]), tags: snapshot.tfidf[i][1]};
    const short = normalize(title.replace(/\s+\(\d{4}\)\s*$/, ""));
    return {id,title,genres,count,vectors,short,normalized:normalize(title)};
  });
  const byId = new Map(movies.map(movie => [movie.id,movie]));
  function rank(selections, source, limit = 10) {
    if (!Object.hasOwn(featureLabels,source) || ![5,10].includes(limit) || !selections.length ||
        new Set(selections.map(pick => pick.id)).size !== selections.length ||
        selections.some(({id,stars}) => !byId.has(id) || !Number.isFinite(stars) || stars<.5 || stars>5 || !Number.isInteger(stars*2))) {
      throw new Error("Select different movies and enter half-star ratings from 0.5 to 5.");
    }
    const profile = new Map();
    const excluded = new Set(selections.map(pick => pick.id));
    for (const {id,stars} of selections) {
      if (stars<3.5) continue;
      const vector=byId.get(id).vectors[source];
      for (let j=0;j<vector.length;j+=2) profile.set(vector[j],(profile.get(vector[j])||0)+(stars-2.5)*vector[j+1]);
    }
    const norm=Math.hypot(...profile.values());
    const ranked=movies.filter(movie=>!excluded.has(movie.id)).map(movie=>{
      const vector=movie.vectors[source];
      let score=0;
      for (let j=0;j<vector.length;j+=2) score+=(profile.get(vector[j])||0)*vector[j+1];
      return {id:movie.id,title:movie.title,genres:movie.genres,count:movie.count, score:norm ? Math.round(score/norm*1e7)/1e7 : 0};
    });
    ranked.sort((a,b)=>b.score-a.score || b.count-a.count || a.id-b.id);
    return {items:ranked.slice(0,limit),fallback:!norm};
  }
  function findTitle(question) {
    const text=" "+normalize(question)+" ";
    const specificity=movie=>text.includes(" "+movie.normalized+" ")?movie.normalized.length:movie.short.length;
    return movies.filter(movie => (movie.normalized.length>=3 && text.includes(" "+movie.normalized+" ")) ||
                                (movie.short.length>=3 && text.includes(" "+movie.short+" ")))
      .sort((a,b)=>specificity(b)-specificity(a) || b.count-a.count || a.id-b.id)[0];
  }
  function answer(question) {
    const evidence=(text, source)=>({text,source});
    const q=question.trim();
    if (!q || q.length>240) return evidence("Enter a MovieLens question of up to 240 characters.",null);
    if (rules.movies.test(q)) {
      const movie=findTitle(q);
      if (movie) {
        const result=rank([{id:movie.id,stars:4}],"tags",5);
        if (result.fallback) return evidence(movie.title+" has no usable genre and tag features for this model. Its fallback is training popularity.","catalog");
        return evidence("The five strongest genre-and-tag matches for "+movie.title+" are "+result.items.map(item=>item.title).join("; ")+". These are metadata matches.","catalog");
      }
    }
    const askedModel=Object.entries(aliases).find(([,pattern])=>pattern.test(q))?.[0];
    const countText=normalize(q);
    const countQuestion=/\b(?:how many|number of|count of|total(?: number of)?)\s+(?:(?:distinct|cleaned|catalog|training|train|held out|test|star|rating|observed|fitting|movie|data)\s+){0,3}(rows?|records?|entries|observations?|samples?|ratings?|interactions?|films?|titles?|movies?|viewers?|users?)\b/.exec(countText);
    const sizeQuestion=/\b(?:(?:row|record|observation) count|(?:dataset|data set|(?:training|train|fitting|test|held out) (?:set|sample)|sample) size|size of (?:the )?(?:dataset|data set|(?:training|train|fitting|test|held out) set)|how (?:big|large) is (?:the |your )?(?:dataset|data set|(?:training|train|fitting|test|held out) set))\b/.test(countText);
    if(countQuestion || sizeQuestion){
      const entity=countQuestion?.[1] || "rows";
      if(/^(?:viewers?|users?)$/.test(entity))
        return evidence("There are "+num(snapshot.fit.viewers)+" viewers in the fitting matrix.","training");
      if(/^(?:films?|titles?|movies?)$/.test(entity))
        return evidence("The catalog contains "+num(snapshot.fit.movies)+" cleaned movie titles.","training");
      const training=snapshot.fit.ratings;
      const test=snapshot.rating[0].test_ratings;
      if(/\b(?:test|testing|held out|holdout)\b/.test(countText))
        return evidence("The held-out test set has "+num(test)+" rating rows.","rating");
      if(/\b(?:train|training|fitting|fit)\b/.test(countText))
        return evidence("The training set has "+num(training)+" observed rating rows.","training");
      return evidence("The cleaned ratings dataset has "+num(training+test)+" rows: "+
        num(training)+" training rows and "+num(test)+" held-out test rows.","training");
    }
    if(/\b(how many|number of)\b/i.test(q) && !rules.audience.test(q) && !rules.dataset.test(q)){
      return evidence("I don’t have project evidence for that count. Try asking how many movies, viewers, or ratings are in MovieLens.",null);
    }
    const explicit=["rating","coverage","ranking","audience","dataset"].find(intent=>rules[intent].test(q));
    const intent=explicit || retrieveIntent(q);
    if (intent==="rating") {
      const metric=/mae/i.test(q) && !/rmse/i.test(q)?"mae":"rmse";
      const high=/\b(highest|worst|largest)\b/i.test(q);
      const chosen=snapshot.rating.find(row=>row.model===askedModel);
      if(askedModel&&!chosen) return evidence(askedModel+" has no measured star-rating error in this project’s benchmark.",null);
      const best=chosen||[...snapshot.rating].sort((a,b)=>high?b[metric]-a[metric]:a[metric]-b[metric])[0];
      const other=metric==="rmse"?"mae":"rmse";
      const lead=chosen?"has held-out ":"has the "+(high?"highest":"lowest")+" held-out ";
      return evidence(best.model+" "+lead+metric.toUpperCase()+" ("+best[metric].toFixed(4)+
        "). Its "+other.toUpperCase()+" is "+best[other].toFixed(4)+" across "+num(best.test_ratings)+" test ratings. Lower values indicate smaller star-prediction errors.","rating");
    }
    if (intent==="coverage" || intent==="ranking") {
      const metric=intent==="coverage"?(/(variety|diversity)/i.test(q)?"genre_distance":"coverage_pct"):
        /precision/i.test(q)?"precision":/recall/i.test(q)?"recall":"ndcg";
      const chosen=snapshot.ranking.find(row=>row.model===askedModel);
      if(askedModel&&!chosen) return evidence(askedModel+" has no measured ranking result in this project’s benchmark.",null);
      const lowest=/\b(lowest|worst|smallest)\b/i.test(q);
      const best=chosen||[...snapshot.ranking].sort((a,b)=>lowest?a[metric]-b[metric]:b[metric]-a[metric])[0];
      const label=({precision:"Precision@10",recall:"Recall@10",ndcg:"NDCG@10",coverage_pct:"catalog coverage",genre_distance:"mean genre distance"})[metric];
      const value=metric==="coverage_pct"?best[metric].toFixed(2)+"%":best[metric].toFixed(4);
      const verb=chosen?"recorded":lowest?"had the lowest "+label+" at":"led "+label+" at";
      const score=chosen?label+" of "+value:value;
      return evidence(best.model+" "+verb+" "+score+" across "+num(best.users)+" evaluable viewers. This is a retrospective benchmark.","ranking");
    }
    if (intent==="audience") {
      return evidence(snapshot.audience.length+" audience groups. "+snapshot.audience.map(group=>group.cluster_name+": "+num(group.viewers)+" viewers").join("; ")+
        ". The silhouette score was "+snapshot.fit.silhouette.toFixed(3)+", indicating weak separation between groups.","audience");
    }
    if (intent==="dataset") {
      if (/\b(test|held.out)\b/i.test(q) && /ratings?|interactions?/i.test(q)) {
        return evidence("The rating benchmark evaluates "+num(snapshot.rating[0].test_ratings)+" held-out interactions.","rating");
      }
      return evidence("The fitting matrix contains "+num(snapshot.fit.viewers)+" viewers, "+num(snapshot.fit.movies)+" catalog titles and "+
        num(snapshot.fit.ratings)+" observed ratings. "+snapshot.fit.sparsity_pct.toFixed(2)+"% of the matrix is unobserved.","training");
    }
    if (rules.movies.test(q)) return evidence("Include a title from the MovieLens catalog, such as “What movies match Toy Story?”",null);
    return evidence("I don’t have project evidence for that question. Ask about a benchmark metric, audience group, dataset size, or a named movie.",null);
  }
  function compare(setting) {
    const makePicks=values=>setting.ids.map((id,i)=>({id,stars:values[i]}));
    const original=rank(makePicks(setting.before),setting.sources[0]);
    const changed=rank(makePicks(setting.after),setting.sources[1]);
    const oldRanks=new Map(original.items.map((movie,i)=>[movie.id,i]));
    const overlap=changed.items.filter(movie=>oldRanks.has(movie.id)).length;
    const moved=changed.items.filter((movie,i)=>oldRanks.has(movie.id) && oldRanks.get(movie.id)!==i).length;
    const mix=[original,changed].map(result=>catalog.genres.map((_,i)=>result.items.filter(movie=>movie.genres.includes(i)).length));
    return {original,changed,overlap,moved,mix};
  }
  return {movies,genres:catalog.genres,byId,answer,compare,rank};
}
