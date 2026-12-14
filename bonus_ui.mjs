import {makeBonusModel, examples, presets, featureLabels} from "./bonus_model.mjs?v=3";

const by=id=>document.getElementById(id);
function node(tag,value) {
  const element=document.createElement(tag);
  if(value!==undefined) element.textContent=value;
  return element;
}
const repository="https://github.com/Ammar-M-Eid/aie323-movielens-recommender";
const sources={
  rating:["Phase 5 rating benchmark","Held-out predictions from the final rating comparison.","/blob/main/Phase5_Deliverables.zip"],
  ranking:["Phase 5 ranking benchmark","Top-ten evaluation on the supplied held-out comparison.","/blob/main/Phase5_Deliverables.zip"],
  audience:["Audience cluster summary","Counts come from the original team K-means profiles.","/blob/main/kmeans_cluster_summary.csv"],
  catalog:["Final modeling notebook","Matches are computed from the fitted genre and tag vectors.","/blob/main/Phase5_Deliverables.zip"],
  training:["Prepared MovieLens dataset","Counts come from the prepared training and held-out rating files.","/blob/main/Data%20mining.zip"],
};
const panels={
  assistant:["Ask MovieLens","Explore the dataset, compare model results, or ask for movies like a title you know."],
  "what-if":["What-if lab","Change the ratings or features and see how the two top-ten lists compare."],
};
function tabFromLocation() {
  return location.hash==="#what-if"?"what-if":"assistant";
}
function renderRoute() {
  const page=tabFromLocation(), [title,description]=panels[page];
  document.title=title+" · MovieLens";
  by("page-title").textContent=title;
  by("page-description").textContent=description;
  for(const id of Object.keys(panels)){
    const active=id===page;
    by(id+"-view").hidden=!active;
    if(active) by("nav-"+id).setAttribute("aria-current","page");
    else by("nav-"+id).removeAttribute("aria-current");
  }
}
window.addEventListener("hashchange",renderRoute);
renderRoute();

async function loadJson(path) {
  const response=await fetch(path);
  if(!response.ok) throw new Error("Project data unavailable");
  return response.json();
}

function attachAssistant(model) {
  function showAnswer(question) {
    const result=model.answer(question);
    by("question").value=question;
    by("question-shown").textContent=question;
    by("answer").textContent=result.text;
    by("answer-wait").hidden=true;
    by("answer-box").hidden=false;
    const evidence=by("evidence-box");
    evidence.open=false;
    evidence.hidden=!result.source;
    if(result.source){
      const [label,note,path]=sources[result.source];
      by("evidence-note").textContent=note;
      by("evidence").textContent=label;
      by("evidence").href=repository+path;
    }
  }
  const labels=["Best ranking model","Lowest rating error","Audience groups","Movies like Toy Story"];
  examples.forEach((question,i)=>{
    const button=node("button",labels[i]);
    button.className="action";
    button.type="button";
    button.addEventListener("click",()=>showAnswer(question));
    by("examples").append(button);
  });
  by("question-form").addEventListener("submit",event=>{
    event.preventDefault();
    showAnswer(by("question").value.trim());
  });
}

function addSelect(parent,labelText,id,values) {
  const field=node("div"), label=node("label",labelText), select=node("select");
  field.className="field";
  label.htmlFor=id; select.id=id;
  for(const [value,label] of values) select.add(new Option(label,value));
  field.append(label,select);
  parent.append(field);
}

function recommendationList(result,title,source,ratings) {
  const section=node("section");
  const method=result.fallback?"Popular movies":featureLabels[source];
  const caption=node("p",method+" · "+ratings.map(value=>value.toFixed(1)).join(" and ")+" stars");
  section.className="ranking-box"; caption.className="section-note";
  const list=node("ol");
  for(const movie of result.items) list.append(node("li",movie.title));
  section.append(node("h3",title),caption,list);
  return section;
}

function genreChart(genres,mixes) {
  const labels=genres.map((genre,i)=>[genre,mixes[0][i],mixes[1][i]])
    .filter(([,a,b])=>a+b).sort((a,b)=>b[1]+b[2]-a[1]-a[2]).slice(0,6);
  by("genre-chart").replaceChildren(...labels.map(([genre,before,after])=>{
    const row=node("div"), tracks=node("div"), counts=node("span",before+" / "+after);
    row.className="genre-row"; tracks.className="tracks"; counts.className="counts";
    tracks.setAttribute("aria-hidden","true");
    counts.setAttribute("aria-label","Original "+before+", what-if "+after);
    for(const [i,count] of [before,after].entries()){
      const track=node("div"), bar=node("div");
      track.className="track"; bar.className=i?"bar alt":"bar"; bar.style.width=(count*10)+"%";
      track.append(bar); tracks.append(track);
    }
    row.append(node("span",genre),tracks,counts);
    return row;
  }));
}

function attachSimulator(model) {
  const titleKey=title=>title.trim().toLowerCase();
  const titleIds=new Map(model.movies.map(movie=>[titleKey(movie.title),movie.id]));
  const options=document.createDocumentFragment();
  for(const movie of [...model.movies].sort((a,b)=>a.title.localeCompare(b.title))) options.append(new Option(movie.title));
  by("movie-options").append(options);
  const stars=Array.from({length:10},(_,i)=>[(i+1)/2,((i+1)/2).toFixed(1)+" stars"]);
  const settings=by("settings");
  for(const [i,label] of ["Original","What-if"].entries()){
    const fieldset=node("fieldset");
    fieldset.append(node("legend",label));
    const fields=node("div"); fields.className="paired";
    addSelect(fields,"Movie 1","set-"+i+"-stars-0",stars);
    addSelect(fields,"Movie 2","set-"+i+"-stars-1",stars);
    fieldset.append(fields);
    addSelect(fieldset,"Features","set-"+i+"-features",Object.entries(featureLabels));
    settings.append(fieldset);
  }
  presets.forEach((preset,i)=>by("preset").add(new Option(preset.label,i)));
  function render() {
    by("validation").textContent="";
    try {
      const setting={
        ids:[0,1].map(i=>titleIds.get(titleKey(by("movie-"+i).value))),
        before:[0,1].map(i=>Number(by("set-0-stars-"+i).value)),
        after:[0,1].map(i=>Number(by("set-1-stars-"+i).value)),
        sources:[by("set-0-features").value,by("set-1-features").value],
      };
      if(setting.ids.some(id=>id===undefined)) throw new Error("Choose a title from the catalog suggestions.");
      if(setting.ids[0]===setting.ids[1]) throw new Error("Choose two different movies.");
      const result=model.compare(setting);
      by("profile-summary").textContent="Comparing "+setting.ids.map(id=>model.byId.get(id).title).join(" and ")+". Ratings below are listed in that order.";
      by("shared").textContent=result.overlap+" / 10";
      by("new").textContent=10-result.overlap;
      by("moved").textContent=result.moved;
      const preset=presets[Number(by("preset").value)];
      const originalPreset=["ids","before","after","sources"].every(key=>JSON.stringify(setting[key])===JSON.stringify(preset[key]));
      by("interpretation").textContent=originalPreset?preset.explanation:
        result.overlap===10&&!result.moved?"These settings produced the same ranked top ten.":
        result.original.fallback!==result.changed.fallback?"The change switched between content matches and popular movies.":
        result.overlap===10?"The two lists contain the same movies in a different order.":
        "New titles enter the what-if list. Shared titles can also change rank.";
      by("lists").replaceChildren(recommendationList(result.original,"Original",setting.sources[0],setting.before),
                                    recommendationList(result.changed,"What-if",setting.sources[1],setting.after));
      genreChart(model.genres,result.mix);
      by("comparison").hidden=false; by("invalid-results").hidden=true;
    } catch(error) {
      by("comparison").hidden=true; by("invalid-results").hidden=false;
      by("validation").textContent=error.message;
    }
  }
  function loadPreset() {
    const preset=presets[Number(by("preset").value)];
    preset.ids.forEach((id,i)=>{
      by("movie-"+i).value=model.byId.get(id).title;
      by("set-0-stars-"+i).value=preset.before[i];
      by("set-1-stars-"+i).value=preset.after[i];
    });
    by("set-0-features").value=preset.sources[0]; by("set-1-features").value=preset.sources[1];
    render();
  }
  by("preset").addEventListener("change",loadPreset);
  settings.addEventListener("change",render);
  [by("movie-0"),by("movie-1")].forEach(input=>input.addEventListener("input",render));
  loadPreset();
}

async function open() {
  const model=makeBonusModel(...await Promise.all([loadJson("./recommendation_catalog.json"),loadJson("./bonus_snapshot.json")]));
  attachAssistant(model);
  attachSimulator(model);
  by("load-state").hidden=true;
  by("workspace").hidden=false;
}
open().catch(()=>{by("load-state").textContent="The project data could not be loaded. Reload the page to try again.";});
