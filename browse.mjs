const element = id => document.getElementById(id);

async function openQuickRecommender() {
  const response = await fetch("./recommendation_catalog.json");
  if (!response.ok) throw new Error("Catalog unavailable");
  const { movies, genres } = await response.json();
  const catalog = movies.map(([id,title,mask,count])=>({
    id,title,count,search:title.toLowerCase(),
    flags:genres.flatMap((_,i)=>mask&(1<<i)?[i]:[]),
  }));
  const byId=new Map(catalog.map(movie=>[movie.id,movie]));
  const ratings=new Map();
  const search=element("search"), list=element("matches"), status=element("status");
  const resultHeading=element("result-title"), resultNote=element("result-note"), results=element("movies");
  search.disabled=false;
  let mode="similar", selected=byId.get(1), matches=[], active=-1;

  function closeOptions() {
    list.hidden=true;
    search.setAttribute("aria-expanded","false");
    search.removeAttribute("aria-activedescendant");
    active=-1;
  }

  function showOptions() {
    const query=search.value.trim().toLowerCase();
    closeOptions();
    if(!query) return;
    matches=catalog.filter(movie=>movie.search.includes(query))
      .sort((a,b)=>Number(b.search.startsWith(query))-Number(a.search.startsWith(query)) ||
                    b.count-a.count || a.id-b.id).slice(0,8);
    list.replaceChildren(...matches.map((movie,i)=>{
      const row=document.createElement("li");
      row.id="movie-option-"+i;
      row.setAttribute("role","option");
      row.setAttribute("aria-selected","false");
      row.textContent=movie.title+(mode==="personal"&&ratings.has(movie.id)?" · Already added":"");
      row.addEventListener("mousedown",event=>event.preventDefault());
      row.addEventListener("click",()=>choose(movie));
      return row;
    }));
    status.textContent=matches.length?"":"No titles matched. Try a shorter search.";
    list.hidden=!matches.length;
    search.setAttribute("aria-expanded",String(Boolean(matches.length)));
  }

  function renderResults(seeds, excluded, heading) {
    const profile=genres.map(()=>0);
    for(const [movie,weight] of seeds){
      if(!movie.flags.length) continue;
      const unitWeight=weight/Math.sqrt(movie.flags.length);
      for(const flag of movie.flags) profile[flag]+=unitWeight;
    }
    const hasProfile=profile.some(Boolean);
    const ranked=catalog.filter(movie=>!excluded.has(movie.id)).map(movie=>{
      const shared=movie.flags.filter(flag=>profile[flag]>0);
      const score=shared.length?shared.reduce((sum,flag)=>sum+profile[flag],0)/Math.sqrt(movie.flags.length):0;
      return {movie,shared,score};
    }).sort((a,b)=>b.score-a.score || b.movie.count-a.movie.count || a.movie.id-b.movie.id).slice(0,10);
    resultHeading.textContent=heading;
    resultNote.textContent=!hasProfile?"Showing popular movies because there are no usable favorites yet.":
      mode==="similar"?"Ranked by shared genres. Popular picks fill any gaps.":"Ranked by genres from movies you rated 3.5 stars or higher.";
    results.replaceChildren(...ranked.map(({movie,shared},i)=>{
      const row=document.createElement("li");
      const rank=document.createElement("span");
      rank.className="rank"; rank.textContent=(i+1).toString().padStart(2,"0"); rank.setAttribute("aria-hidden","true");
      const info=document.createElement("div"), name=document.createElement("strong"), reason=document.createElement("p");
      name.textContent=movie.title;
      reason.className="reason";
      reason.textContent=shared.length?"Shared genres · "+shared.map(flag=>genres[flag]).join(", "):"Popular pick";
      info.append(name,reason);
      row.append(rank,info);
      return row;
    }));
  }

  function refresh() {
    if(mode==="similar"){
      renderResults([[selected,1]],new Set([selected.id]),"More like "+selected.title);
      return;
    }
    if(!ratings.size){
      resultHeading.textContent="Your recommendations";
      resultNote.textContent="Search for a movie to start your profile.";
      results.replaceChildren();
      return;
    }
    const entries=[...ratings];
    const seeds=entries.filter(([,value])=>value>=3.5).map(([id,value])=>[byId.get(id),value-2.5]);
    renderResults(seeds,new Set(ratings.keys()),"Your recommendations");
  }

  function renderRatings() {
    element("rating-rows").replaceChildren(...Array.from(ratings,([id,stars])=>{
      const row=document.createElement("div"), label=document.createElement("label");
      const movie=byId.get(id), select=document.createElement("select"), remove=document.createElement("button");
      row.className="rating-row"; select.id="stars-"+id; label.htmlFor=select.id; label.textContent=movie.title;
      for(let i=1;i<=10;i++) select.add(new Option((i/2).toFixed(1)+" ★",String(i/2)));
      select.value=String(stars);
      select.addEventListener("change",()=>{ ratings.set(id,Number(select.value)); refresh(); status.textContent="Recommendations updated."; });
      remove.className="icon-button"; remove.type="button"; remove.textContent="×"; remove.setAttribute("aria-label","Remove "+movie.title);
      remove.addEventListener("click",()=>{
        ratings.delete(id); status.textContent="Removed "+movie.title+".";
        renderRatings(); refresh(); search.focus({preventScroll:true});
      });
      row.append(label,select,remove);
      return row;
    }));
  }

  function choose(movie) {
    closeOptions();
    if(mode==="similar"){
      selected=movie; search.value=movie.title;
      status.textContent="Showing matches for "+movie.title+".";
    } else {
      if(ratings.has(movie.id)){ status.textContent="That movie is already in your profile."; return; }
      if(ratings.size===5){ status.textContent="Remove a movie before adding another."; return; }
      ratings.set(movie.id,4); search.value="";
      status.textContent="Added "+movie.title+" at 4 stars. You can change that rating below.";
      renderRatings();
    }
    refresh();
    search.focus({preventScroll:true});
  }

  function setMode(value) {
    mode=value;
    const isPersonal=mode==="personal";
    element("similar").setAttribute("aria-pressed",String(!isPersonal));
    element("personal").setAttribute("aria-pressed",String(isPersonal));
    element("ratings").hidden=!isPersonal;
    search.value=""; closeOptions(); status.textContent="";
    search.placeholder=isPersonal?"Search for a movie to add":"Try Toy Story or 1995";
    refresh();
  }

  search.addEventListener("input", showOptions);
  search.addEventListener("blur", closeOptions);
  search.addEventListener("keydown", event=>{
    if(event.key==="Escape"){ closeOptions(); return; }
    if(event.key==="Tab") return;
    if(["ArrowDown","ArrowUp"].includes(event.key)){
      event.preventDefault();
      if(list.hidden) showOptions();
      if(list.hidden) return;
      const delta=event.key==="ArrowDown"?1:-1;
      active=active===-1?(delta===1?0:matches.length-1):(active+delta+matches.length)%matches.length;
      const option=list.children[active];
      [...list.children].forEach((row,i)=>row.setAttribute("aria-selected",String(i===active)));
      search.setAttribute("aria-activedescendant",option.id);
      option.scrollIntoView({block:"nearest"});
    }
    if(event.key==="Enter"&&!list.hidden){
      event.preventDefault();
      choose(matches[Math.max(0,active)]);
    }
  });
  element("similar").addEventListener("click",()=>setMode("similar"));
  element("personal").addEventListener("click",()=>setMode("personal"));
  status.textContent="";
  refresh();
}

async function openFullDashboard() {
  document.body.classList.add("full");
  element("quick").hidden = true;
  element("full").hidden = false;
  element("quick-styles").remove();
  const stylesheet = document.createElement("link");
  stylesheet.rel = "stylesheet";
  stylesheet.href = "https://cdn.jsdelivr.net/npm/@stlite/browser@1.14.0/build/stlite.css";
  document.head.append(stylesheet);
  const names = ["streamlit_app.py", "Data mining.zip", "Phase5_Deliverables.zip", "user_clusters.csv"];
  try {
    const { mount } = await import("https://cdn.jsdelivr.net/npm/@stlite/browser@1.14.0/build/stlite.js");
    mount({
      entrypoint: "streamlit_app.py",
      prebuiltPackageNames: [
        "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl",
        "altair", "packaging", "pillow", "protobuf", "pyarrow",
        "typing-extensions", "starlette", "anyio", "pyodide-http",
      ],
      requirements: [
        "https://files.pythonhosted.org/packages/f5/0e/090c52b122d8ec5fa37942c1410fea9cf04ce98bca0c84dde7f0aa11594d/python_multipart-0.0.34-py3-none-any.whl",
        "https://files.pythonhosted.org/packages/04/96/92447566d16df59b2a776c0fb82dbc4d9e07cd95062562af01e408583fc4/itsdangerous-2.2.0-py3-none-any.whl",
      ],
      files: Object.fromEntries(names.map(name => [name, {
        url: new URL(name === "streamlit_app.py" ? name + "?view=ux2" : name, document.baseURI).href,
      }])),
    }, element("streamlit"));
  } catch {
    element("streamlit").textContent = "The full dashboard could not start. You can still use quick recommendations or follow the repository’s local setup.";
  }
}

if (new URLSearchParams(location.search).has("full")) {
  openFullDashboard();
} else {
  openQuickRecommender().catch(() => {
    element("status").textContent = "The movie catalog could not be loaded. Reload to try again.";
  });
}
