(() => {
  "use strict";
  const channels = ["mini1", "mini2", "mini3", "mini4"];
  const validLoss = loss => Number.isFinite(loss) && loss >= 0;

  // MINI verdicts use different rules. These raw corpus averages include all
  // sampled bytes, including those omitted from a Horizon deficit calculation.
  function seriesFor(sources) {
    return channels.map(key => {
      const source = sources.find(s => s.key === key);
      const points = [];
      const winners = new Map();
      for (const r of source?.dashboard?.history || []) {
        if (r.verdict !== "accepted" || r.publication_disposition !== "winner"
            || !r.challenger_digest || r.loss_unit !== "bits/byte"
            || !validLoss(r.avg_challenger_loss) || r.early_stopped
            || (r.n_sequences_evaluated != null && r.n_sequences_evaluated < r.n_sequences)) continue;
        winners.set(r.challenger_digest, r);
      }
      // Only a published reign establishes a crown. Rejected challenges and
      // repeat measurements of the same incumbent add no points.
      const seen = new Set();
      for (const king of source?.dashboard?.king_chain || []) {
        const win = winners.get(king.model_digest);
        const time = Date.parse(king.crowned_at);
        if (!win || !(king.reign_number > 0) || !Number.isFinite(time) || seen.has(king.reign_number)) continue;
        seen.add(king.reign_number);
        points.push({
          time, uid: king.uid, reign: king.reign_number, docs: win.n_sequences,
          loss: win.avg_challenger_loss
        });
      }
      points.sort((a,b) => a.time - b.time);
      return {key, points, failed: !!source?.failed, loading: !source?.dashboard};
    });
  }

  function tickSize(range) {
    const step = range / 8;
    const power = 10 ** Math.floor(Math.log10(step));
    return [1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10].find(n => n * power >= step) * power;
  }

  function bounds(points, fullScale = false) {
    const from = points[0].time, to = points.at(-1).time;
    const min = Math.min(...points.map(p => p.loss));
    const max = Math.max(...points.map(p => p.loss));
    // Keep early high losses above the grid. Leave at least half a tick
    // below the lowest loss as new kings arrive.
    const cap = 1.1;
    const high = fullScale || min >= cap ? Math.max(cap, max) : cap;
    const tick = tickSize(Math.max(0.1, high - min));
    const upper = high === cap ? cap : Math.ceil(high / tick - 1e-9) * tick;
    const steps = Math.ceil((upper - min) / tick + 0.5);
    return {
      start: from === to ? from - 1800000 : from,
      end: from === to ? to + 1800000 : to,
      low: Math.max(0, Number((upper - steps * tick).toPrecision(10))),
      high: Number(upper.toPrecision(10)), tick
    };
  }

  // Fit labels in the right margin without moving their horizontal guides.
  function labelLevels(levels, top, bottom, gap) {
    const result = [];
    for (let i = 0; i < levels.length; i++) {
      let target = levels[i];
      for (let j=i+1; j<levels.length; j++) {
        target = Math.min(target, (levels[i] + levels[j] - (j-i)*gap)/2);
      }
      result.push(Math.min(bottom - (levels.length-1-i)*gap,
        Math.max(target, i ? result[i-1]+gap : top)));
    }
    return result;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {seriesFor, bounds, labelLevels};
    return;
  }

  const get = name => document.getElementById("mini-loss-" + name);
  const svg = get("chart"), legend = get("legend"), tip = get("tip"), zoom = get("zoom");
  const day = new Intl.DateTimeFormat("en-GB", {timeZone:"UTC", month:"short", day:"2-digit"});
  const clock = new Intl.DateTimeFormat("en-GB", {timeZone:"UTC", hour:"2-digit", minute:"2-digit"});
  const format = time => day.format(time) + " " + clock.format(time);
  const score = loss => loss.toFixed(5);
  let series = [], signature = "", fullScale = false, previousWidth = 0;
  let markers = [], active, cursor, pinned = null;

  function highlight(key) {
    for (const element of svg.querySelectorAll("[data-mini]")) {
      element.classList.toggle("subdued", !!key && element.dataset.mini !== key);
    }
    for (const button of legend.children) {
      button.setAttribute("aria-pressed", String(button.dataset.mini === pinned));
    }
  }

  function shape(tag, attrs, value, parent = svg) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attrs)) element.setAttribute(k, v);
    if (value != null) element.textContent = value;
    parent.append(element);
    return element;
  }
  function hide() {
    active?.classList.remove("selected");
    active = null;
    highlight(pinned);
    tip.hidden = true;
    if (cursor) cursor.setAttribute("visibility", "hidden");
  }
  function show(marker) {
    if (active === marker.element) return;
    hide();
    active = marker.element;
    highlight(marker.key);
    active.classList.add("selected");
    cursor.setAttribute("x1", marker.x);
    cursor.setAttribute("x2", marker.x);
    cursor.setAttribute("visibility", "visible");
    const title = document.createElement("strong");
    title.textContent = marker.title;
    tip.style.setProperty("--series", marker.color);
    tip.replaceChildren(title, document.createTextNode(marker.detail));
    tip.hidden = false;
    const maxX = svg.clientWidth - tip.offsetWidth;
    const left = marker.x + 14 < maxX ? marker.x + 14 : marker.x - tip.offsetWidth - 14;
    tip.style.left = Math.max(0, Math.min(maxX,left)) + "px";
    tip.style.top = Math.max(0, Math.min(marker.y - tip.offsetHeight / 2,
      svg.clientHeight - tip.offsetHeight)) + "px";
  }
  function nearest(event) {
    const rect = svg.getBoundingClientRect();
    let closest, distance = 25;
    for (const m of markers) {
      if (pinned && m.key !== pinned) continue;
      const d = Math.hypot(event.clientX - rect.left - m.x, event.clientY - rect.top - m.y);
      if (d < distance) { distance = d; closest = m; }
    }
    if (closest) show(closest);
    else hide();
  }
  svg.addEventListener("pointermove", nearest);
  svg.addEventListener("pointerdown", nearest);
  svg.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") hide(); });
  svg.addEventListener("keydown", e => { if (e.key === "Escape") hide(); });
  svg.addEventListener("focusout", hide);
  document.addEventListener("pointerdown", e => { if (!svg.contains(e.target)) hide(); });
  zoom.onclick = () => { fullScale = !fullScale; render(); };

  function render() {
    hide();
    markers = [];
    svg.replaceChildren();
    legend.replaceChildren();
    const width = svg.clientWidth, height = svg.clientHeight;
    previousWidth = width;
    if (!series.some(s => s.key === pinned && s.points.length)) pinned = null;
    for (const s of series) {
      const latest = s.points.at(-1);
      const item = document.createElement("button"), name = document.createElement("strong");
      const reign = document.createElement("span"), stamp = document.createElement("small");
      item.type = "button";
      item.disabled = !latest;
      item.dataset.mini = s.key;
      item.style.setProperty("--series", "var(--" + s.key + ")");
      name.textContent = s.key.toUpperCase();
      reign.textContent = latest ? "#" + latest.reign + " · UID " + latest.uid : "—";
      stamp.textContent = s.failed ? "STALE" : latest ? format(latest.time) : s.loading ? "LOADING" : "NO KINGS";
      item.title = "Highlight " + name.textContent + (latest ? " · " + score(latest.loss) + " BPB" : "");
      item.append(name,reign,stamp);
      item.onclick = () => {
        pinned = pinned === s.key ? null : s.key;
        highlight(pinned);
      };
      item.onpointerenter = e => { if (e.pointerType === "mouse") highlight(s.key); };
      item.onpointerleave = () => highlight(pinned);
      legend.append(item);
    }
    const all = series.flatMap(s => s.points).sort((a,b) => a.time - b.time);
    get("empty").hidden = !!all.length;
    get("empty").textContent = series.some(s => s.loading && !s.failed) ? "LOADING MINI RESULTS…" : "NO CROWNED MINI KINGS WITH SCORES";
    zoom.hidden = true;
    get("count").textContent = "";
    get("scale").textContent = "";
    if (!all.length || !width) return;

    const normal = bounds(all);
    const axis = fullScale ? bounds(all, true) : normal;
    const above = all.some(p => p.loss > axis.high);
    zoom.hidden = !all.some(p => p.loss > normal.high);
    zoom.textContent = fullScale ? "ZOOM IN" : "FULL SCALE";
    zoom.setAttribute("aria-pressed", String(fullScale));
    get("count").textContent = all.length + (all.length === 1 ? " KING" : " KINGS");
    const compact = width < 640;
    const left = compact ? 38 : 54, right = width - (compact ? 64 : 154);
    const top = above ? 33 : 14, bottom = height - 46;
    // Reserve a short, untimed margin for the most recent crown's guide.
    const timeWidth = right - left - Math.min(56, Math.max(19, (right-left)*0.055));
    const x = t => left + (t-axis.start)/(axis.end-axis.start)*timeWidth;
    const y = v => bottom - (v-axis.low)/(axis.high-axis.low)*(bottom-top);
    get("scale").textContent = "UTC" + (above ? " · ↑ Above " + axis.high + " BPB" : "");
    const steps = Math.floor((axis.high - axis.low) / axis.tick + 1e-9);
    for (let i=steps; i>=0; i--) {
      const v = axis.high - i * axis.tick;
      shape("line",{class:"grid",x1:left,x2:right,y1:y(v),y2:y(v)});
      shape("text",{x:left-9,y:y(v)+3,"text-anchor":"end"},Math.max(0, v).toFixed(axis.tick < 0.02 ? 3 : 2));
    }
    const slots = Math.max(2, Math.min(10, Math.floor(timeWidth/80)));
    const minutes = (axis.end - axis.start) / slots / 60000;
    const interval = ([1,5,10,15,30,60,120,180,240,360,480,720,1440,2880,10080]
      .find(n => n >= minutes) || Math.ceil(minutes / 10080)*10080) * 60000;
    let lastDay;
    for (let t = Math.ceil(axis.start / interval)*interval; t<=axis.end; t+=interval) {
      const position = Math.min(x(t), width-24);
      const currentDay = day.format(t);
      const midnight = t % 86400000 === 0;
      shape("line",{class: midnight ? "midnight" : "grid vertical",x1:x(t),x2:x(t),y1:top,y2:bottom});
      shape("text",{x:position,y:bottom+17,"text-anchor":"middle"},clock.format(t));
      if (currentDay !== lastDay) shape("text",{class:"day",x:position,y:bottom+32,"text-anchor":"middle"},currentDay);
      lastDay = currentDay;
    }
    const guides = shape("g", {"aria-hidden":"true", "stroke-linecap":"round",
      "stroke-width":2, "stroke-dasharray":"0.1 5", opacity:0.8});
    cursor = shape("line",{stroke:"currentColor", "stroke-dasharray":"3 3",y1:top,y2:bottom,visibility:"hidden"});
    const entries = [], labels = [];
    for (const s of series) {
      const points = s.points;
      const color = "var(--" + s.key + ")";
      if (!points.length) continue;
      // Preserve every crown's timestamp. Off-scale dots sit outside the
      // numbered grid so they cannot be mistaken for boundary values.
      const track = shape("g", {class:"track", "data-mini":s.key, stroke:color});
      let previous;
      for (const p of points) {
        const edge = p.loss > axis.high ? "↑" : "";
        const px = x(p.time);
        const py = edge ? top - 13 : y(p.loss);
        if (previous) {
          const line = {x1:previous.x, y1:previous.y, x2:px, y2:py};
          if (previous.edge || edge) line["stroke-dasharray"] = "3 5";
          shape("line", line, null, track);
        }
        previous = {x:px,y:py,edge};
        const title = s.key.toUpperCase() + " · REIGN #" + p.reign + " · UID " + p.uid;
        const detail = format(p.time) + " UTC\n" + score(p.loss) + " BPB"
          + (p.docs ? " · " + p.docs.toLocaleString("en-US") + " documents" : "");
        entries.push({key:s.key, color, title, detail, x:px, y:py, edge, loss:p.loss, last:p===points.at(-1)});
      }
      labels.push(entries.at(-1));
      if (!previous.edge) {
        shape("line", {class:"king-guide", "data-mini":s.key, stroke:color, x1:previous.x, x2:right,
          y1:previous.y, y2:previous.y}, null, guides);
      }
    }
    labels.sort((a,b) => b.loss-a.loss);
    const levels = labelLevels(labels.map(m => m.y), top, bottom, compact ? 17 : 22);
    labels.forEach((m, i) => {
      const row = shape("g", {class:"latest", "data-mini":m.key, style:"color:" + m.color});
      const level = levels[i], end = right + (compact ? 14 : 32);
      shape("path", {d:"M"+right+" "+m.y+" L"+(end-5)+" "+level+" H"+end,
        fill:"none", stroke:m.color, "stroke-width":1.2}, null, row);
      if (!compact) shape("text",{x:end+7,y:level+4},m.key.toUpperCase(),row);
      shape("text",{x:width-2,y:level+4,"text-anchor":"end",class:"latest-value"},
        m.loss.toFixed(compact ? 4 : 5),row);
    });
    entries.sort((a,b) => a.x-b.x);
    for (const [i,m] of entries.entries()) {
      if (m.edge) {
        const next = entries.slice(i+1).find(n => n.edge === m.edge);
        const room = (next?.x ?? width) - m.x;
        const label = room >= 68 ? m.edge + " " + m.loss.toFixed(3) : m.edge;
        shape("text", {"data-mini":m.key,x:m.x+7, y:m.y+3, style:"color:" + m.color}, label);
      }
      if (m.last) shape("circle",{"data-mini":m.key,cx:m.x,cy:m.y,r:8,fill:m.color,opacity:.14});
      m.element = shape("circle",{class:"point","data-mini":m.key,cx:m.x,cy:m.y,r:m.last?4.8:3.8,
        fill:m.color, stroke:"var(--paper)",
        "stroke-width":1.3,tabindex:0,role:"img",
        "aria-label":m.title + " · " + m.detail});
      m.element.addEventListener("focus",()=>show(m));
      markers.push(m);
    }
    highlight(pinned);
  }

  new ResizeObserver(() => { if (svg.clientWidth !== previousWidth && series.length) render(); }).observe(svg);
  window.MiniLossTimeline = {
    update(sources) {
      const next = seriesFor(sources);
      const key = JSON.stringify(next);
      if (key === signature) return;
      signature = key;
      series = next;
      render();
    }
  };
})();
