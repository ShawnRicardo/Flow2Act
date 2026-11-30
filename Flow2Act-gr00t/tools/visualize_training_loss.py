"""Build a standalone, offline loss dashboard from a GR00T trainer state."""

import argparse
import csv
import json
import math
import os
from pathlib import Path


LOSS_KEYS = ["loss", "loss_action", "loss_geo", "loss_motion_2d", "loss_motion_3d"]
DIAGNOSTIC_KEYS = ["learning_rate", "grad_norm"]


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GR00T Flow2Act · Training loss</title>
<style>
:root { color-scheme:light; --bg:#f4f6fa; --card:#fff; --text:#15243a; --muted:#52637a; --line:#dce3ec; --accent:#245de0; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1540px; margin:auto; padding:32px 30px 48px; }
.eyebrow { color:var(--accent); font-size:.875rem; font-weight:650; letter-spacing:.09em; }
h1 { font-size:2rem; letter-spacing:-.035em; margin:4px 0 8px; }
h2 { font-size:1.125rem; margin:0; font-weight:650; }
p { margin:6px 0; }
.sub,.note { color:var(--muted); font-size:.875rem; }
.run { overflow-wrap:anywhere; font-family:ui-monospace,monospace; }
.status { display:inline-block; margin-left:12px; padding:4px 10px; background:#e5f5ed; color:#17623c; border-radius:99px; font-size:.875rem; vertical-align:middle; letter-spacing:0; }
.stats { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:14px; margin:24px 0; }
.stat,.panel,.controls { background:var(--card); border:1px solid var(--line); border-radius:14px; }
.stat { padding:16px 18px; }
.stat-label { font-size:.875rem; color:var(--muted); }
.stat-value { font-size:1.65rem; font-weight:650; font-variant-numeric:tabular-nums; margin:5px 0; }
.stat-foot { font-size:.8125rem; color:var(--muted); }
.controls { display:flex; align-items:center; flex-wrap:wrap; gap:16px 26px; padding:14px 18px; margin-bottom:18px; }
label { display:flex; align-items:center; gap:8px; font-size:.875rem; }
input[type=range] { width:150px; accent-color:var(--accent); }
input[type=checkbox] { accent-color:var(--accent); }
output { min-width:3ch; font-variant-numeric:tabular-nums; }
button,.download { border:1px solid var(--line); border-radius:7px; background:var(--card); padding:6px 12px; color:var(--text); font:inherit; font-size:.875rem; cursor:pointer; text-decoration:none; }
button:hover,.download:hover { background:var(--bg); }
.download { margin-left:auto; }
.panel { padding:18px 18px 8px; min-width:0; }
.panel .note { margin-top:3px; }
.chart { width:100%; height:310px; }
.hero .chart { height:390px; }
.grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; margin:18px 0; }
.table-wrap { overflow:auto; margin-top:14px; }
table { border-collapse:collapse; width:100%; font-size:.875rem; font-variant-numeric:tabular-nums; }
th,td { padding:11px 14px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }
th:first-child,td:first-child { text-align:left; }
th { color:var(--muted); font-weight:500; }
details { margin-top:18px; }
summary { cursor:pointer; padding:12px 0; font-weight:600; }
.formula { overflow-wrap:anywhere; font: .875rem/1.7 ui-monospace,monospace; margin:8px 0; }
.source { margin-top:20px; overflow-wrap:anywhere; }
@media(max-width:1000px) { .stats { grid-template-columns:repeat(3,minmax(0,1fr)); } }
@media(max-width:700px) { main { padding:20px 12px; } h1 { font-size:1.6rem; } .stats { grid-template-columns:repeat(2,minmax(0,1fr)); } .grid { grid-template-columns:1fr; } .panel { padding:14px 8px 4px; } .download { margin-left:0; } }
</style>
</head>
<body>
<main>
<header>
<div class="eyebrow">GR00T Flow2Act / LIBERO4MIX</div>
<h1>训练 Loss <span id="status" class="status"></span></h1>
<p id="run" class="sub run"></p>
<p id="coverage" class="sub"></p>
</header>
<section id="stats" class="stats" aria-label="最后一次记录的 loss"></section>
<section class="controls" aria-label="曲线设置">
<label for="smoothing">EMA 平滑 <input id="smoothing" type="range" min="0" max="0.99" step="0.01" value="0.9"><output id="smooth-value" for="smoothing">0.90</output></label>
<label><input id="raw" type="checkbox" checked> 显示原始曲线</label>
<label><input id="log" type="checkbox" checked> Loss 对数纵轴</label>
<button id="reset" type="button">重置缩放</button>
<a class="download" href="loss.csv" download>下载原始 CSV</a>
</section>
<section class="panel hero">
<h2>总 Loss 与 Action Loss</h2>
<p class="note">滚轮或底部滑块缩放，所有图同步；点击图例切换曲线，悬停查看数值。</p>
<div id="total" class="chart" role="img" aria-label="总训练 loss 和 action loss 随 optimizer step 的变化"></div>
</section>
<section id="components" class="grid" aria-label="各项未加权 loss"></section>
<section class="panel">
<h2>各项 Loss 的加权贡献</h2>
<p id="formula" class="formula"></p>
<p class="note">默认隐藏 Action，仅显示三个辅助项；点击图例可显示 Action。原始分项均值相加与总 loss 的差异来自日志四位小数舍入。</p>
<div id="weighted" class="chart" role="img" aria-label="各 loss 乘以训练配置权重后的贡献"></div>
</section>
<details id="diagnostics">
<summary>Learning rate 与梯度范数</summary>
<div class="grid">
<section class="panel"><h2>Learning rate</h2><div id="lr" class="chart" role="img" aria-label="记录的学习率随 step 的变化"></div></section>
<section class="panel"><h2>Gradient norm</h2><div id="grad" class="chart" role="img" aria-label="记录的梯度范数随 step 的变化"></div></section>
</div>
</details>
<section class="panel" style="margin-top:18px">
<h2>原始记录汇总</h2>
<p id="tail-note" class="note"></p>
<div class="table-wrap"><table><thead><tr><th>Loss</th><th>首个记录</th><th>最后记录</th><th>末尾均值</th><th>最小记录值</th></tr></thead><tbody id="summary"></tbody></table></div>
</section>
<footer class="note source">
<p id="source"></p>
<p>训练 loss；日志中没有验证集 loss。每个点是训练日志记录窗口的均值。EMA 仅影响曲线显示，不修改原始数据或汇总。</p>
<p>EMA: s₀ = x₀；sₜ = w × sₜ₋₁ + (1 − w) × xₜ。梯度范数采用框架记录值；学习率显示原始值。</p>
</footer>
</main>
<script>__ECHARTS__</script>
<script id="training-data" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const data = JSON.parse(document.getElementById('training-data').textContent);
const names = {loss:'Total loss',loss_action:'Action loss',loss_geo:'Geometry loss',loss_motion_2d:'2D motion loss',loss_motion_3d:'3D motion loss'};
const colors = {loss:'#245de0',loss_action:'#15918a',loss_geo:'#bd7607',loss_motion_2d:'#8550c7',loss_motion_3d:'#db5866',learning_rate:'#245de0',grad_norm:'#15918a'};
const format = v => v === null || !Number.isFinite(v) ? '—' : (Math.abs(v) < 0.0001 && v !== 0 ? v.toExponential(3) : Number(v.toPrecision(6)).toString());
const formatTick = v => Math.abs(v) >= 1000 ? `${v/1000}k` : format(v);
const byId = id => document.getElementById(id);
byId('run').textContent = data.run_name;
byId('status').textContent = `${data.global_step.toLocaleString()} / ${data.max_steps.toLocaleString()} step`;
byId('coverage').textContent = `${data.steps.length.toLocaleString()} 个记录点 · Step ${data.steps[0]}–${data.steps.at(-1).toLocaleString()} · 记录间隔 ${data.logging_intervals.join(', ')} step`;
byId('source').textContent = `来源：${data.source}`;
byId('tail-note').textContent = `末尾均值取最后 ${data.tail_count} 个记录点（step ${data.tail_first_step.toLocaleString()}–${data.steps.at(-1).toLocaleString()}），未应用显示平滑。`;
const weights = {loss_action:1,loss_geo:data.weights.geo,loss_motion_2d:data.weights.motion_2d,loss_motion_3d:data.weights.motion_3d};
byId('formula').textContent = `Total = Action + ${data.weights.geo} × Geometry + ${data.weights.motion_2d} × Motion 2D + ${data.weights.motion_3d} × Motion 3D`;
for (const key of Object.keys(names)) {
  const s = data.summary[key];
  const stat = document.createElement('article'); stat.className='stat';
  const label=document.createElement('div'); label.className='stat-label'; label.textContent=names[key];
  const value=document.createElement('div'); value.className='stat-value'; value.textContent=format(s.last);
  const foot=document.createElement('div'); foot.className='stat-foot'; foot.textContent=`末尾均值 ${format(s.tail_mean)}`;
  stat.append(label,value,foot); byId('stats').append(stat);
  const tr=document.createElement('tr');
  for (const v of [names[key],format(s.first),format(s.last),format(s.tail_mean),`${format(s.min)} @ ${s.min_step}`]) { const td=document.createElement('td');td.textContent=v;tr.append(td); }
  byId('summary').append(tr);
}
for (const key of Object.keys(weights)) {
  const panel=document.createElement('section'); panel.className='panel';
  const heading=document.createElement('h2');heading.textContent=names[key];
  const note=document.createElement('p');note.className='note';note.textContent=`${key} · 原始、未加权`;
  const chart=document.createElement('div');chart.className='chart';chart.id=`component-${key}`;chart.setAttribute('role','img');chart.setAttribute('aria-label',`${names[key]} 随 optimizer step 的变化`);
  panel.append(heading,note,chart);byId('components').append(panel);
}
const charts=[];
const makeChart=(id,keys,weightMap={},diagnostic=false) => {
  const chart=echarts.init(byId(id),null,{renderer:'canvas'});
  chart.group='gr00t-training';
  const item={chart,keys,weightMap,diagnostic,id};charts.push(item);return item;
};
makeChart('total',['loss','loss_action']);
for (const key of Object.keys(weights)) makeChart(`component-${key}`,[key]);
makeChart('weighted',Object.keys(weights),weights);
let diagnosticsReady=false;
function smooth(values,w) {
  let previous=null;
  return values.map(v=>{ if (v===null) return null; previous=previous===null?v:w*previous+(1-w)*v;return previous; });
}
function update(item) {
  const w=Number(byId('smoothing').value), raw=byId('raw').checked;
  const logarithmic=!item.diagnostic && byId('log').checked;
  const series=[];
  for (const key of item.keys) {
    const factor=item.weightMap[key]??1, values=data.values[key].map(v=>v===null?null:v*factor);
    const name=names[key]??(key==='learning_rate'?'Learning rate':'Gradient norm');
    const points=v=>v.map((y,i)=>[data.steps[i],y]);
    if(raw && w>0 && key!=='learning_rate') series.push({id:`${key}-raw`,name,type:'line',data:points(values),showSymbol:false,silent:true,lineStyle:{width:1,opacity:.18,color:colors[key]},itemStyle:{color:colors[key]},animation:false});
    series.push({id:`${key}-display`,name,type:'line',data:points(key==='learning_rate'?values:smooth(values,w)),showSymbol:false,lineStyle:{width:2,color:colors[key]},itemStyle:{color:colors[key]},animation:false});
  }
  const existing=item.chart.getOption()??{};
  item.chart.setOption({
    animation:false,aria:{enabled:true},backgroundColor:'transparent',textStyle:{fontFamily:'system-ui,sans-serif',fontSize:14,color:'#52637a'},
    grid:{left:80,right:25,top:50,bottom:80},
    legend:{top:8,data:item.keys.map(k=>names[k]??(k==='learning_rate'?'Learning rate':'Gradient norm')),selected:existing.legend?.[0]?.selected??(item.id==='weighted'?{'Action loss':false}:{})},
    tooltip:{trigger:'axis',confine:true,axisPointer:{type:'cross'},formatter:items=>{
      const shown=items.filter(p=>!p.seriesId.endsWith('-raw'));
      return `Step ${Number(items[0].axisValue).toLocaleString()}<br>`+shown.map(p=>{
        const key=p.seriesId.replace(/-display$/,'');
        const original=data.values[key][p.dataIndex];
        const rawValue=original===null?null:original*(item.weightMap[key]??1);
        const detail=w>0 && key!=='learning_rate'?` · 原始 ${format(rawValue)}`:'';
        return `${p.marker} ${p.seriesName}: <b>${format(p.value[1])}</b>${detail}`;
      }).join('<br>');
    }},
    xAxis:{type:'value',name:'Optimizer step',nameLocation:'middle',nameGap:31,min:data.steps[0],max:data.steps.at(-1),axisLabel:{formatter:formatTick,hideOverlap:true},axisLine:{lineStyle:{color:'#c7d1de'}},splitLine:{show:false}},
    yAxis:{type:logarithmic?'log':'value',scale:true,name:item.id==='lr'?'Learning rate':item.id==='grad'?'Gradient norm':'Loss',nameGap:17,axisLabel:{formatter:formatTick,hideOverlap:true},splitLine:{lineStyle:{color:'#edf0f5'}},logBase:10},
    dataZoom:[{type:'inside',filterMode:'none',start:existing.dataZoom?.[0]?.start??0,end:existing.dataZoom?.[0]?.end??100},{type:'slider',filterMode:'none',height:20,bottom:7,showDetail:false,start:existing.dataZoom?.[0]?.start??0,end:existing.dataZoom?.[0]?.end??100}],
    series
  },{notMerge:true});
}
function render() { byId('smooth-value').textContent=Number(byId('smoothing').value).toFixed(2);charts.forEach(update); }
render();echarts.connect('gr00t-training');
byId('smoothing').addEventListener('input',render);
byId('raw').addEventListener('change',render);
byId('log').addEventListener('change',render);
byId('reset').addEventListener('click',()=>charts[0].chart.dispatchAction({type:'dataZoom',start:0,end:100}));
byId('diagnostics').addEventListener('toggle',()=>{
  if (!byId('diagnostics').open) return;
  if (!diagnosticsReady) {
    makeChart('lr',['learning_rate'],{},true);makeChart('grad',['grad_norm'],{},true);
    diagnosticsReady=true;charts.slice(-2).forEach(update);
    const zoom=charts[0].chart.getOption().dataZoom[0];
    charts.at(-1).chart.dispatchAction({type:'dataZoom',start:zoom.start,end:zoom.end});
  }
  charts.forEach(item=>item.chart.resize());
});
window.addEventListener('resize',()=>charts.forEach(item=>item.chart.resize()));
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-state", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--echarts-js", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    state = json.loads(args.trainer_state.read_text())
    config = json.loads(args.config.read_text())
    rows = [row for row in state["log_history"] if "loss" in row and "step" in row]
    if not rows:
        raise ValueError("No training loss records found")
    keys = LOSS_KEYS + DIAGNOSTIC_KEYS
    for index, row in enumerate(rows):
        if index and row["step"] <= rows[index - 1]["step"]:
            raise ValueError("Training steps must be strictly increasing")
        for key in keys:
            value = row.get(key)
            if value is None and key in DIAGNOSTIC_KEYS:
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid {key} at step {row['step']}: {value!r}")
    summary = {}
    tail = rows[-100:]
    for key in LOSS_KEYS:
        minimum = min(rows, key=lambda row: row[key])
        summary[key] = dict(
            first=rows[0][key],
            last=rows[-1][key],
            tail_mean=sum(row[key] for row in tail) / len(tail),
            min=minimum[key],
            min_step=minimum["step"],
        )
    weights = dict(
        geo=config["geo_loss_weight"],
        motion_2d=config["motion_2d_loss_weight"],
        motion_3d=config["motion_3d_loss_weight"],
    )
    payload = dict(
        run_name=args.config.resolve().parent.name,
        source=str(args.trainer_state.absolute()),
        global_step=state["global_step"],
        max_steps=state["max_steps"],
        steps=[row["step"] for row in rows],
        logging_intervals=sorted({b["step"] - a["step"] for a, b in zip(rows, rows[1:])}),
        values={key: [row.get(key) for row in rows] for key in keys},
        weights=weights,
        summary=summary,
        tail_count=len(tail),
        tail_first_step=tail[0]["step"],
    )
    # Keep embedded JSON inert even if a path includes HTML-sensitive characters.
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    library = args.echarts_js.read_text()
    if "Licensed to the Apache Software Foundation" not in library:
        raise ValueError("Expected the Apache ECharts browser distribution")
    document = TEMPLATE.replace("__PAYLOAD__", encoded).replace("__ECHARTS__", library)
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
    os.umask(0)
    args.output_dir.mkdir(parents=True, mode=0o777)
    args.output_dir.chmod(0o777)
    output = args.output_dir / "index.html"
    output.write_text(document)
    output.chmod(0o777)
    csv_path = args.output_dir / "loss.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step"] + keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    csv_path.chmod(0o777)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps({k: v for k, v in payload.items() if k not in ("steps", "values")}, indent=2, ensure_ascii=False) + "\n")
    summary_path.chmod(0o777)
    print(f"HTML: {output.absolute()}")
    print(f"Records: {len(rows)}; steps: {rows[0]['step']}–{rows[-1]['step']}")
    print(f"Total loss: {summary['loss']['first']} → {summary['loss']['last']}")


if __name__ == "__main__":
    main()
