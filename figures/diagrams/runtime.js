const kebab = {strokeWidth:'stroke-width',fontSize:'font-size',fontWeight:'font-weight',textAnchor:'text-anchor',strokeDasharray:'stroke-dasharray',fillOpacity:'fill-opacity',markerEnd:'marker-end',markerStart:'marker-start',strokeOpacity:'stroke-opacity'};
const colors = {'var(--cds-chart-axis)':'#6E6E6E','var(--cds-chart-categorical-1)':'#2563B0','var(--cds-text-primary)':'#111111','var(--cds-text-secondary)':'#4A4A4A','var(--cds-chart-reference-tint)':'#EFEFEF'};
const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
function h(tag, props, ...kids){
  props = props || {};
  let a = '';
  for (const [k,v] of Object.entries(props)) {
    if (k === 'role' || k === 'aria-label') continue;
    const name = kebab[k] || k;
    let val = colors[v] || v;
    a += ` ${name}="${esc(val)}"`;
  }
  const flat = kids.flat(Infinity).filter(x => x !== null && x !== undefined && x !== false);
  const inner = flat.map(x => typeof x === 'string' ? (x.startsWith('<') ? x : esc(x)) : String(x)).join('');
  return `<${tag}${a}>${inner}</${tag}>`;
}
module.exports = { h };
