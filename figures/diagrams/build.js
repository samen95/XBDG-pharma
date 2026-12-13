// Draws Figs 1-5 (conceptual diagrams) as SVG. Needs Node.js and esbuild (npm install esbuild).
// Run from this folder: node build.js ; then convert out/Fig*.svg to TIFF, e.g. rsvg-convert -d 600 -p 600.
const fs=require('fs'); fs.mkdirSync('out',{recursive:true}); const {execSync}=require('child_process');
const {h}=require('./runtime.js');
for (const n of [1,2,3,4,5]) {
  execSync(`npx esbuild src/fig${n}.jsx --loader:.jsx=jsx --jsx-factory=__h --format=cjs --outfile=out/fig${n}.cjs --log-level=error`);
  global.__h=h;
  const mod=require(`./out/fig${n}.cjs`);
  let svg=mod.default();
  // drop the in-figure title (first font-size 15 text) and shift viewBox
  svg=svg.replace(/<text x="24" y="32" font-size="15"[^>]*>.*?<\/text>/,'');
  svg=svg.replace(/viewBox="0 0 760 (\d+)"/,(m,H)=>`viewBox="0 44 760 ${H-44}" width="760" height="${H-44}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Liberation Sans, Helvetica, sans-serif"`);
  svg=svg.replace('<svg ','<svg ');
  fs.writeFileSync(`out/Fig${n}.svg`,svg);
}
console.log('done');
