import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';

// Copy this builder and additions.json into a private build directory with the
// bundled node_modules junction. Supply INPUT_PPTX, RUNTIME_PYTHON and skill paths.
const work=process.cwd();
const source=path.resolve(process.env.INPUT_PPTX);
const skill=process.env.PRESENTATIONS_SKILL_DIR;
const {finalizePresentation,makeSpeakerNotesParagraphs}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
const q=JSON.parse(await fs.readFile('additions.json','utf8'));
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const before=(await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.name','elements.text','elements.position']})).records;
if(before.length!==21)throw new Error('Expected the established 21-slide source deck');
const C={navy:'#123047',teal:'#007F86',muted:'#536877',light:'#F3F6F8',white:'#FFFFFF'};
function text(s,name,value,x,y,w,h,pt=18,color=C.navy,bold=false){
 const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 a.text=[{runs:[{run:value,style:{typeface:'Arial',fontSize:`${pt}pt`,color,bold}}]}];
 a.text.style={insets:0,wrap:'word',verticalAlignment:'top'};
 return a;
}
const layout=p.slides.items[2].layout;
function base(spec){
 const s=p.slides.add({layoutId:layout.id});s.background.fill=C.white;
 text(s,'Title',spec.title,54,45,1172,100,31.5,C.navy,true);
 text(s,'Subtitle',spec.subtitle,56,153,1165,54,17.5,C.muted);
 text(s,'Footnote',spec.footer,56,666,1110,32,10.5,C.muted);
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:spec.cues,sources:spec.sources});
 return s;
}
const star=base(q.star);
q.star.rows.forEach(([label,body],i)=>{
 const y=226+i*100;
 text(star,`Panel heading ${i+1}`,label,60,y,185,50,23,C.navy,true);
 text(star,`STAR explanation ${i+1}`,body,260,y,940,80,20,C.navy);
});
const comparison=base(q.comparison);
const rows=q.comparison.rows;
const t=comparison.tables.add({rows:rows.length,columns:3,left:56,top:225,width:1165,height:400,columnWidths:[245,460,460],values:rows});
t.cells.block({row:0,column:0,rowCount:5,columnCount:3}).assign({margins:{top:0,bottom:0,left:12,right:12}});
t.borders.assign({fill:C.white,width:0});
for(let r=0;r<5;r++)for(let c=0;c<3;c++){
 const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2===0?C.light:C.white);
 cell.text.style={fontFamily:'Arial',fontSize:'16.5pt',color:r===0?C.white:C.navy,bold:r===0||c===0,insets:0,verticalAlignment:'middle'};
}
const all=(await p.inspect({select:'$.slides[*]',include:['id']})).records;
const newIds={star:all[21].id,comparison:all[22].id};
const order=q.order.map(n=>typeof n==='number'?before[n-1].id:newIds[n]);
p.slides.reorder(order);
for(let i=0;i<23;i++){
 const s=p.slides.items[i];
 if(!i)continue;
 const original=q.order[i];
 if(typeof original==='number'){
   const folio=before[original-1].elements.find(e=>e.position?.left===1180&&e.position?.top===666);
   if(!folio)throw new Error(`Missing original folio ${original}`);
   p.resolve(folio.id).text.replace(String(original).padStart(2,'0'),String(i+1).padStart(2,'0'));
   p.resolve(folio.id).text.style={fontSize:'11.5pt'};
   const subtitle=before[original-1].elements.find(e=>e.position?.top===153);
   if(subtitle)p.resolve(subtitle.id).text.style={fontSize:'17.5pt'};
   for(const chart of s.charts.items)chart.dataLabels.textStyle={fontSize:'16pt',bold:true,fill:C.navy};
 }else text(s,'Page number',String(i+1).padStart(2,'0'),1180,666,48,25,11,C.muted);
 text(s,'Section',q.sections[i],56,18,1150,23,11,C.muted);
}
const date=before[0].elements.find(e=>e.text==='24 November 2026');
if(!date)throw new Error('Expected original cover date');
p.resolve(date.id).text.replace('24 November 2026','1 December 2026');
// Capacity is now part of Results rather than the appendix.
const capacity=before[17].elements.find(e=>e.text==='Appendix: capacity changes the preferred model');
if(capacity)p.resolve(capacity.id).text.replace(capacity.text,'Capacity changes the preferred model');
await fs.mkdir('previews',{recursive:true});
await fs.mkdir('output',{recursive:true});
await fs.mkdir('.codex-finalizer',{recursive:true});
const after=(await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.text','notes.text']})).records;
await fs.writeFile('after.json',JSON.stringify(after,null,2));
for(let i=0;i<23;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(`previews/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await png.arrayBuffer()));
}
const candidatePath=path.join(work,'.codex-finalizer/candidate.pptx');
await(await PresentationFile.exportPptx(p)).save(candidatePath);
execFileSync(process.env.RUNTIME_PYTHON,[path.join(work,'restore_workbooks.py'),source,candidatePath],{stdio:'inherit'});
const tableOwners=after.flatMap((s,i)=>s.elements.some(e=>e.kind==='table')?[i+1]:[]);
const chartOwners=after.flatMap((s,i)=>s.elements.some(e=>e.kind==='chart')?[i+1]:[]);
const finalPath=path.join(work,'output',process.env.DECK_FILENAME||'TAK861_Progress_20261201.pptx');
await finalizePresentation({workspaceDir:work,candidatePath,finalPath,pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 requestedSlideCount:23,sourcePresentationPath:source,
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--cover-role','preserve',...tableOwners.flatMap(n=>['--require-native-table-slide',String(n)])],
 requiredNativeTableOwnerSlides:tableOwners,requiredNativeChartOwnerSlides:chartOwners,
 fontPolicy:{basis:'reference',families:['Arial'],referencePath:source,referenceSha256:crypto.createHash('sha256').update(await fs.readFile(source)).digest('hex')},
 verifyArtifactToolImport:true,
 receiptPath:path.join(work,'.codex-finalizer/validation.json')});
console.log(JSON.stringify({finalPath,slides:23,tableOwners,chartOwners}));
