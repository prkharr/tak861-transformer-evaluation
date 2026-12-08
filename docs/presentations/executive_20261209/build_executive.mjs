import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import {Presentation, PresentationFile, FileBlob} from '@oai/artifact-tool';

// Run from a private build folder linked to the bundled node_modules.
// Required: PRESENTATIONS_SKILL_DIR, RUNTIME_PYTHON, REFERENCE_PPTX.
const work=process.cwd(), skill=process.env.PRESENTATIONS_SKILL_DIR;
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(skill,'container_tools/native_layout_slots.mjs')));
const C={navy:'#123047',teal:'#007F86',cover:'#006E94',muted:'#536877',light:'#F3F6F8',line:'#DCE4E9',white:'#FFFFFF'};
const p=Presentation.create({slideSize:{width:1280,height:720}});
const master=p.masters.add('Executive body');
const layout=p.layouts.add('Executive discussion');layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:54,top:48,width:1172,height:100},style:{fontFamily:'Arial',fontSize:'31.5pt',bold:true,color:C.navy,insets:0,wrap:'word'}});
const subtitleSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:56,top:157,width:1165,height:57},style:{fontFamily:'Arial',fontSize:'17.5pt',color:C.muted,insets:0,wrap:'word'}});
addSlideNumber(master,{position:{left:1180,top:670,width:40,height:24},style:{fontFamily:'Arial',fontSize:'11pt',color:C.muted,insets:0}});
const coverMaster=p.masters.add('Executive cover');
const coverLayout=p.layouts.add('Cover and discussion');coverLayout.setParentLayoutId(coverMaster.id);
const coverTitleSlot=defineLayoutSlot(coverLayout,{name:'Title',type:'title',index:0,position:{left:64,top:163,width:1140,height:256},style:{fontFamily:'Arial',fontSize:'42pt',bold:true,color:C.white,insets:0,wrap:'word'}});
function text(s,name,value,x,y,w,h,pt=20,color=C.navy,bold=false,italic=false){
 const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 a.text=[{runs:[{run:value,style:{typeface:'Arial',fontSize:`${pt}pt`,color,bold,italic}}]}];a.text.style={insets:0,wrap:'word',verticalAlignment:'top'};return a;
}
function rect(s,name,x,y,w,h,fill){return s.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'none',width:0}});}
function base(section,title,sub,foot){
 const s=p.slides.add({layoutId:layout.id});s.background.fill=C.white;
 fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subtitleSlot,sub);
 text(s,'Section',section,56,18,1165,23,11,C.muted);
 text(s,'Footnote',foot,56,670,1105,32,10.5,C.muted);
 return s; // User requested no speaker notes. Evidence stays in evidence.json.
}

const cover=p.slides.add({layoutId:coverLayout.id});cover.background.fill=C.cover;
text(cover,'Project','TAK861',64,70,1140,40,22,C.white,true);
fillLayoutSlot(cover,coverTitleSlot,'Deep Learning /\nAutoML Improvement\nProof of Concept');
text(cover,'Subtitle','Development findings and proposed pilot',64,457,1140,45,24,C.white,true);
text(cover,'Meeting date','9 December 2026',64,559,1140,40,20,C.white,false,true);

const s1=base('Initial problem',
 'Can richer histories improve the prioritisation process?',
 'Goal: maintain or improve predictive quality with less manual feature work',
 'Process savings and production performance still need an operational pilot.');
[['Starting point','Current AutoML / LightGBM already uses patient history as structured summary features.'],
 ['Opportunity','Time-aware patient history preserves activity across 12 months, including repetition and recency.'],
 ['Value to test','Automate richer inputs, shorten preparation time and help teams prioritise relevant patients.']].forEach(([head,body],i)=>{
  const y=245+i*104;text(s1,`Panel heading ${i+1}`,head,60,y,225,40,22,C.teal,true);text(s1,`Explanation ${i+1}`,body,300,y,900,80,21);
 });
rect(s1,'Decision backdrop',56,579,1165,58,C.light);
text(s1,'Decision prompt','Decision today: agree a pilot and how we will judge it.',72,594,1120,34,21,C.navy,true);

const s2=base('Experiments tried',
 'We tested four ways to enrich patient information',
 'Illustrative history: two sleep studies this month, one last month, none in the prior ten',
 'Synthetic example with complete history. Medical-code descriptions supply the text, rather than clinical notes.');
const rows=[
 ['Approach tested','Question it addresses','Example of the model input'],
 ['Monthly counts','Does the pattern across months help?','Study counts: [2, 1, 0, …, 0]\n(newest month first)'],
 ['Static fusion','Does the current patient summary help?','Counts + current summary values\nSummary available = 1 (yes)'],
 ['NLP fusion','Do code descriptions add useful context?','“sleep study” twice this month\nRepetition weight = 1.69 before IDF/L2'],
 ['Time-aware features','Does how recently activity happened matter?','Months since last study = 0\nMonths with a study = 2']
];
const t=s2.tables.add({rows:5,columns:3,left:56,top:234,width:1165,height:344,columnWidths:[265,375,525],values:rows});
t.cells.block({row:0,column:0,rowCount:5,columnCount:3}).assign({margins:{top:0,bottom:0,left:13,right:13}});t.borders.assign({fill:C.white,width:0});
for(let r=0;r<5;r++)for(let c=0;c<3;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2===0?C.light:C.white);cell.text.style={fontFamily:'Arial',fontSize:'17pt',color:r===0?C.white:C.navy,bold:r===0||c===0,insets:0,verticalAlignment:'middle'};}
text(s2,'Takeaway','Going forward, test richer inputs alongside model experiments.',60,598,1140,36,20.5,C.navy,true);
text(s2,'Text weighting qualifier','Text weights adjust for rarity and normalise each monthly vector. Vocabulary and IDF fit on TRAIN only.',60,638,1140,25,12,C.muted);

const s3=base('Performance in context',
 'NLP fusion improved the development shortlist',
 'Same validation rows and the same top 10% of records selected for review',
 'Development validation. A snapshot is one patient at one date. Captures are not unique-patient counts.');
text(s3,'Chart heading','Validation lift at top 10%',65,231,635,35,17.5,C.muted);
const ch=s3.charts.add('bar',{position:{left:56,top:275,width:690,height:265},categories:['Static LightGBM','NLP fusion'],series:[{name:'Validation Lift@10%',values:[2.532829,2.953506],fill:C.teal}],barOptions:{direction:'column',grouping:'clustered',gapWidth:140},hasLegend:false,chartFill:C.white,plotAreaFill:C.white,chartLine:{style:'solid',fill:'none',width:0},plotAreaLine:{style:'solid',fill:'none',width:0},xAxis:{textStyle:{fontSize:'17pt',fill:C.navy},line:{style:'solid',fill:C.line,width:1},majorGridlines:null},yAxis:{min:0,max:3.5,numberFormatCode:'0.0',textStyle:{fontSize:'14pt',fill:C.muted},majorGridlines:{style:'solid',fill:C.line,width:1}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.000',textStyle:{fontSize:'20pt',bold:true,fill:C.navy}}});
applyPresentationChartFont(ch,{fontFamily:'Arial'});ch.series.getItemAt(0).apply({name:'Validation Lift@10%',points:[{idx:0,fill:C.navy},{idx:1,fill:C.teal}]});
text(s3,'Relative gain','+16.6%',800,232,400,80,45,C.teal,true);
text(s3,'Gain qualifier','relative lift over the static\ndevelopment control',802,318,400,64,19,C.navy);
text(s3,'Capture comparison','337 vs 289',800,401,400,55,28,C.navy,true);
text(s3,'Capture explanation','positive snapshots among the\nsame 6,797 selected records',802,459,400,64,18,C.muted);
rect(s3,'Limitations backdrop',56,563,1165,87,C.light);
text(s3,'Limitations','Validation selected checkpoints. TEST not scored. Reported production lift ~4.5 is not yet comparable.\nModel and inputs both changed. This comparison does not isolate a feature-only benefit.',72,578,1125,65,15.5,C.muted);

const s4=base('Next steps: two implementation paths',
 'Start with a feature pilot in the current AutoML',
 'Test whether automated input creation can maintain quality and reduce manual work',
 'Both paths are proposals. Combined challenger results pending. Production verification remains separate.');
for(const [i,x]of[[0,56],[1,655]]){
 rect(s4,`Option panel ${i+1}`,x,234,566,322,C.light);
 rect(s4,`Option header ${i+1}`,x,234,566,90,i===0?C.teal:C.navy);
 text(s4,`Option label ${i+1}`,i===0?'PREFERRED FIRST':'SECOND PATH',x+20,248,525,27,12,C.white,true);
 text(s4,`Panel heading ${i+1}`,i===0?'Augment current AutoML':'Deep-learning AutoML',x+20,279,525,38,23,C.white,true);
}
text(s4,'Preferred action','Generate timing and text-derived inputs.\nRefit and validate the existing model.',76,347,526,71,20);
text(s4,'Preferred trade-off','Smaller workflow change.\nTest whether the benefit transfers.',76,453,526,71,20);
text(s4,'Alternative action','Automate the full fusion model,\nincluding tuning and deployment.',675,347,526,71,20);
text(s4,'Alternative trade-off','Retains sequence modelling.\nAdds integration and monitoring work.',675,453,526,71,20);
text(s4,'Decision prompt','Agree the pilot, owner and success criteria',60,568,1150,39,22,C.navy,true);
text(s4,'Decision detail','Maintain or improve quality at the same selection capacity.\nMeasure manual effort and turnaround time, with reliable delivery.',60,610,1150,48,16.5,C.muted);

const close=p.slides.add({layoutId:coverLayout.id});close.background.fill=C.cover;
fillLayoutSlot(close,coverTitleSlot,'Open Discussion');

for(const d of ['previews','final-previews','output','.codex-finalizer'])await fs.mkdir(path.join(work,d),{recursive:true});
await fs.writeFile('deck-content.json',JSON.stringify(await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.name','elements.text','elements.position','notes.text']}),null,2));
for(let i=0;i<6;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(`previews/slide-${i+1}.png`,new Uint8Array(await png.arrayBuffer()));
}
const candidatePath=path.join(work,'.codex-finalizer/candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidatePath);
execFileSync(process.env.RUNTIME_PYTHON,[path.join(work,'annotate_chart_data.py'),candidatePath],{stdio:'inherit'});
const finalPath=path.join(work,'output',process.env.DECK_FILENAME||'TAK861_Executive_20261209.pptx');
await finalizePresentation({workspaceDir:work,candidatePath,finalPath,pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 explicitTotalSlideCount:6,requestedSlideCount:6,
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--cover-role','cover','--validate-bullet-geometry','--require-native-table-slide','3'],
 requiredNativeTableOwnerSlides:[3],requiredNativeChartOwnerSlides:[4],
 fontPolicy:{basis:'reference',families:['Arial'],referencePath:process.env.REFERENCE_PPTX,referenceSha256:crypto.createHash('sha256').update(await fs.readFile(process.env.REFERENCE_PPTX)).digest('hex')},
 verifyArtifactToolImport:true,receiptPath:path.join(work,'.codex-finalizer',path.basename(finalPath)+'.validation.json')});
const finalDeck=await PresentationFile.importPptx(await FileBlob.load(finalPath));
for(let i=0;i<6;i++){
 const png=await finalDeck.export({slide:finalDeck.slides.items[i],format:'png',scale:1});await fs.writeFile(`final-previews/slide-${i+1}.png`,new Uint8Array(await png.arrayBuffer()));
}
console.log(JSON.stringify({finalPath,slideCount:6,speakerNotes:'omitted at user request'}));
