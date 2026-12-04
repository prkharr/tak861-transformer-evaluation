import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import {Presentation, PresentationFile} from '@oai/artifact-tool';

// Copy into a private build directory with a junction to the bundled node_modules.
// Required: PRESENTATIONS_SKILL_DIR, RUNTIME_PYTHON, REFERENCE_PPTX.
const work=process.cwd(), skill=process.env.PRESENTATIONS_SKILL_DIR;
const {finalizePresentation,makeSpeakerNotesParagraphs,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(skill,'container_tools/native_layout_slots.mjs')));
const C={navy:'#123047',teal:'#007F86',muted:'#536877',light:'#F3F6F8',line:'#DCE4E9',white:'#FFFFFF'};
const p=Presentation.create({slideSize:{width:1280,height:720}});
const master=p.masters.add('Executive body');
const layout=p.layouts.add('Executive discussion');layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:54,top:48,width:1172,height:100},style:{fontFamily:'Arial',fontSize:'31.5pt',bold:true,color:C.navy,insets:0,wrap:'word'}});
const subtitleSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:56,top:157,width:1165,height:57},style:{fontFamily:'Arial',fontSize:'17.5pt',color:C.muted,insets:0,wrap:'word'}});
addSlideNumber(master,{position:{left:1180,top:670,width:40,height:24},style:{fontFamily:'Arial',fontSize:'11pt',color:C.muted,insets:0}});
function text(s,name,value,x,y,w,h,pt=20,color=C.navy,bold=false){
 const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 a.text=[{runs:[{run:value,style:{typeface:'Arial',fontSize:`${pt}pt`,color,bold}}]}];a.text.style={insets:0,wrap:'word',verticalAlignment:'top'};return a;
}
function rect(s,name,x,y,w,h,fill){return s.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'none',width:0}});}
function base(section,title,sub,foot,cues,sources){
 const s=p.slides.add({layoutId:layout.id});s.background.fill=C.white;
 fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subtitleSlot,sub);
 text(s,'Section',section,56,18,1165,23,11,C.muted);
 text(s,'Footnote',foot,56,670,1105,32,10.5,C.muted);
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});return s;
}
const commonSource='Established results register: reports/experiment_summary.md, 24 November 2026. No new private-data experiment was run for this presentation.';

const s1=base('Initial problem | TAK861 deep learning proof of concept',
 'Can richer histories improve patient prioritisation?',
 'The goal: a more useful shortlist at the same review capacity',
 'Discussion for 16 December 2026 | Business impact still needs an operational pilot.',
 ['Spend about 2 minutes here. The existing AutoML / LightGBM approach is the starting point, not a failed system.',
  'The task is to see whether history, code descriptions and timing add useful ranking information. We have not measured outreach response, treatment benefit or operating savings.',
  'Preview the decision: agree a feature-first pilot in the current workflow and how its value should be judged.'],
 ['Previous stakeholder presentation, 1 December 2026: slides 2, 7 and 16–18.']);
[['Starting point','Current AutoML / LightGBM ranks patients using structured summary features.'],
 ['Opportunity','Patient history adds the type, repetition and timing of recorded activity.'],
 ['Value to test','Help teams find more relevant patients within their existing review capacity.']].forEach(([head,body],i)=>{
  const y=245+i*104;text(s1,`Panel heading ${i+1}`,head,60,y,225,40,22,C.teal,true);text(s1,`Explanation ${i+1}`,body,300,y,900,80,21);
 });
rect(s1,'Decision backdrop',56,579,1165,58,C.light);
text(s1,'Decision prompt','Decision today: agree a pilot and how we will judge it.',72,594,1120,34,21,C.navy,true);

const s2=base('Experiments tried',
 'We tested four ways to enrich patient information',
 'Each asks a different question about the same patient history',
 'Shared patient-separated validation population | Medical-code descriptions are not clinical notes.',
 ['Allow about 6 minutes for this slide, including questions. These are completed development comparisons, not four production deployments.',
 'COUNT uses selected monthly diagnosis, procedure and prescription counts. STATIC_FUSION combines the count sequence with current AutoML summary features.',
 'NLP_FUSION combines monthly counts with TRAIN-fitted TF-IDF of medical-code descriptions. These are not clinical notes or a pretrained language-model result. Counts retain frequency; text weighting reduces repetition dominance.',
 'Timing tests explicit recency and activity-change features from monthly counts. In its separate matched fixed-tree experiment, static Lift@10% was 2.059567 and static plus timing was 2.445188, adding 44 positive snapshots (235 to 279). It did not exceed the stronger early-stopped static control, 2.532829.',
 'Earlier work established monthly histories, feature selection and patient-separated splits. All snapshots belonging to one patient remain in one partition. The current validation has 67,969 snapshots from 3,919 patients.',
 'The joint feature-first AutoML challenger is a proposal with performance pending. Evidence of individual signals does not guarantee the combined result.'],
 [commonSource,'Previous stakeholder presentation, 1 December 2026: slides 6–10, 12 and 19–22.']);
const rows=[['Approach tested','Question it addresses'],['Monthly counts','Does the pattern of activity across months help?'],['Static fusion','Does adding the current patient summary help?'],['NLP fusion','Do medical-code descriptions add useful context?'],['Time-aware features','Does how recently activity happened matter?']];
const t=s2.tables.add({rows:5,columns:2,left:56,top:234,width:1165,height:336,columnWidths:[365,800],values:rows});
t.cells.block({row:0,column:0,rowCount:5,columnCount:2}).assign({margins:{top:0,bottom:0,left:16,right:16}});t.borders.assign({fill:C.white,width:0});
for(let r=0;r<5;r++)for(let c=0;c<2;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2===0?C.light:C.white);cell.text.style={fontFamily:'Arial',fontSize:'20pt',color:r===0?C.white:C.navy,bold:r===0||c===0,insets:0,verticalAlignment:'middle'};}
text(s2,'Takeaway','The reusable opportunity is richer inputs, alongside the model experiments.',60,600,1140,60,21,C.navy,true);

const s3=base('Performance in context',
 'NLP fusion improved the development shortlist',
 'Same validation rows and the same top-10% review capacity',
 'Development validation | A snapshot is one patient at one date; captures are not unique-patient counts.',
 ['Spend about 3 minutes here. This is one development comparison, not a verified production uplift.',
 'Exact validation Lift@10%: static LightGBM 2.532829; NLP fusion 2.953506. Difference 0.420677; relative gain 16.609%, rounded to 16.6%. Same 6,797 selected snapshots: 289 versus 337 positive snapshots, a difference of 48.',
 'Lift is the positive rate in the selected group divided by the positive rate in all validation snapshots. The cohort contains 1,141 positives in 67,969 validation snapshots.',
 'Reported paired patient bootstrap interval for the lift difference: +0.009027 to +0.801666. Selection on validation makes this development evidence, not a final independent estimate.',
 'Architecture and information differ between arms: this does not isolate a text-feature-only effect. The current control is not proven to be an exact production replica. Production’s reported approximately 4.59 uses unresolved provenance and score coverage, so direct superiority cannot be claimed.',
 'COUNT and static fusion were 2.734403 and 2.786988 respectively. Static fusion leads slightly at 20% and 30%; all model-minus-LightGBM intervals at those capacities include zero.',
 'TEST is not scored in the current workflow. Independent evaluation and a verified production baseline remain future activities.'],
 [commonSource,'Previous stakeholder presentation, 1 December 2026: slides 4, 11, 14–16 and 23.']);
text(s3,'Chart heading','Validation lift at top 10%',65,231,635,35,17.5,C.muted);
const ch=s3.charts.add('bar',{position:{left:56,top:275,width:690,height:265},categories:['Static LightGBM','NLP fusion'],series:[{name:'Validation Lift@10%',values:[2.532829,2.953506],fill:C.teal}],barOptions:{direction:'column',grouping:'clustered',gapWidth:140},hasLegend:false,chartFill:C.white,plotAreaFill:C.white,chartLine:{style:'solid',fill:'none',width:0},plotAreaLine:{style:'solid',fill:'none',width:0},xAxis:{textStyle:{fontSize:'17pt',fill:C.navy},line:{style:'solid',fill:C.line,width:1},majorGridlines:null},yAxis:{min:0,max:3.5,numberFormatCode:'0.0',textStyle:{fontSize:'14pt',fill:C.muted},majorGridlines:{style:'solid',fill:C.line,width:1}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.000',textStyle:{fontSize:'20pt',bold:true,fill:C.navy}}});
applyPresentationChartFont(ch,{fontFamily:'Arial'});ch.series.getItemAt(0).apply({name:'Validation Lift@10%',points:[{idx:0,fill:C.navy},{idx:1,fill:C.teal}]});
text(s3,'Relative gain','+16.6%',800,232,400,80,45,C.teal,true);
text(s3,'Gain qualifier','relative lift over the static\ndevelopment control',802,318,400,64,19,C.navy);
text(s3,'Capture comparison','337 vs 289',800,401,400,55,28,C.navy,true);
text(s3,'Capture explanation','positive snapshots among the\nsame 6,797 selected records',802,459,400,64,18,C.muted);
rect(s3,'Limitations backdrop',56,563,1165,87,C.light);
text(s3,'Limitations','Validation selected checkpoints; TEST not scored. Production’s reported ~4.5 is not yet comparable.\nModel and inputs both changed; feature-only benefit is not established.',72,578,1125,65,15.5,C.muted);

const s4=base('Next steps | Two implementation paths',
 'Start with a feature pilot in the current AutoML',
 'Test whether the existing workflow can capture the value of richer inputs',
 'Both paths are proposals | Combined challenger results pending; production verification is a separate activity.',
 ['Allow about 7 minutes for the options and decision, leaving 2 minutes across the meeting as buffer.',
 'Preferred first: engineer timing and text-derived columns, refit the current AutoML model and compare under one protocol. This is a smaller workflow change, not proof of lower measured cost or equal lift.',
 'Second path: automate the full deep-learning model route with sequence inputs, tuning, serving and monitoring. Keep it open for later or parallel evaluation if the operating effort is justified.',
 'The +16.6% result belongs to the NLP fusion model, not the proposed augmented AutoML. The pilot must test whether the benefit transfers. A trained fusion score is not a raw input; if used in stacking, generate training scores out of fold at the patient level.',
 'Discussion decision: agree the preferred pilot, an owner and success criteria. Draft criteria are unique relevant patient captures at agreed capacity, uncertainty, run cost and stability; thresholds must be agreed before the evaluation. Keep production verification separate until model provenance and score coverage are available.',
 'No new challenger performance is claimed. Keep the detailed 1 December presentation available for questions rather than adding appendix slides.'],
 ['Previous stakeholder presentation, 1 December 2026: slides 16–19.','Last-call transcript supplied in this conversation: four-slide structure and preference for augmenting current AutoML first.',commonSource]);
for(const [i,x]of[[0,56],[1,655]]){
 rect(s4,`Option panel ${i+1}`,x,234,566,322,C.light);
 rect(s4,`Option header ${i+1}`,x,234,566,90,i===0?C.teal:C.navy);
 text(s4,`Option label ${i+1}`,i===0?'PREFERRED FIRST':'SECOND PATH',x+20,248,525,27,12,C.white,true);
 text(s4,`Panel heading ${i+1}`,i===0?'Augment current AutoML':'Deep-learning AutoML',x+20,279,525,38,23,C.white,true);
}
text(s4,'Preferred action','Add timing and text-derived features;\nrefit and validate the existing model.',76,347,526,71,20);
text(s4,'Preferred trade-off','Smaller workflow change.\nThe gain still needs to be tested.',76,453,526,71,20);
text(s4,'Alternative action','Automate the full fusion model,\nincluding tuning and deployment.',675,347,526,71,20);
text(s4,'Alternative trade-off','Retains sequence modelling; adds\nintegration and monitoring work.',675,453,526,71,20);
text(s4,'Decision prompt','Agree the pilot, owner and success criteria',60,585,1150,39,22,C.navy,true);
text(s4,'Decision detail','More unique relevant patients at the same capacity, with acceptable cost and reliable delivery.',60,627,1150,33,16.5,C.muted);

for(const d of ['previews','output','.codex-finalizer'])await fs.mkdir(path.join(work,d),{recursive:true});
const inspection=await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.name','elements.text','elements.position','notes.text']});
await fs.writeFile('deck-content.json',JSON.stringify(inspection,null,2));
for(let i=0;i<4;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(`previews/slide-${i+1}.png`,new Uint8Array(await png.arrayBuffer()));
}
const candidatePath=path.join(work,'.codex-finalizer/candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidatePath);
execFileSync(process.env.RUNTIME_PYTHON,[path.join(work,'annotate_chart_data.py'),candidatePath],{stdio:'inherit'});
const finalPath=path.join(work,'output',process.env.DECK_FILENAME||'TAK861_Executive_20261216.pptx');
await finalizePresentation({workspaceDir:work,candidatePath,finalPath,pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 explicitTotalSlideCount:4,requestedSlideCount:4,
 coverOmissionRequestQuote:'a slide with the initial problem, a slide with the different things we tried. I guess a slide with like performance. And then like a slide with like takeaways.',
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--cover-role','none','--validate-bullet-geometry','--require-native-table-slide','2'],
 requiredNativeTableOwnerSlides:[2],requiredNativeChartOwnerSlides:[3],
 fontPolicy:{basis:'reference',families:['Arial'],referencePath:process.env.REFERENCE_PPTX,referenceSha256:crypto.createHash('sha256').update(await fs.readFile(process.env.REFERENCE_PPTX)).digest('hex')},
 verifyArtifactToolImport:true,receiptPath:path.join(work,'.codex-finalizer/validation.json')});
console.log(JSON.stringify({finalPath,slideCount:4}));
