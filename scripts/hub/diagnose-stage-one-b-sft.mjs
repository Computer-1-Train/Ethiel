// Read-only; no network data materialization, training, or Hub writes.
import {execFileSync} from 'node:child_process';
import {appendFile,mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,verifyLocalFile} from './dataset-metadata.mjs';

const repo='Nexuss0781/ethiel', work=process.argv[2];
const baseRevision='4c752474e7c864ab504fbb9d48f7a2a7e4d68cbd';
const candidateRevision='f1611fb7d8c49d4ac8ad7d50145faa9bdd7a31cd';
const basePath='runs/wikipedia-en-moe-stage01b-coherence/pretrain/round-0024';
const candidatePath='runs/wikipedia-en-moe-stage01b-final-sft/sft/run-51253101683/window-03';
const tokRevision='284e1a77adb63b736c96967647930e9e45ea9a12';
const expectedBase='ea5ba75e1e8d17779a23b43e86aa82faab7582daa2333df59664b3f8815311f1';
const expectedSft='acf3020a1492e643f30e3769874813a2dd88015413ac3cb93472e274ef5feb6e';
const modes=['greedy','sample-42','sample-137'];
const msg=(p,q,sep)=>`Read the passage and answer the question using only the passage.${sep}${sep}Passage: ${p}${sep}${sep}Question: ${q}`;
const questions=[
  ['keys','Dina moves the jar holding her spare keys from the door to the pantry.','Which room contains the keys now?',['pantry','the pantry','in the pantry']],
  ['scarf','On Monday, Nuri bought a scarf that was purple. His gloves were yellow.','What color was the scarf?',['purple']],
  ['animal','The rescue center moved a fox and two owls to the new enclosure. The fox was named Piko.','Which animal was named Piko?',['fox','the fox','a fox']],
];
const rows=questions.flatMap(([id,p,q,refs])=>[[`${id}-lf`,msg(p,q,'\n'),refs,true],
  [`${id}-literal`,msg(p,q,'\\n'),refs,false]]);
rows.push(
  ['count','A box contains four red blocks and two blue blocks. How many red blocks are in the box? Answer with just a number.',['4'],true],
  ['repeat','Reply with exactly this word and nothing else: lantern',['lantern'],true],
  ['opposite','What is the opposite of hot? Answer with one word.',['cold'],true],
  ['color','Name the color of fresh snow. Answer with one word.',['white'],true],
  ['arithmetic','What is two plus one? Answer with just a number.',['3'],true],
  ['choice','Which is a fruit: an apple or a spoon? Answer with one word.',['apple'],true]);
const escape=s=>s.replace(/[\\\r\n\t]/g,c=>({'\\':'\\\\','\r':'\\r','\n':'\\n','\t':'\\t'}[c]));
const normalized=s=>s.normalize('NFC').trim().toLowerCase().replace(/[.!?]+$/,'').trim();
const notice=(title,value)=>console.log(`::notice title=${title}::${JSON.stringify(value).replace(/%/g,'%25')}`);
let phase='setup';
try {
  check(work,'Usage: diagnose-stage-one-b-sft.mjs WORK_DIR');
  await mkdir(work,{recursive:true});
  phase='load and verify checkpoint provenance';
  const baseHub=new Hub('model',repo,baseRevision), sftHub=new Hub('model',repo,candidateRevision), tokenizer=new Hub('model',repo,tokRevision);
  const base=await baseHub.json(`${basePath}/result.json`), sft=await sftHub.json(`${candidatePath}/handoff.json`);
  check(base?.round===24 && base.exactFirstPass && base.checkpoint?.sha256===expectedBase,'Wrong Stage 1B base');
  const name='best-step-5000.ethckpt';
  check(sft?.baseRevision===baseRevision && sft.baseSha256===expectedBase && sft.bestStep===5000 && sft.finished &&
    sft.bestFile===name && sft.files?.[name]?.sha256===expectedSft,'Wrong final SFT checkpoint');
  const archive=await tokenizer.json('Ethiel-7B-351/archive.json');
  const tok=join(work,'tokenizer.ethtok'), baseline=join(work,'base.ethckpt'), tuned=join(work,'sft.ethckpt');
  for(const [hub,path,dest,facts] of [[tokenizer,'Ethiel-7B-351/tokenizer.ethtok',tok,archive.files['tokenizer.ethtok']],
    [baseHub,`${basePath}/global.ethckpt`,baseline,base.checkpoint],[sftHub,`${candidatePath}/${name}`,tuned,sft.files[name]]]) {
    await hub.download(path,dest);
    await verifyLocalFile(dest,{...facts,file:path});
  }
  const input=rows.map(([id,prompt,refs])=>`${id}\tuser:${escape(prompt)}\tassistant:${escape(refs[0])}`).join('\n')+'\n';
  const report={baseRevision,candidateRevision,maxNew:32,models:{},results:Object.fromEntries(rows.map(([id,prompt,refs,primary])=>
    [id,{prompt,refs,primary}]))};
  for(const [which,ckpt,expectedPhase] of [['base',baseline,'pretrain'],['sft',tuned,'sft']]) {
    phase=`probe ${which} inference`;
    const out=execFileSync('./build/diagnose-sft',[tok,ckpt],{input,encoding:'utf8',timeout:180000});
    for(const line of out.trimEnd().split('\n')) {
      const [kind,id,a,b,c,d]=line.split('\t');
      if(kind==='model') {
        check(id===expectedPhase && Number(a)===351085056,'Wrong phase or parameter count');
        report.models[which]={phase:id,parameters:Number(a),eot:Number(b),eos:Number(c)};
      } else if(kind==='probe') {
        check(report.results[id] && [a,b,c,d].every(v=>Number.isFinite(Number(v))),'Invalid diagnostic record');
        report.results[id][which]={tokens:Number(a),cacheMaxAbsLogitDelta:Number(b),firstReferenceTokenRank:Number(c),referenceEotRank:Number(d),answers:{}};
      } else if(kind==='answer') {
        const text=Buffer.from(d??'','hex').toString('utf8');
        const data=report.results[id];
        data[which].answers[modes[Number(a)]]={text,tokens:Number(b),stop:c,pass:data.refs.includes(normalized(text))};
      } else throw new Error('Unrecognized probe line');
    }
    phase=`cross-check ${which} with production chat CLI`;
    const example=report.results['repeat'];
    const actual=execFileSync('./build/ethiel',['chat','--tokenizer',tok,'--checkpoint',ckpt,'--prompt',example.prompt,
      '--max-new','32','--temperature','0','--seed','42'],{encoding:'utf8',timeout:30000}).replace(/\n$/,'');
    check(actual===example[which].answers.greedy.text,'Diagnostic sampler and production chat output differ');
  }
  phase='save answer-level results';
  report.metrics={};
  for(const [id,entry] of Object.entries(report.results)) {
    for(const which of ['base','sft']) check(modes.every(mode=>entry[which]?.answers[mode]),`Missing ${which} ${id} answers`);
    notice('SFT inference probe',{id,refs:entry.refs,primary:entry.primary,base:entry.base,sft:entry.sft});
  }
  for(const which of ['base','sft']) {
    const all=Object.values(report.results), primary=all.filter(x=>x.primary);
    const count=list=>Object.fromEntries(modes.map(m=>[m,{passed:list.filter(x=>x[which].answers[m].pass).length,
      eot:list.filter(x=>x[which].answers[m].stop==='eot').length,total:list.length}]));
    report.metrics[which]={primary:count(primary),pairedRealNewlines:count(primary.filter(x=>x.prompt.startsWith('Read the passage'))),
      pairedLiteralNewlines:count(all.filter(x=>!x.primary)),cacheMaxAbsLogitDelta:Math.max(...all.map(x=>x[which].cacheMaxAbsLogitDelta))};
  }
  const result=JSON.stringify(report,null,2)+'\n';
  await writeFile(join(work,'report.json'),result);
  if(process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY,`\`\`\`json\n${result}\n\`\`\`\n`);
  notice('SFT inference diagnostic metrics',report.metrics);
} catch(e) {
  console.error(`::error title=SFT inference diagnostic failed::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
}
