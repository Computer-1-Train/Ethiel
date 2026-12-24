// Pinned whole-model SFT. Independent jobs evaluate only the selected checkpoint, never a live models/ alias.
import {execFileSync} from 'node:child_process';
import {appendFile,mkdir,readFile,statfs,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,datasetRevision,fileFacts,hexHash,integer,verifyLocalFile} from './dataset-metadata.mjs';
import {materializeCoherence,validateCoherence} from './prepare-language-coherence.mjs';
import {stageOneB} from './stage-one-b.mjs';

const env=process.env, bin='./build/ethiel', repo=stageOneB.modelRepo;
const sourceRevision=stageOneB.datasetRevision;
const baseRevision='4c752474e7c864ab504fbb9d48f7a2a7e4d68cbd';
const basePath=`runs/${stageOneB.series}/pretrain/round-0024`;
const baseFacts={bytes:1404340364,sha256:'ea5ba75e1e8d17779a23b43e86aa82faab7582daa2333df59664b3f8815311f1'};
const config='configs/stage-one-b-final-sft.conf';
const scopes=['sft-validation','sft-test','prose-test','answers'];
const [mode,work,scope]=process.argv.slice(2);
const notice=(title,x)=>console.log(`::notice title=${title}::${JSON.stringify(x).replace(/%/g,'%25').replace(/\r/g,'%0D').replace(/\n/g,'%0A')}`);
const summary=async s=>{if(env.GITHUB_STEP_SUMMARY) await appendFile(env.GITHUB_STEP_SUMMARY,s+'\n');};
const run=(args)=>execFileSync(bin,args,{encoding:'utf8',stdio:['ignore','pipe','inherit']}).replace(/\n$/,'');
const json=async file=>JSON.parse(await readFile(file,'utf8'));
const put=(file,data)=>writeFile(file,JSON.stringify(data,null,2)+'\n');
const fetchFile=async (hub,path,dest,facts)=>{
  check(hexHash(facts?.sha256) && Number.isSafeInteger(facts.bytes) && facts.bytes>0, 'Invalid checkpoint or file facts');
  await hub.download(path,dest);
  await verifyLocalFile(dest,{...facts,file:path});
};
const optimizerOK=name=>/^optimizer-[01]\.ethckpt$/.test(name??'');
const bestOK=name=>/^best-step-[1-9]\d{0,3}\.ethckpt$/.test(name??'');
let phase='verify invocation';
try {
  check(work && (mode==='fit'||mode==='evaluate'&&scopes.includes(scope)), 'Expected fit WORK or evaluate WORK SCOPE');
  const revision=env.SFT_HANDOFF==='initial'?'':env.SFT_HANDOFF??'', code=env.SFT_CODE_SHA;
  const origin=String(integer(env.SFT_ORIGIN?.replace(/^stage1b-final-sft-/,''),1,Number.MAX_SAFE_INTEGER,'origin run ID'));
  const window=integer(env.SFT_WINDOW,1,24,'training window');
  check(datasetRevision(code) && (mode==='fit' && window===1 ? !revision : datasetRevision(revision)), 'Missing or unexpected pinned handoff');
  const root=`runs/wikipedia-en-moe-stage01b-final-sft/sft/run-${origin}`;
  const at=w=>`${root}/window-${String(w).padStart(2,'0')}`;
  await mkdir(work,{recursive:true});
  const source=new Hub('model',repo,sourceRevision), baseHub=new Hub('model',repo,baseRevision);
  phase='verify Round 24 and prepare tokenizer';
  const result=await baseHub.json(`${basePath}/result.json`);
  check(result?.series===stageOneB.series && result.round===24 && result.exactFirstPass && result.recordsConsumed===232167 &&
    result.revision===sourceRevision && result.checkpoint?.sha256===baseFacts.sha256 && result.checkpoint.bytes===baseFacts.bytes,
    'The requested base is not the completed Stage 1B checkpoint');
  const sft=validateCoherence(await source.json('inputs/language-coherence/v1/sft.json'),'sft');
  for(const [role,records,targets] of [['train',5000,605497],['validation',500,63562],['test',200,25427]])
    check(sft[role].stats.records===records && sft[role].stats.targets===targets,`Unexpected SFT ${role} coverage`);
  const data=join(work,'data'), stateDir=join(work,'fit'), tok=join(data,'tokenizer.ethtok'), base=join(work,'base.ethckpt');
  const tokHub=new Hub('model',sft.tokenizer.repo,sft.tokenizer.revision);
  await fetchFile(tokHub,`${sft.tokenizer.folder}/tokenizer.ethtok`,tok,sft.tokenizer);
  await fetchFile(baseHub,`${basePath}/global.ethckpt`,base,baseFacts);
  const binding={schema:'ethiel.stage1b-final-sft.v1',origin,code,baseRevision,baseSha256:baseFacts.sha256,sourceRevision};
  const from=revision?new Hub('model',repo,revision):null;
  async function handoff(w,finished) {
    const doc=await from.json(`${at(w)}/handoff.json`);
    check(doc && Object.entries(binding).every(([key,value])=>doc[key]===value) && doc.window===w && doc.finished===finished &&
      Number.isSafeInteger(doc.step) && doc.step>0 && doc.step<=5000 && Number.isSafeInteger(doc.bestStep) &&
      doc.bestStep>=0 && doc.bestStep<=doc.step && (doc.bestStep===0?doc.bestFile===null:doc.bestFile===`best-step-${doc.bestStep}.ethckpt`) &&
      (finished ? ['validation-plateau','step-ceiling'].includes(doc.stopReason) : !doc.stopReason && optimizerOK(doc.latest)),
      'Invalid, mismatched or incomplete SFT handoff');
    return doc;
  }
  if(mode==='fit') {
    phase='prepare pinned training and validation data';
    for(const role of ['train','validation']) await materializeCoherence(sft,role,join(data,`${role}.ethdata`),tok);
    await put(join(data,'manifest.json'),{schema:'ethiel.sft-pilot.v1',tokenizer:sft.tokenizer,baseCheckpoint:baseFacts,
      subsets:{train:sft.train.stats,validation:sft.validation.stats}});
    await mkdir(stateDir,{recursive:true});
    const fs=await statfs(work);
    check(fs.bavail*fs.bsize>=11_800_000_000,'Insufficient scratch disk for whole-model optimizer and atomic exports');
    let previousStep=0;
    if(from) {
      phase='restore verified controller and optimizer';
      const prior=await handoff(window-1,false);
      const names=['controller.json',prior.latest,...(prior.bestFile?[prior.bestFile]:[])];
      for(const name of names) await fetchFile(from,`${at(window-1)}/${name}`,join(stateDir,name),prior.files[name]);
      const state=await json(join(stateDir,'controller.json'));
      check(state.step===prior.step && state.latest===prior.latest && state.bestFile===prior.bestFile && !state.stopReason,
        'Controller and handoff disagree');
      previousStep=state.step;
    }
    phase='whole-model fine-tuning with validation-based stopping';
    notice('Stage 1B SFT inputs verified',{baseRevision,baseSha256:baseFacts.sha256,sourceRevision,train:sft.train.stats.records,
      validation:sft.validation.stats.records,window,previousStep});
    execFileSync(process.execPath,['scripts/hub/control-sft-loss.mjs',data,base,config,stateDir],{
      env:{...env,SFT_EVAL_EVERY:'250',SFT_MIN_DELTA:'0.01',SFT_PATIENCE:'3',SFT_MAX_CHECKS:'0',
        SFT_WINDOW_SECONDS:'12600',SFT_CHUNK_SECONDS:'0'},stdio:'inherit',
    });
    phase='publish isolated SFT handoff';
    const s=await json(join(stateDir,'controller.json'));
    const finished=Boolean(s.stopReason);
    check(s.step>previousStep && optimizerOK(s.latest) && (s.bestStep===0?s.bestFile===null:bestOK(s.bestFile)), 'Invalid or non-progressing controller output');
    const names=['controller.json','loss.csv','loss.svg',...(finished?[]:[s.latest]),...(s.bestFile?[s.bestFile]:[])];
    const files={};
    for(const name of names) files[name]=await fileFacts(join(stateDir,name));
    const doc={...binding,window,finished,stopReason:s.stopReason,step:s.step,bestStep:s.bestStep,bestFile:s.bestFile,
      latest:finished?null:s.latest,assistantTokens:s.assistantTokens,validation:s.history,badChecks:s.badChecks,files};
    const store=new Hub('model',repo);
    const saved=await store.publish(`Stage 1B whole-model SFT ${origin}: window ${window}, step ${s.step}`,
      names.map(n=>[`${at(window)}/${n}`,join(stateDir,n)]),[`${at(window)}/handoff.json`,doc]);
    const oid=saved?.commit?.oid;
    check(datasetRevision(oid),'Hub did not return an immutable SFT handoff revision');
    check(JSON.stringify(await new Hub('model',repo,oid).json(`${at(window)}/handoff.json`))===JSON.stringify(doc), 'SFT handoff read-back mismatch');
    const url=`https://huggingface.co/${repo}/tree/${oid}/${at(window)}`;
    notice('Stage 1B SFT handoff',{window,step:s.step,bestStep:s.bestStep,assistantTokens:s.assistantTokens,
      stopReason:s.stopReason,baselineNll:s.history[0].valNll,bestNll:s.bestLoss,revision:oid,url});
    await summary(`Stage 1B SFT: step ${s.step}, best ${s.bestStep}, ${s.stopReason??'paused for checkpoint handoff'}. [Loss curve and checkpoint](${url})`);
    await appendFile(env.GITHUB_OUTPUT,`revision=${oid}\nfinished=${finished}\n`);
  } else {
    phase='load the immutable selected SFT checkpoint';
    const selected=await handoff(window,true);
    const candidate=selected.bestFile?join(work,'selected.ethckpt'):base;
    if(selected.bestFile) await fetchFile(from,`${at(window)}/${selected.bestFile}`,candidate,selected.files[selected.bestFile]);
    const report={scope,baseRevision,sourceRevision,candidateRevision:revision,bestStep:selected.bestStep,
      stepsRun:selected.step,stopReason:selected.stopReason,sameAsBase:candidate===base};
    if(scope==='answers') {
      phase='compare raw deterministic answers';
      report.samples=[];
      for(const [prompt,expect] of [
        ['Passage: Dina keeps her spare keys in the green jar by the door. At noon she moves the jar to the pantry.\nQuestion: Where are the spare keys now?','In the green jar in the pantry.'],
        ['Name exactly two fruits. Put one fruit on each line and do not add an introduction.','Exactly two lines; each contains one fruit.'],
        ['Explain in one sentence why a wet towel dries faster in a breeze.','A breeze carries moist air away, helping water evaporate.'],
      ]) {
        const answer=ckpt=>run(['chat','--tokenizer',tok,'--checkpoint',ckpt,'--prompt',prompt,'--max-new','48','--temperature','0','--seed','42']);
        const pair={prompt,expect,base:answer(base)};
        pair.selected=candidate===base?pair.base:answer(candidate);
        report.samples.push(pair);
        notice('Stage 1B SFT raw answer comparison',pair);
      }
    } else {
      phase=`score matched ${scope} dataset against both checkpoints`;
      const prose=scope==='prose-test';
      const m=prose?validateCoherence(await source.json('inputs/language-coherence/v1/pretrain.json'),'pretrain'):sft;
      const role=scope==='sft-validation'?'validation':'test';
      const held=join(data,`${role}.ethdata`);
      const facts=await materializeCoherence(m,role,held,tok);
      const score=checkpoint=>{
        const f=Object.fromEntries(run(['eval','--tokenizer',tok,'--checkpoint',checkpoint,'--data',held]).split(/\s+/)
          .filter(s=>s.includes('=')).map(s=>s.split('=')));
        const metrics=Object.fromEntries(['records','targets','nll','perplexity'].map(k=>[k,Number(f[k])]));
        check(metrics.records===facts.records && metrics.targets===facts.targets && Number.isFinite(metrics.nll) &&
          Number.isFinite(metrics.perplexity),'Invalid or incomplete held-out score');
        return metrics;
      };
      report.base=score(base);
      report.selected=candidate===base?report.base:score(candidate);
      notice('Stage 1B SFT paired metrics',report);
    }
    await put(join(work,'report.json'),report);
    await summary(`### ${scope}\n\n\`\`\`json\n${JSON.stringify(report,null,2)}\n\`\`\``);
  }
} catch(e) {
  notice('Stage 1B SFT error',{phase,message:e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')});
  process.exitCode=1;
}
