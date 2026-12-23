// Single coherent CPU model. Only validation loss drives early stopping; test data is never scored here.
import {execFileSync} from 'node:child_process';
import {mkdir, readFile, realpath, rename, rm, writeFile} from 'node:fs/promises';
import {join,relative} from 'node:path';
import {performance} from 'node:perf_hooks';
import {check,datasetInfo,fileFacts,integer,verifyLocalFile} from './dataset-metadata.mjs';

const [dataArg,baseArg,configArg,runArg]=process.argv.slice(2);
const bin='./build/ethiel';
const run=(args)=>{
  const telemetry=process.env.SFT_TIME_LOG;
  const timing=telemetry?['-a','-o',telemetry,'-f',`${args[0]}\t%M\t%e`,bin]:[];
  return execFileSync(telemetry?'/usr/bin/time':bin,[...timing,...args],{
    encoding:'utf8',stdio:['ignore','pipe','inherit'],maxBuffer:16*1024*1024,
  });
};
const fields=(s)=>Object.fromEntries(s.trim().split(/\s+/).filter(w=>w.includes('=')).map(w=>w.split('=')));
const readJSON=async p=>JSON.parse(await readFile(p,'utf8'));
async function atom(path,text) {await writeFile(`${path}.new`,text); await rename(`${path}.new`,path);}
let lock;
try {
  check(dataArg && baseArg && configArg && runArg,'Usage: node scripts/hub/control-sft-loss.mjs PREPARED_DIR BASE.ethckpt CONFIG RUN_DIR');
  const data=await realpath(dataArg), base=await realpath(baseArg), config=await realpath(configArg);
  await mkdir(runArg,{recursive:true});
  const dir=await realpath(runArg), contains=p=>{const r=relative(dir,p);return r==='' || (r!=='..' && !r.startsWith('../'));};
  check(!contains(data) && !contains(base) && !contains(config),'Use a separate run directory; it must not contain any input');
  const guard=join(dir,'controller.lock');
  await mkdir(guard); lock=guard;
  const interval=integer(process.env.SFT_EVAL_EVERY??100,1,100000,'SFT_EVAL_EVERY');
  const patience=integer(process.env.SFT_PATIENCE??3,1,100,'SFT_PATIENCE');
  const seconds=integer(process.env.SFT_CHUNK_SECONDS??0,0,17100,'SFT_CHUNK_SECONDS');
  const budget=integer(process.env.SFT_WINDOW_SECONDS??0,0,17100,'SFT_WINDOW_SECONDS');
  const started=performance.now();
  const maxChecks=integer(process.env.SFT_MAX_CHECKS??0,0,100000,'SFT_MAX_CHECKS');
  const minDelta=Number(process.env.SFT_MIN_DELTA??0.01);
  check(minDelta>0 && Number.isFinite(minDelta),'SFT_MIN_DELTA must be finite and positive');
  const settings=await readFile(config,'utf8');
  const configNumber=(key,min,max)=>integer(settings.match(new RegExp(`^\\s*${key}\\s*=\\s*(\\d+)\\s*(?:#.*)?$`,'m'))?.[1],min,max,key);
  const ceiling=configNumber('steps',1,1000000), batch=configNumber('batch',1,65536);
  const tok=join(data,'tokenizer.ethtok'), train=join(data,'train.ethdata'), valid=join(data,'validation.ethdata');
  const manifest=await readJSON(join(data,'manifest.json'));
  check(manifest.schema==='ethiel.sft-pilot.v1','Expected a prepared SFT manifest');
  for(const [file,facts] of [[tok,manifest.tokenizer],[base,manifest.baseCheckpoint],
    [train,manifest.subsets.train],[valid,manifest.subsets.validation]]) await verifyLocalFile(file,{...facts,file});
  const trainInfo=datasetInfo(bin,tok,train), validInfo=datasetInfo(bin,tok,valid);
  check(trainInfo.phase==='sft' && validInfo.phase==='sft' && trainInfo.identity!==validInfo.identity,
    'Training and validation must be distinct assistant-masked SFT datasets');
  const fingerprint={base:manifest.baseCheckpoint.sha256,tokenizer:manifest.tokenizer.sha256,train:manifest.subsets.train.sha256,
    validation:manifest.subsets.validation.sha256,config:(await fileFacts(config)).sha256,interval,patience,minDelta};
  const t=['--tokenizer',tok], statePath=join(dir,'controller.json');
  function score(path) {
    const f=fields(run(['eval',...t,'--data',valid,'--checkpoint',path]));
    const nll=Number(f.nll);
    check(Number.isFinite(nll) && nll>=0 && Number(f.records)===validInfo.records &&
      Number(f.targets)===validInfo.targets,'Incomplete or invalid full validation score');
    return nll;
  }
  let s;
  try {s=await readJSON(statePath);} catch(e) {if(e.code!=='ENOENT') throw e;}
  if(s) {
    check(JSON.stringify(fingerprint)===JSON.stringify(s.fingerprint),'Controller settings or verified inputs changed; use a different run directory');
    check(s.latest===null || /^optimizer-[01]\.ethckpt$/.test(s.latest),'Invalid optimizer path in controller journal');
    check(s.bestFile===null || /^best-step-\d+\.ethckpt$/.test(s.bestFile),'Invalid best model path in controller journal');
  } else {
    const nll=score(base);
    s={fingerprint,step:0,assistantTokens:0,badChecks:0,anchor:nll,bestLoss:nll,bestStep:0,bestFile:null,latest:null,
      pending:{nllSum:0,targets:0},history:[{step:0,assistantTokens:0,trainNll:null,valNll:nll}],stopReason:null};
    await atom(statePath,JSON.stringify(s,null,2)+'\n');
  }
  async function chart() {
    const csv=['step,assistant_tokens,train_nll,validation_nll',...s.history.map(r=>`${r.step},${r.assistantTokens},${r.trainNll??''},${r.valNll}`)];
    await atom(join(dir,'loss.csv'),csv.join('\n')+'\n');
    const all=s.history.flatMap(v=>[v.valNll,...(v.trainNll===null?[]:[v.trainNll])]);
    const low=Math.min(...all), span=Math.max(0.01,Math.max(...all)-low), end=s.assistantTokens||1;
    const line=(key,color)=>{
      const pts=s.history.filter(v=>v[key]!==null).map(v=>`${(60+660*v.assistantTokens/end).toFixed(1)},${(275-230*(v[key]-low)/span).toFixed(1)}`);
      return `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="2"/>`+
        pts.map(p=>{const [cx,cy]=p.split(',');return `<circle cx="${cx}" cy="${cy}" r="3" fill="${color}"/>`;}).join('');
    };
    await atom(join(dir,'loss.svg'),`<svg xmlns="http://www.w3.org/2000/svg" width="760" height="325" viewBox="0 0 760 325"><rect width="760" height="325" fill="white"/><path d="M60 35V275H725" stroke="#334155" fill="none"/><g font-family="sans-serif" font-size="13"><text x="60" y="22" fill="#075985">Validation NLL</text><text x="205" y="22" fill="#9a3412">Training interval NLL</text><text x="8" y="49">${(low+span).toFixed(2)}</text><text x="8" y="275">${low.toFixed(2)}</text><text x="60" y="298">0</text><text x="685" y="298">${end}</text><text x="315" y="319">Assistant targets processed</text></g>${line('valNll','#075985')}${line('trainNll','#9a3412')}</svg>\n`);
  }
  await chart();
  let checks=0;
  while(!s.stopReason && s.step<ceiling) {
    const remaining=budget?Math.floor(budget-(performance.now()-started)/1000):0;
    if(budget && remaining<60) {console.log(`Window ended at step ${s.step}; checkpoint retained.`); break;}
    const slice=budget?Math.min(seconds||remaining,remaining):seconds;
    const goal=Math.min(ceiling,(Math.floor(s.step/interval)+1)*interval);
    const next=s.latest==='optimizer-0.ethckpt'?'optimizer-1.ethckpt':'optimizer-0.ethckpt';
    const dest=join(dir,next);
    await rm(dest,{force:true});
    const args=s.step?['resume','--from',join(dir,s.latest)]:['finetune','--from',base,'--config',config];
    const log=run([...args,...t,'--data',train,'--out',dest,'--until',String(goal),'--save-every','0',
      '--log-every','1','--seconds',String(slice)]);
    const rows=log.split('\n').filter(l=>l.startsWith('train step=')).map(fields);
    check(rows.length>0 && rows.length<=goal-s.step,'No valid training progress');
    for(const [i,r] of rows.entries()) {
      const nll=Number(r.nll), targets=integer(r.targets,1,Number.MAX_SAFE_INTEGER,'assistant targets');
      check(Number(r.step)===s.step+i+1 && Number.isFinite(nll) && nll>=0,'Invalid training loss trace');
      s.pending.nllSum+=targets*nll;
      s.pending.targets+=targets;
      s.assistantTokens+=targets;
    }
    const old=s.latest, oldBest=s.bestFile;
    s.step+=rows.length;
    s.latest=next;
    if(s.step===goal) {
      ++checks;
      const valNll=score(dest);
      const r={step:s.step,assistantTokens:s.assistantTokens,trainNll:s.pending.nllSum/s.pending.targets,valNll};
      s.history.push(r);
      s.pending={nllSum:0,targets:0};
      if(valNll<s.bestLoss) {
        s.bestLoss=valNll; s.bestStep=s.step; s.bestFile=`best-step-${s.step}.ethckpt`;
        run(['export',...t,'--checkpoint',dest,'--out',join(dir,s.bestFile)]);
      }
      if(s.anchor-valNll>=minDelta) {s.anchor=valNll;s.badChecks=0;}
      else ++s.badChecks;
      if(s.badChecks>=patience) s.stopReason='validation-plateau';
      else if(s.step>=ceiling) s.stopReason='step-ceiling';
      console.log(JSON.stringify({...r,batch,badChecks:s.badChecks,bestStep:s.bestStep,stopReason:s.stopReason}));
    }
    await atom(statePath,JSON.stringify(s,null,2)+'\n');
    await chart();
    if(old) await rm(join(dir,old),{force:true});
    if(oldBest && oldBest!==s.bestFile) await rm(join(dir,oldBest),{force:true});
    if(!s.stopReason && (s.step<goal || (maxChecks && checks>=maxChecks))) { console.log(`Paused at step ${s.step}; rerun the same command to resume.`); break; }
  }
  console.log(JSON.stringify({stopReason:s.stopReason,bestStep:s.bestStep,bestValidationNll:s.bestLoss,
    selectedCheckpoint:s.bestFile?join(dir,s.bestFile):base,assistantTokens:s.assistantTokens}));
} catch(e) {console.error(e.message);process.exitCode=1;}
finally {if(lock) await rm(lock,{recursive:true,force:true});}
