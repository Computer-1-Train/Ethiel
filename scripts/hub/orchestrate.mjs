import { execFileSync, spawnSync } from 'node:child_process';
import { appendFile, mkdtemp, readFile, readdir, rm, mkdir, copyFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Hub, requireThat as check, repoName } from './transport.mjs';
import { openInputStore, WIKITEXT_INPUT } from "./input-store.mjs";
import { allocationFor, fileFacts, hexHash, verifyLocalFile } from "./dataset-metadata.mjs";
import {rangeKey, isRangeManifest} from './source-ranges.mjs';
import { readManifest, downloadInput, downloadTokenizer } from "./download-input.mjs";

import {stageOneB,stageOneBSchedule,stageOneBWindow} from './stage-one-b.mjs';

const env=process.env;
const flag=(key, fallback)=>env[key] ?? fallback;
function integer(value,min,max,name) {
  check(/^\d+$/.test(String(value ?? '')) && Number(value)>=min && Number(value)<=max,`Invalid ${name} (${min}..${max})`);
  return Number(value);
}
function value(key,min,max,fallback) { return integer(flag(key,fallback),min,max,key); }
const branch=flag('HF_STATE_BRANCH','main');
check(/^[\w.-]+$/.test(branch) && branch!=='.' && branch!=='..','Invalid HF state branch');
const series=flag('SERIES','');
check(/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$/.test(series),'Invalid series name');
const phase=flag('PHASE','');
check(['pretrain','sft'].includes(phase),'PHASE must be pretrain or sft');
const target=repoName(env.HF_REPO_ID || env.HF_STATE_REPO || WIKITEXT_INPUT.repo);
const revision=flag('DATA_REVISION','');
check(/^[0-9a-f]{40}$/.test(revision),'DATA_REVISION must be an immutable Hugging Face dataset commit SHA');
const hub=new Hub('model',target,branch), data=openInputStore(revision);
const {repo:source,type:sourceType,prefix:sourcePrefix}=data.location;
const production=flag('MODEL_CHANNEL','experiment')==='production';
const coherence=env.ETHIEL_INPUT_MODE==='coherence';
const sequential=production||coherence;
check(!production || phase==='pretrain','The production channel currently accepts pretraining only');
const profile=flag('MODEL_PROFILE','dense')||'dense';
check(['dense','moe-wikipedia'].includes(profile),'Unknown model profile');
check(profile==='dense' || (production && phase==='pretrain' && env.ETHIEL_INPUT_MODE==='source') || coherence,
  'Wikipedia MoE requires the appropriate direct-Parquet training mode');
if(coherence) check(!production && profile==='moe-wikipedia' && phase==='pretrain' &&
  series===stageOneB.series && revision===stageOneB.datasetRevision && target===stageOneB.modelRepo && branch==='main',
  'Stage 1B requires the pinned coherence corpus, isolated series, and archived MoE profile');
const root=`${production?'checkpoints':'runs'}/${series}/${phase}`;
const productionCheckpoint='models/checkpoint.ethckpt';
const pilotCheckpoint='runs/wikitext2-first-test-20261220/pretrain/round-0001/global.ethckpt';
const mode=process.argv[2];
let work;
const bin=flag('ETHIEL_BINARY','./build/ethiel');
const output=async (name,v)=>env.GITHUB_OUTPUT?appendFile(env.GITHUB_OUTPUT,`${name}=${v}\n`):console.log(`${name}=${v}`);
const summary=async text=>env.GITHUB_STEP_SUMMARY?appendFile(env.GITHUB_STEP_SUMMARY,text+'\n'):console.log(text);
function run(args,capture=false) {
  if(capture) return execFileSync(bin,args,{encoding:'utf8',stdio:['ignore','pipe','inherit']}).trim();
  const r=spawnSync(bin,args,{stdio:'inherit'});
  check(r.status===0,`Ethiel ${args[0]} failed (${r.error ?? r.signal ?? r.status})`);
}
function info(args) {
  return Object.fromEntries(run(args,true).split(/\s+/).filter(s=>s.includes('=')).map(s=>s.split('=')));
}
function published(p=phase) {return production?'models':`runs/${series}/${p}/published`;}
const sameParent=(a,b)=>a?.checkpoint?.sha256===b?.checkpoint?.sha256 && a?.series===b?.series && a?.round===b?.round;
function checkProductionHead(h) {
  check(h?.channel==='production' && h.phase==='pretrain' && Number.isInteger(h.round) &&
    hexHash(h.checkpoint?.sha256) && Number.isSafeInteger(h.checkpoint.bytes) &&
    Number.isSafeInteger(h.samplesPerWorker) && h.samplesPerWorker>0,'Invalid production model metadata');
  return h;
}
async function requireProductionParent(p,r,modelHub=hub) {
  const current=await modelHub.json('models/result.json');
  const expected=r===1?p.parent:await hub.json(`${atRound(r-1)}/result.json`);
  if(r>1) checkProductionHead(expected);
  check(expected===null ? current===null : current && sameParent(checkProductionHead(current),expected),
    'Production model advanced independently; do not overwrite it. Start a new series from the current model.');
}
function atRound(r) {return `${root}/round-${String(r).padStart(4,'0')}`;}
function workerPath(r,w) {return `${atRound(r)}/worker-${String(w).padStart(2,'0')}`;}
async function roundBase(r) {
  if(r>1) return `${atRound(r-1)}/global.ethckpt`;
  if(phase==='pretrain') return `${root}/initial.ethckpt`;
  const result=await hub.json(`${published('pretrain')}/result.json`);
  check(result?.series===series && result.phase==='pretrain','Missing canonical pretraining result');
  const round=integer(result.round,1,100,'pretraining round');
  return `runs/${series}/pretrain/round-${String(round).padStart(4,'0')}/global.ethckpt`;
}
async function downloadRoundBase(r,to) {
  if(coherence && r===1) {
    await new Hub('model',stageOneB.modelRepo,stageOneB.modelRevision).download(stageOneB.modelPath,to);
    await verifyLocalFile(to,stageOneB.checkpoint);
  } else {
    await hub.download(await roundBase(r),to);
    if(sequential && r>1) await verifyLocalFile(to,(await hub.json(`${atRound(r-1)}/result.json`)).checkpoint);
  }
}
function roundAllocation(p,r,m) {
  check(m.training.length===p.workers,"Worker count must equal the number of files in the dataset manifest");
  const direct=isRangeManifest(m);
  return {schema:'ethiel.allocation.v1',series,phase,round:r,repository:source,sourceType,sourcePrefix,revision,manifestSha256:p.manifestSha256,
    ...(direct?{parquetSource:m.source}:{}),
    assignments:coherence?m.training.map((e,w)=>({worker:w,shard:w,file:`worker-${w}.ethdata`,
      identity:e.stats.identity,records:e.stats.records,targets:e.stats.targets,...stageOneBWindow(e.stats.records,p.rounds,r)})):
      allocationFor(m,production?1:r).map(a=>{
      const e=m.training[a.shard];
      return {worker:a.worker,shard:a.shard,file:e.file,...(direct?{rangeKey:rangeKey(e),sourceRows:e.sourceRows,ranges:e.ranges}
        :{identity:e.identity,records:e.records,targets:e.targets})};
    })};
}
async function verifyAllocation(p,r,m,create=false) {
  const path=`${atRound(r)}/allocation.json`, wanted=roundAllocation(p,r,m), current=await hub.json(path);
  if(current) check(JSON.stringify(current)===JSON.stringify(wanted),"Stored round allocation differs from the pinned dataset plan");
  else {
    check(create,"Missing round allocation; run the plan job first");
    await hub.publish(`Allocate ${series} ${phase} round ${r}`,[],[path,wanted]);
  }
  return wanted.assignments;
}
function validateMarker(m,p,r,a) {
  const datasetMatches=a.rangeKey?m?.rangeKey===a.rangeKey && /^\d+$/.test(m.dataset??'') &&
    Number.isSafeInteger(m.weight) && Number.isSafeInteger(m.records) && m.records>0 && m.weight>=m.records
    :m?.weight===a.targets && m?.dataset===a.identity;
  const steps=a.steps??p.steps, offset=coherence?a.recordOffset:production?recordOffset(p,r):null;
  check(m && m.round===r && m.worker===a.worker && m.dataShard===a.shard && m.phase===phase && m.series===series &&
    m.revision===revision && m.manifestSha256===p.manifestSha256 && Number.isInteger(m.step) && m.step>0 && m.step<=steps &&
    datasetMatches && m.done===(m.step===steps) && (offset===null || m.recordOffset===offset) &&
    (!coherence || m.records===a.records && m.plannedSteps===a.steps),"Invalid or mismatched worker marker");
  return m;
}
function recordOffset(p,r) {
  return integer(p.startOffset+(r-1)*p.steps*p.batch,0,4294967295,'production record offset');
}
async function head() {
  const plan=await hub.json(`${root}/plan.json`);
  check(plan && plan.source===source && (plan.sourceType??'dataset')===sourceType && (plan.sourcePrefix??'')===sourcePrefix && plan.revision===revision && plan.phase===phase && plan.strategy==='parameter-partitions-v2' &&
    typeof plan.manifestSha256==='string' && (!coherence || plan.channel==='coherence-candidate') && (!production || plan.channel==='production') && (plan.modelProfile??'dense')===profile,"Missing or mismatched phase plan");
  return plan;
}
async function markers(p,r,assignments) {
  return Promise.all(assignments.map(async a=>{
    const m=await hub.json(`${workerPath(r,a.worker)}/state.json`); return m?validateMarker(m,p,r,a):null;
  }));
}
async function plan() {
  const r=value('ROUND',1,100,1), window=value('WINDOW',1,20,1);
  const config=coherence?stageOneB.config:flag('ETHIEL_CONFIG',profile==='moe-wikipedia'?'configs/production-wikipedia-moe.conf':production?'configs/production-wikitext103.conf':`configs/actions-${phase}.conf`);
  const git=execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
  const contents=await readFile(config,'utf8');
  const steps=integer(contents.match(/^\s*steps\s*=\s*(\d+)\s*(?:#.*)?$/m)?.[1],1,1000000,'steps');
  const {manifest,sha256}=await readManifest(data,phase);
  const desired={series,phase,source,sourceType,sourcePrefix,revision,git,config,steps,workers:value('WORKERS',2,20,20),rounds:value('ROUNDS',1,100,4),
    windows:value('MAX_WINDOWS',1,20,8), strategy:'parameter-partitions-v2', manifestSha256:sha256,
    ...(isRangeManifest(manifest)?{parquetSource:manifest.source}:{}),
    ...(profile!=='dense'?{modelProfile:profile}:{})};
  if(coherence) {
    const batch=integer(contents.match(/^\s*batch\s*=\s*(\d+)\s*$/m)?.[1],1,1,'Stage 1B batch');
    const warmup=integer(contents.match(/^\s*warmup\s*=\s*(\d+)\s*$/m)?.[1],0,steps,'Stage 1B warmup');
    check(desired.workers===20,'Stage 1B requires twenty tensor owners');
    const schedule=stageOneBSchedule(manifest,steps,warmup);
    Object.assign(desired,{channel:'coherence-candidate',batch,rounds:schedule.rounds,
      initialization:'archived-stage-one',parent:stageOneB,recordCounts:schedule.records});
  }
  check(r<=desired.rounds && window<=desired.windows,'Round or window is outside the fixed plan');
  roundAllocation(desired,r,manifest);
  if(r>1) check(await hub.json(`${atRound(r-1)}/result.json`),'Previous round is not committed');
  const current=await hub.json(`${root}/plan.json`);
  const complete=await hub.json(`${atRound(r)}/result.json`);
  if(production) {
    const batch=integer(contents.match(/^\s*batch\s*=\s*(\d+)\s*(?:#.*)?$/m)?.[1],1,65536,'batch');
    const live=current?null:await hub.json('models/result.json');
    const parent=current?current.parent:live?checkProductionHead(live):null;
    if(parent) check(parent.workers===desired.workers,'Production channel must keep the same number of owners');
    const previousProfile=parent?.modelProfile??'dense';
    check(profile!=='dense' || previousProfile==='dense','Refusing to replace a MoE production checkpoint with dense weights');
    if(profile==='moe-wikipedia' && previousProfile==='dense' && !hub.local) {
      check(parent?.series==='wikitext103-production-20261220' && parent.round>=10,
        'The dense WikiText-103 production stage must finish before switching model architecture');
      check(manifest.source?.repo==='wikimedia/wikipedia' && desired.workers===20,'Use the 20-shard English Wikipedia source manifest');
    }
    if(profile!=='dense') desired.initialization=parent && previousProfile===profile?'checkpoint':'fresh-moe';
    const startOffset=previousProfile===profile && parent?.revision===revision && parent.sourcePrefix===sourcePrefix?parent.samplesPerWorker:0;
    Object.assign(desired,{channel:'production',batch,parent,startOffset});
    recordOffset(desired,r);
    if(!complete) await requireProductionParent(desired,r);
  }
  if(current) check(JSON.stringify(current)===JSON.stringify(desired),'Plan changed: reuse the original inputs and commit or choose a new series');
  else {
    check(r===1 && window===1,'New series must start at round 1, window 1');
    if(phase==='sft') check(await hub.json(`${published('pretrain')}/result.json`),'SFT needs a published pretraining run under the same series');
    await hub.ensureTracking();
    const files=[];
    if(coherence) await summary(`Bootstrap uses the pinned, SHA-256-verified Stage 1 archive at ${stageOneB.modelRevision}. No model is promoted.`);
    if(phase==='pretrain' && !coherence) {
      const tok=join(work,'tokenizer.ethtok'), base=join(work,'initial.ethckpt');
      await downloadTokenizer(data,manifest,tok);
      if(production && desired.initialization!=='fresh-moe') {
        const seed=desired.parent?productionCheckpoint:pilotCheckpoint;
        await hub.download(seed,base);
        if(desired.parent) await verifyLocalFile(base,desired.parent.checkpoint);
        const meta=info(['inspect','--tokenizer',tok,'--checkpoint',base]);
        check(meta.phase==='pretrain' && meta.optimizer==='0' && (Number(meta.experts??1)>1)===(profile==='moe-wikipedia'),
          'Production seed must be canonical pretrained weights with the selected architecture');
        await summary(`Production bootstrap checkpoint: ${seed} (step ${meta.step}).`);
      } else {
        run(['init','--tokenizer',tok,'--config',config,'--out',base]);
        if(desired.initialization==='fresh-moe') await summary('Fresh MoE initialization; the previous dense model is not the training seed.');
      }
      files.push([await roundBase(1),base]);
    }
    await hub.publish(`Initialize ${series} ${phase}`,files,[`${root}/plan.json`,desired]);
  }
  const assignments=await verifyAllocation(desired,r,manifest,true);
  const pending=complete?[]:(await markers(desired,r,assignments)).flatMap((m,i)=>m?.done?[]:[{worker:assignments[i].worker,shard:assignments[i].shard}]);
  await output('matrix',JSON.stringify({include:pending})); await output('has_work',String(pending.length>0));
  await summary(`${series} / ${phase}: round ${r}/${desired.rounds}, window ${window}/${desired.windows}, ${pending.length} pending workers.`);
  if(desired.parquetSource) await summary(`Parquet source: ${desired.parquetSource.repo}@${desired.parquetSource.revision}; no dataset files published.`);
  await summary(`Allocation (worker → data shard): ${assignments.map(a=>`${a.worker}→${a.shard}`).join(', ')}.`);
}
async function worker() {
  const p=await head(), r=value('ROUND',1,p.rounds,1), w=value('WORKER',0,p.workers-1);
  const {manifest}=await readManifest(data,phase,p.manifestSha256);
  const assigned=(await verifyAllocation(p,r,manifest))[w];
  check(value('DATA_SHARD',0,p.workers-1)===assigned.shard,"GitHub matrix shard does not match the round allocation");
  const dir=workerPath(r,w), state=await hub.json(`${dir}/state.json`);
  if(state && validateMarker(state,p,r,assigned).done) return;
  const started=Date.now(), budget=value('TRAIN_SECONDS',1,17100,17100);
  const tok=join(work,'tokenizer.ethtok'), dataset=join(work,'shard.ethdata');
  const base=join(work,'base.ethckpt'), checkpoint=join(work,'worker.ethpart');
  const entry=await downloadInput({data,manifest,role:'worker',shard:assigned.shard,tok,path:dataset,bin});
  await downloadRoundBase(r,base);
  const t=['--tokenizer',tok], d=[...t,'--data',dataset];
  const weight=entry.targets, steps=assigned.steps??p.steps;
  let config=p.config;
  if(coherence) {
    config=join(work,'worker.conf');
    await writeFile(config,(await readFile(p.config,'utf8')).replace(/^steps=\d+$/m,`steps=${steps}`));
  }
  const args=[phase==='sft'?'finetune':'pretrain','--config',config,'--seed-offset',String(sequential?0:r-1),
    '--from',base,'--parts',String(p.workers),'--part',String(w),'--round',String(r)];
  if(sequential) args.push('--record-offset',String(coherence?assigned.recordOffset:recordOffset(p,r)));
  let step=state?.step ?? 0;
  if(state) {
    check(state.dataset===entry.identity && state.weight===weight && (!assigned.rangeKey || state.records===entry.records),'Worker data changed since checkpoint');
    await hub.download(`${dir}/checkpoint.ethpart`,checkpoint);
    const recovered=info(['partition-info',...t,'--checkpoint',checkpoint]);
    check(Number(recovered.step)===step && recovered.optimizer==='1','Partition checkpoint and marker disagree');
  }
  const interval=sequential?value('TRAIN_PUBLISH_STEPS',1,1000000,coherence?250:1000):steps;
  while(step<steps) {
    const remaining=budget-Math.floor((Date.now()-started)/1000);
    if(remaining<=0 && step>(state?.step ?? 0)) return; // a recoverable checkpoint was just published
    check(remaining>0,'Input transfer exhausted the worker budget');
    const until=Math.min(steps,(Math.floor(step/interval)+1)*interval);
    const recovery=step?['--recover',checkpoint]:[];
    run([...args,...recovery,...d,'--out',checkpoint,'--until',String(until),'--seconds',String(remaining),
      '--save-every',production?'250':'25','--log-every',production?'100':'5']);
    const saved=info(['partition-info',...t,'--checkpoint',checkpoint]);
    step=integer(saved.step,step+1,until,'partition checkpoint step');
    const done=step===steps;
    check(Number(saved.part)===w && Number(saved.parts)===p.workers && Number(saved.round)===r &&
      saved.dataset===entry.identity && saved.optimizer===(done?'0':'1'),'Unexpected partition output');
    const marker={series,phase,revision,round:r,worker:w,dataShard:assigned.shard,manifestSha256:p.manifestSha256,step,done,weight,dataset:entry.identity};
    if(assigned.rangeKey) Object.assign(marker,{rangeKey:assigned.rangeKey,records:entry.records});
    if(production) marker.recordOffset=recordOffset(p,r);
    if(coherence) Object.assign(marker,{recordOffset:assigned.recordOffset,plannedSteps:steps,records:entry.records});
    await hub.publish(`${series} ${phase} round ${r} partition ${w} step ${step}`,
      [[`${dir}/checkpoint.ethpart`,checkpoint]],[`${dir}/state.json`,marker]);
    console.log(`Checkpoint stored: worker=${w} shard=${assigned.shard} step=${step}/${steps}`);
    if(done || step<until || !sequential) {
      await summary(`Partition ${w} (${entry.file}, ${entry.records} records, ${entry.targets} targets): ${step}/${steps} updates (${done?'complete; owned tensors stored':'paused; owned tensors and optimizer stored'}).`);
      break;
    }
  }
}
async function finish() {
  const p=await head(), r=value('ROUND',1,p.rounds,1), window=value('WINDOW',1,p.windows,1), dir=atRound(r);
  const {manifest:inputMetadata}=await readManifest(data,phase,p.manifestSha256);
  const assignments=await verifyAllocation(p,r,inputMetadata);
  let result=await hub.json(`${dir}/result.json`);
  if(!result) {
    if(production) await requireProductionParent(p,r);
    const entries=await markers(p,r,assignments);
    if(entries.some(m=>!m?.done)) {
      check(window<p.windows,'Window limit reached. Check the Hub worker markers/logs; no further workflow was queued.');
      await output('next_round',r); await output('next_window',window+1);
      await summary('Not all workers reached the round target; only pending workers will resume.'); return;
    }
    const tok=join(work,'tokenizer.ethtok'), validation=join(work,'validation.ethdata');
    await downloadInput({data,manifest:inputMetadata,role:'validation',tok,path:validation,bin});
    const t=['--tokenizer',tok], manifest=join(work,'partitions.txt'), global=join(work,'global.ethckpt');
    const base=join(work,'base.ethckpt'); await downloadRoundBase(r,base);
    for(const m of entries) {
      const file=join(work,`worker-${m.worker}.ethpart`);
      await hub.download(`${workerPath(r,m.worker)}/checkpoint.ethpart`,file);
      const shard=info(['partition-info',...t,'--checkpoint',file]);
      check(Number(shard.part)===m.worker && shard.dataset===m.dataset,'Completed checkpoint does not match the assigned shard');
      await appendFile(manifest,`${file}\n`);
    }
    const ownerSteps=assignments.map(a=>a.steps??p.steps), maxSteps=Math.max(...ownerSteps);
    run(['assemble',...t,'--base',base,'--manifest',manifest,'--phase',phase,'--parts',String(p.workers),
      '--round',String(r),'--step',String(maxSteps),'--out',global,...(coherence?['--owner-steps',ownerSteps.join(',')]:[])]);
    const metrics=info(['eval',...t,'--checkpoint',global,'--data',validation]);
    result={series,phase,source,sourceType,sourcePrefix,revision,manifestSha256:p.manifestSha256,round:r,workers:p.workers,workerSteps:p.steps,validation:metrics};
    if(p.parquetSource) result.parquetSource=p.parquetSource;
    if(p.modelProfile) Object.assign(result,{modelProfile:p.modelProfile,initialization:r===1?p.initialization:'checkpoint'});
    if(production) Object.assign(result,{channel:'production',git:p.git,
      checkpoint:await fileFacts(global),samplesPerWorker:recordOffset(p,r)+p.steps*p.batch,
      previous:r===1?(p.initialization==='fresh-moe'?null:p.parent?{series:p.parent.series,round:p.parent.round,checkpoint:p.parent.checkpoint}:pilotCheckpoint)
        :{series,round:r-1,checkpoint:(await hub.json(`${atRound(r-1)}/result.json`)).checkpoint}});
    if(coherence) Object.assign(result,{channel:'coherence-candidate',checkpoint:await fileFacts(global),workerSteps:ownerSteps,
      recordsConsumed:assignments.reduce((n,a)=>n+a.recordOffset+a.steps,0),exactFirstPass:r===p.rounds,
      previous:r===1?stageOneB.modelRevision:`${atRound(r-1)}/global.ethckpt`});
    // Stage 1B retains an internal native base for later SFT. No indexed promotion here.
    // Production promotes every consolidated round. Legacy experiments export the final round.
    const files=[[`${dir}/global.ethckpt`,global]];
    if(!coherence && (production || r===p.rounds)) {
      const bundle=join(work,'bundle'); await mkdir(bundle);
      run(['export',...t,'--checkpoint',global,'--out',join(bundle,'model.safetensors.index.json'),'--shard-count',String(p.workers)]);
      await copyFile(tok,join(bundle,'tokenizer.ethtok'));
      for(const file of await readdir(bundle)) files.push([`${published()}/${file}`,join(bundle,file)]);
      if(production) files.push([productionCheckpoint,global]);
      files.push([`${published()}/result.json`,new Blob([JSON.stringify(result)+'\n'])]);
    }
    const modelParent=production && !hub.local?await hub.snapshotModel():null;
    if(production) await requireProductionParent(p,r,modelParent ?? hub);
    const committed=await hub.publish(`${series} ${phase} assemble round ${r}`,files,[`${dir}/result.json`,result],modelParent?.revision);
    if(production && !hub.local) {
      const oid=committed?.commit?.oid;
      check(/^[0-9a-f]{40}$/.test(oid ?? ''),'Missing production model revision');
      const publishedHub=new Hub('model',target,oid);
      check(sameParent(await publishedHub.json('models/result.json'),result),'Published production metadata read-back failed');
      const probe=join(work,'published.ethckpt');
      await publishedHub.download(productionCheckpoint,probe);
      await verifyLocalFile(probe,result.checkpoint);
      await output('model_revision',oid);
      console.log(`::notice title=Production model published::${target}/models at ${oid}; round ${r}/${p.rounds}`);
    }
  }
  await summary(`Round ${r}/${p.rounds} consolidated. Validation: ${JSON.stringify(result.validation)}`);
  if(coherence && r===p.rounds) {
    const pinned=await hub.snapshotModel();
    const final=await pinned.json(`${dir}/result.json`);
    check(sameParent(final,result) && final.exactFirstPass,'Stage 1B final candidate read-back failed');
    if(!hub.local) await output('model_revision',pinned.revision);
    console.log(`::notice title=Stage 1B candidate finished::${dir}/global.ethckpt, ${result.recordsConsumed} records; not promoted.`);
  }
  await output('next_round',r<p.rounds?r+1:0); await output('next_window',r<p.rounds?1:0);
}
async function test() {
  const requested=flag('MODEL_REVISION','');
  check(!requested || /^[0-9a-f]{40}$/.test(requested),'Invalid model revision');
  const modelHub=requested?new Hub('model',target,requested):production?await hub.snapshotModel():hub;
  if(coherence) {
    check(requested,'Stage 1B evaluation requires a pinned candidate revision');
    const saved=await modelHub.json(`${root}/plan.json`);
    const last=integer(saved?.rounds,1,100,'Stage 1B final round');
    const result=await modelHub.json(`${atRound(last)}/result.json`);
    check(result?.series===series && result.exactFirstPass && result.revision===revision,'Missing completed Stage 1B candidate');
    const {manifest}=await readManifest(data,phase,result.manifestSha256);
    const tok=join(work,'tokenizer.ethtok'), heldout=join(work,'test.ethdata'), ckpt=join(work,'candidate.ethckpt');
    await downloadInput({data,manifest,role:'test',tok,path:heldout,bin});
    await modelHub.download(`${atRound(last)}/global.ethckpt`,ckpt);
    await verifyLocalFile(ckpt,result.checkpoint);
    const metrics=info(['eval','--tokenizer',tok,'--checkpoint',ckpt,'--data',heldout]);
    await summary(`Stage 1B candidate held-out test: ${JSON.stringify(metrics)}`);
    console.log(`::notice title=Stage 1B held-out base evaluation::${JSON.stringify(metrics)}`);
    const archived=join(work,'archived.ethckpt');
    await downloadRoundBase(1,archived);
    const continuations=[];
    for(const prompt of [
      'Maya left her blue notebook on the bus. When she got to school,',
      'Plants bend toward a window because',
      'The rain had stopped, but the path through the woods was still',
    ]) {
      const generate=checkpoint=>execFileSync(bin,['generate','--tokenizer',tok,'--checkpoint',checkpoint,'--prompt',prompt,
        '--max-new','40','--temperature','0.7','--top-k','20','--seed','42'],{encoding:'utf8'}).replace(/\n$/,'');
      const pair={prompt,stage1:generate(archived),stage1b:generate(ckpt)};
      continuations.push(pair);
      const escaped=JSON.stringify(pair).replace(/%/g,'%25').replace(/\r/g,'%0D').replace(/\n/g,'%0A');
      console.log(`::notice title=Stage 1B raw coherence comparison::${escaped}`);
    }
    await summary('Raw Stage 1 versus Stage 1B completions (not a release gate):');
    for(const pair of continuations) await summary('```json\n'+JSON.stringify(pair)+'\n```');
    return;
  }
  const result=await modelHub.json(`${published()}/result.json`);
  check((result?.modelProfile??'dense')===profile,'Published model architecture does not match the requested profile');
  check(result && result.series===series && revision===result.revision && source===result.source && (result.sourcePrefix??'')===sourcePrefix && typeof result.manifestSha256==='string','Published result missing or dataset revision differs from the training plan');
  const index=join(work,'model.safetensors.index.json'), tok=join(work,'tokenizer.ethtok'), heldout=join(work,'test.ethdata');
  await modelHub.download(`${published()}/model.safetensors.index.json`,index);
  const {weight_map}=JSON.parse(await readFile(index,'utf8'));
  for(const file of new Set(Object.values(weight_map))) {
    check(/^model-\d{5}-of-\d{5}\.safetensors$/.test(file),'Invalid shard filename');
    await modelHub.download(`${published()}/${file}`,join(work,file));
  }
  const {manifest}=await readManifest(data,phase,result.manifestSha256);
  await downloadInput({data,manifest,role:'test',tok,path:heldout,bin});
  const publishedTok=join(work,'published-tokenizer.ethtok');
  await modelHub.download(`${published()}/tokenizer.ethtok`,publishedTok);
  await verifyLocalFile(publishedTok,manifest.tokenizer);
  const metrics=info(['eval','--tokenizer',tok,'--checkpoint',index,'--data',heldout]);
  const report=`Held-out ${series}/${phase} test (round ${result.round}): ${JSON.stringify(metrics)}`;
  await summary(report);
  if(env.GITHUB_STEP_SUMMARY) {
    console.log(`::notice title=Held-out model evaluation::${report}`);
    console.log(`::notice title=Training validation::${JSON.stringify(result.validation)}`);
  }
}
try {
  const action={plan,worker,finish,test}[mode]; check(action,'Expected plan, worker, finish or test');
  work=await mkdtemp(join(tmpdir(),'ethiel-actions-')); await action();
} catch (e) {
  console.error(`Ethiel workflow: ${e.message}`); process.exitCode=1;
} finally { if(work) await rm(work,{recursive:true,force:true}); }
