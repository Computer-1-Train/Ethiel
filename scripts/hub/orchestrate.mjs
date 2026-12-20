import { execFileSync, spawnSync } from 'node:child_process';
import { appendFile, mkdtemp, readFile, readdir, rm, mkdir, copyFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Hub, requireThat as check, repoName } from './transport.mjs';
import { openInputStore, WIKITEXT_INPUT } from "./input-store.mjs";
import { allocationFor, verifyLocalFile } from "./dataset-metadata.mjs";
import { readManifest, downloadInput, downloadTokenizer } from "./download-input.mjs";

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
const root=`runs/${series}/${phase}`;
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
function published(p=phase) {return `runs/${series}/${p}/published`;}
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
function roundAllocation(p,r,m) {
  check(m.training.length===p.workers,"Worker count must equal the number of files in the dataset manifest");
  return {schema:'ethiel.allocation.v1',series,phase,round:r,repository:source,sourceType,sourcePrefix,revision,manifestSha256:p.manifestSha256,
    assignments:allocationFor(m,r).map(a=>({worker:a.worker,shard:a.shard,file:m.training[a.shard].file,
      identity:m.training[a.shard].identity,records:m.training[a.shard].records,targets:m.training[a.shard].targets}))};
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
  check(m && m.round===r && m.worker===a.worker && m.dataShard===a.shard && m.phase===phase && m.series===series &&
    m.revision===revision && m.manifestSha256===p.manifestSha256 && Number.isInteger(m.step) && m.step>0 && m.step<=p.steps &&
    m.weight===a.targets && m.dataset===a.identity && m.done===(m.step===p.steps),"Invalid or mismatched worker marker");
  return m;
}
async function head() {
  const plan=await hub.json(`${root}/plan.json`);
  check(plan && plan.source===source && (plan.sourceType??'dataset')===sourceType && (plan.sourcePrefix??'')===sourcePrefix && plan.revision===revision && plan.phase===phase && plan.strategy==='parameter-partitions-v2' &&
    typeof plan.manifestSha256==='string',"Missing or mismatched phase plan");
  return plan;
}
async function markers(p,r,assignments) {
  return Promise.all(assignments.map(async a=>{
    const m=await hub.json(`${workerPath(r,a.worker)}/state.json`); return m?validateMarker(m,p,r,a):null;
  }));
}
async function plan() {
  const r=value('ROUND',1,100,1), window=value('WINDOW',1,20,1);
  const config=flag('ETHIEL_CONFIG',`configs/actions-${phase}.conf`);
  const git=execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
  const contents=await readFile(config,'utf8');
  const steps=integer(contents.match(/^\s*steps\s*=\s*(\d+)\s*(?:#.*)?$/m)?.[1],1,1000000,'steps');
  const {manifest,sha256}=await readManifest(data,phase);
  const desired={series,phase,source,sourceType,sourcePrefix,revision,git,config,steps,workers:value('WORKERS',2,20,20),rounds:value('ROUNDS',1,100,4),
    windows:value('MAX_WINDOWS',1,20,8), strategy:'parameter-partitions-v2', manifestSha256:sha256};
  check(r<=desired.rounds && window<=desired.windows,'Round or window is outside the fixed plan');
  roundAllocation(desired,r,manifest);
  if(r>1) check(await hub.json(`${atRound(r-1)}/result.json`),'Previous round is not committed');
  const current=await hub.json(`${root}/plan.json`);
  if(current) check(JSON.stringify(current)===JSON.stringify(desired),'Plan changed: reuse the original inputs and commit or choose a new series');
  else {
    check(r===1 && window===1,'New series must start at round 1, window 1');
    if(phase==='sft') check(await hub.json(`${published('pretrain')}/result.json`),'SFT needs a published pretraining run under the same series');
    await hub.ensureTracking();
    const files=[];
    if(phase==='pretrain') {
      const tok=join(work,'tokenizer.ethtok'), base=join(work,'initial.ethckpt');
      await downloadTokenizer(data,manifest,tok);
      run(['init','--tokenizer',tok,'--config',config,'--out',base]);
      files.push([await roundBase(1),base]);
    }
    await hub.publish(`Initialize ${series} ${phase}`,files,[`${root}/plan.json`,desired]);
  }
  const assignments=await verifyAllocation(desired,r,manifest,true);
  const complete=await hub.json(`${atRound(r)}/result.json`);
  const pending=complete?[]:(await markers(desired,r,assignments)).flatMap((m,i)=>m?.done?[]:[{worker:assignments[i].worker,shard:assignments[i].shard}]);
  await output('matrix',JSON.stringify({include:pending})); await output('has_work',String(pending.length>0));
  await summary(`${series} / ${phase}: round ${r}/${desired.rounds}, window ${window}/${desired.windows}, ${pending.length} pending workers.`);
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
  await hub.download(await roundBase(r),base);
  const t=['--tokenizer',tok], d=[...t,'--data',dataset];
  const weight=entry.targets;
  const args=[phase==='sft'?'finetune':'pretrain','--config',p.config,'--seed-offset',String(r-1),
    '--from',base,'--parts',String(p.workers),'--part',String(w),'--round',String(r)];
  if(state) {
    check(state.dataset===entry.identity && state.weight===weight,'Worker data changed since checkpoint');
    await hub.download(`${dir}/checkpoint.ethpart`,checkpoint);
    const recovered=info(['partition-info',...t,'--checkpoint',checkpoint]);
    check(Number(recovered.step)===state.step && recovered.optimizer==='1','Partition checkpoint and marker disagree');
    args.push('--recover',checkpoint);
  }
  const remaining=budget-Math.floor((Date.now()-started)/1000);
  check(remaining>0,'Input transfer exhausted the worker budget; reduce shard size or increase the test budget');
  run([...args,...d,'--out',checkpoint,'--until',String(p.steps),'--seconds',String(remaining),'--save-every','25','--log-every','5']);
  const saved=info(['partition-info',...t,'--checkpoint',checkpoint]);
  const step=integer(saved.step,(state?.step ?? 0)+1,p.steps,'partition checkpoint step');
  const done=step===p.steps;
  check(Number(saved.part)===w && Number(saved.parts)===p.workers && Number(saved.round)===r &&
    saved.dataset===entry.identity && saved.optimizer===(done?'0':'1'),'Unexpected partition output');
  const marker={series,phase,revision,round:r,worker:w,dataShard:assigned.shard,manifestSha256:p.manifestSha256,step,done,weight,dataset:entry.identity};
  await hub.publish(`${series} ${phase} round ${r} partition ${w} step ${step}`,
    [[`${dir}/checkpoint.ethpart`,checkpoint]],[`${dir}/state.json`,marker]);
  await summary(`Partition ${w} (${entry.file}, ${entry.records} records, ${entry.targets} targets): ${step}/${p.steps} updates (${done?'complete; owned tensors stored':'paused; owned tensors and optimizer stored'}).`);
}
async function finish() {
  const p=await head(), r=value('ROUND',1,p.rounds,1), window=value('WINDOW',1,p.windows,1), dir=atRound(r);
  const {manifest:inputMetadata}=await readManifest(data,phase,p.manifestSha256);
  const assignments=await verifyAllocation(p,r,inputMetadata);
  let result=await hub.json(`${dir}/result.json`);
  if(!result) {
    const entries=await markers(p,r,assignments);
    if(entries.some(m=>!m?.done)) {
      check(window<p.windows,'Window limit reached. Check the Hub worker markers/logs; no further workflow was queued.');
      await output('next_round',r); await output('next_window',window+1);
      await summary('Not all workers reached the round target; only pending workers will resume.'); return;
    }
    const tok=join(work,'tokenizer.ethtok'), validation=join(work,'validation.ethdata');
    await downloadInput({data,manifest:inputMetadata,role:'validation',tok,path:validation,bin});
    const t=['--tokenizer',tok], manifest=join(work,'partitions.txt'), global=join(work,'global.ethckpt');
    const base=join(work,'base.ethckpt'); await hub.download(await roundBase(r),base);
    for(const m of entries) {
      const file=join(work,`worker-${m.worker}.ethpart`);
      await hub.download(`${workerPath(r,m.worker)}/checkpoint.ethpart`,file);
      const shard=info(['partition-info',...t,'--checkpoint',file]);
      check(Number(shard.part)===m.worker && shard.dataset===m.dataset,'Completed checkpoint does not match the assigned shard');
      await appendFile(manifest,`${file}\n`);
    }
    run(['assemble',...t,'--base',base,'--manifest',manifest,'--phase',phase,'--parts',String(p.workers),
      '--round',String(r),'--step',String(p.steps),'--out',global]);
    const metrics=info(['eval',...t,'--checkpoint',global,'--data',validation]);
    result={series,phase,source,sourceType,sourcePrefix,revision,manifestSha256:p.manifestSha256,round:r,workers:p.workers,workerSteps:p.steps,validation:metrics};
    // Only the final round is published as a distributable indexed model.
    const files=[[`${dir}/global.ethckpt`,global]];
    if(r===p.rounds) {
      const bundle=join(work,'bundle'); await mkdir(bundle);
      run(['export',...t,'--checkpoint',global,'--out',join(bundle,'model.safetensors.index.json'),'--shard-count',String(p.workers)]);
      await copyFile(tok,join(bundle,'tokenizer.ethtok'));
      for(const file of await readdir(bundle)) files.push([`${published()}/${file}`,join(bundle,file)]);
      files.push([`${published()}/result.json`,new Blob([JSON.stringify(result)+'\n'])]);
    }
    await hub.publish(`${series} ${phase} assemble round ${r}`,files,[`${dir}/result.json`,result]);
  }
  await summary(`Round ${r}/${p.rounds} consolidated. Validation: ${JSON.stringify(result.validation)}`);
  await output('next_round',r<p.rounds?r+1:0); await output('next_window',r<p.rounds?1:0);
}
async function test() {
  const result=await hub.json(`${published()}/result.json`);
  check(result && revision===result.revision && source===result.source && typeof result.manifestSha256==='string','Published result missing or dataset revision differs from the training plan');
  const index=join(work,'model.safetensors.index.json'), tok=join(work,'tokenizer.ethtok'), heldout=join(work,'test.ethdata');
  await hub.download(`${published()}/model.safetensors.index.json`,index);
  const {weight_map}=JSON.parse(await readFile(index,'utf8'));
  for(const file of new Set(Object.values(weight_map))) {
    check(/^model-\d{5}-of-\d{5}\.safetensors$/.test(file),'Invalid shard filename');
    await hub.download(`${published()}/${file}`,join(work,file));
  }
  const {manifest}=await readManifest(data,phase,result.manifestSha256);
  await downloadInput({data,manifest,role:'test',tok,path:heldout,bin});
  const publishedTok=join(work,'published-tokenizer.ethtok');
  await hub.download(`${published()}/tokenizer.ethtok`,publishedTok);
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
