import { execFileSync, spawnSync } from 'node:child_process';
import { appendFile, mkdtemp, readFile, readdir, rm, mkdir, copyFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Hub, requireThat as check, repoName } from './transport.mjs';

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
check(env.HF_INPUT_REPO, 'Set HF_INPUT_REPO to the Hugging Face dataset repository containing the prepared shards');
const source=repoName(env.HF_INPUT_REPO), target=repoName(env.HF_REPO_ID || env.HF_STATE_REPO);
const revision=flag('DATA_REVISION','');
check(/^[0-9a-f]{40}$/.test(revision),'DATA_REVISION must be an immutable Hugging Face dataset commit SHA');
const hub=new Hub('model',target,branch), data=new Hub('dataset',source,revision);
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
function workers(n) {return Array.from({length:n},(_,i)=>i);}
function validateMarker(m,p,r,w) {
  check(m && m.round===r && m.worker===w && m.phase===phase && m.series===series && m.revision===revision &&
    Number.isInteger(m.step) && m.step>0 && m.step<=p.steps && Number.isSafeInteger(m.weight) && m.weight>0 &&
    /^\d+$/.test(m.dataset) && m.done===(m.step===p.steps),'Invalid worker marker');
  return m;
}
async function head() {
  const plan=await hub.json(`${root}/plan.json`);
  check(plan && plan.source===source && plan.revision===revision && plan.phase===phase,'Missing or mismatched phase plan');
  return plan;
}
async function markers(p,r) {
  return Promise.all(workers(p.workers).map(async w=>{
    const m=await hub.json(`${workerPath(r,w)}/state.json`); return m?validateMarker(m,p,r,w):null;
  }));
}
async function plan() {
  const r=value('ROUND',1,100,1), window=value('WINDOW',1,20,1);
  const config=flag('ETHIEL_CONFIG',`configs/actions-${phase}.conf`);
  const git=execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
  const contents=await readFile(config,'utf8');
  const steps=integer(contents.match(/^\s*steps\s*=\s*(\d+)\s*(?:#.*)?$/m)?.[1],1,1000000,'steps');
  const desired={series,phase,source,revision,git,config,steps,workers:value('WORKERS',2,20,20),rounds:value('ROUNDS',1,100,4),
    windows:value('MAX_WINDOWS',1,20,8), strategy:'parameter-partitions-v1'};
  check(r<=desired.rounds && window<=desired.windows,'Round or window is outside the fixed plan');
  const current=await hub.json(`${root}/plan.json`);
  if(current) check(JSON.stringify(current)===JSON.stringify(desired),'Plan changed: reuse the original inputs and commit or choose a new series');
  else {
    check(r===1 && window===1,'New series must start at round 1, window 1');
    if(phase==='sft') check(await hub.json(`${published('pretrain')}/result.json`),'SFT needs a published pretraining run under the same series');
    await hub.ensureTracking();
    const files=[];
    if(phase==='pretrain') {
      const tok=join(work,'tokenizer.ethtok'), base=join(work,'initial.ethckpt');
      await data.download('tokenizer.ethtok',tok);
      run(['init','--tokenizer',tok,'--config',config,'--out',base]);
      files.push([await roundBase(1),base]);
    }
    await hub.publish(`Initialize ${series} ${phase}`,files,[`${root}/plan.json`,desired]);
  }
  if(r>1) check(await hub.json(`${atRound(r-1)}/result.json`),'Previous round is not committed');
  const complete=await hub.json(`${atRound(r)}/result.json`);
  const pending=complete?[]:(await markers(desired,r)).flatMap((m,i)=>m?.done?[]:[i]);
  await output('matrix',JSON.stringify(pending)); await output('has_work',String(pending.length>0));
  await summary(`${series} / ${phase}: round ${r}/${desired.rounds}, window ${window}/${desired.windows}, ${pending.length} pending workers.`);
}
async function worker() {
  const p=await head(), r=value('ROUND',1,p.rounds,1), w=value('WORKER',0,p.workers-1);
  const dir=workerPath(r,w), state=await hub.json(`${dir}/state.json`);
  if(state && validateMarker(state,p,r,w).done) return;
  const started=Date.now(), budget=value('TRAIN_SECONDS',1,17100,17100);
  const tok=join(work,'tokenizer.ethtok'), dataset=join(work,'shard.ethdata');
  const base=join(work,'base.ethckpt'), checkpoint=join(work,'worker.ethpart');
  // Rotate the training corpora across tensor owners in later rounds.
  const dataIndex=(w+r-1)%p.workers;
  await data.download('tokenizer.ethtok',tok);
  await data.download(`${phase}/train-${String(dataIndex).padStart(2,'0')}.ethdata`,dataset);
  await hub.download(await roundBase(r),base);
  const t=['--tokenizer',tok], d=[...t,'--data',dataset];
  const datasetInfo=info(['dataset-info',...d]);
  check(datasetInfo.phase===phase,'Unexpected input phase');
  const weight=integer(datasetInfo.targets,1,Number.MAX_SAFE_INTEGER,'shard supervised targets');
  const args=[phase==='sft'?'finetune':'pretrain','--config',p.config,'--seed-offset',String(r-1),
    '--from',base,'--parts',String(p.workers),'--part',String(w),'--round',String(r)];
  if(state) {
    check(state.dataset===datasetInfo.identity && state.weight===weight,'Worker data changed since checkpoint');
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
    saved.dataset===datasetInfo.identity && saved.optimizer===(done?'0':'1'),'Unexpected partition output');
  const marker={series,phase,revision,round:r,worker:w,step,done,weight,dataset:datasetInfo.identity};
  await hub.publish(`${series} ${phase} round ${r} partition ${w} step ${step}`,
    [[`${dir}/checkpoint.ethpart`,checkpoint]],[`${dir}/state.json`,marker]);
  await summary(`Partition ${w}: ${step}/${p.steps} updates (${done?'complete; owned tensors stored':'paused; owned tensors and optimizer stored'}).`);
}
async function finish() {
  const p=await head(), r=value('ROUND',1,p.rounds,1), window=value('WINDOW',1,p.windows,1), dir=atRound(r);
  let result=await hub.json(`${dir}/result.json`);
  if(!result) {
    const entries=await markers(p,r);
    if(entries.some(m=>!m?.done)) {
      check(window<p.windows,'Window limit reached. Check the Hub worker markers/logs; no further workflow was queued.');
      await output('next_round',r); await output('next_window',window+1);
      await summary('Not all workers reached the round target; only pending workers will resume.'); return;
    }
    const tok=join(work,'tokenizer.ethtok'); await data.download('tokenizer.ethtok',tok);
    const t=['--tokenizer',tok], manifest=join(work,'partitions.txt'), global=join(work,'global.ethckpt');
    const base=join(work,'base.ethckpt'); await hub.download(await roundBase(r),base);
    for(const m of entries) {
      const file=join(work,`worker-${m.worker}.ethpart`);
      await hub.download(`${workerPath(r,m.worker)}/checkpoint.ethpart`,file);
      await appendFile(manifest,`${file}\n`);
    }
    run(['assemble',...t,'--base',base,'--manifest',manifest,'--phase',phase,'--parts',String(p.workers),
      '--round',String(r),'--step',String(p.steps),'--out',global]);
    const validation=join(work,'validation.ethdata'); await data.download(`${phase}/validation.ethdata`,validation);
    check(info(["dataset-info",...t,"--data",validation]).phase===phase,"Validation objective mismatch");
    const metrics=info(['eval',...t,'--checkpoint',global,'--data',validation]);
    result={series,phase,revision,round:r,workers:p.workers,workerSteps:p.steps,validation:metrics};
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
  check(result && revision===result.revision,'Published result missing or dataset revision differs from the training plan');
  const index=join(work,'model.safetensors.index.json'), tok=join(work,'tokenizer.ethtok'), heldout=join(work,'test.ethdata');
  await hub.download(`${published()}/model.safetensors.index.json`,index);
  const {weight_map}=JSON.parse(await readFile(index,'utf8'));
  for(const file of new Set(Object.values(weight_map))) {
    check(/^model-\d{5}-of-\d{5}\.safetensors$/.test(file),'Invalid shard filename');
    await hub.download(`${published()}/${file}`,join(work,file));
  }
  await hub.download(`${published()}/tokenizer.ethtok`,tok); await data.download(`${phase}/test.ethdata`,heldout);
  check(info(["dataset-info","--tokenizer",tok,"--data",heldout]).phase===phase,"Test objective mismatch");
  const metrics=info(['eval','--tokenizer',tok,'--checkpoint',index,'--data',heldout]);
  await summary(`Held-out ${series}/${phase} test (round ${result.round}): ${JSON.stringify(metrics)}`);
}
try {
  const action={plan,worker,finish,test}[mode]; check(action,'Expected plan, worker, finish or test');
  work=await mkdtemp(join(tmpdir(),'ethiel-actions-')); await action();
} catch (e) {
  console.error(`Ethiel workflow: ${e.message}`); process.exitCode=1;
} finally { if(work) await rm(work,{recursive:true,force:true}); }
