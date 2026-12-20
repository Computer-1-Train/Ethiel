// Shared local/remote metadata contract. No third-party dependencies are needed to seal data.
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';

export const manifestLimit = 64 * 1024;
export const phaseOK = p => p === 'pretrain' || p === 'sft';
export const hexHash = s => typeof s === 'string' && /^[0-9a-f]{64}$/.test(s);
export const datasetRevision = s => typeof s === 'string' && /^[0-9a-f]{40}$/.test(s);
export function check(ok, message) { if (!ok) throw new Error(message); }
export const manifestName = 'dataset-manifest.json';
export const trainFile = index => `train-${String(index).padStart(2,'0')}.ethdata`;
export const digest = text => createHash('sha256').update(text).digest('hex');
export function integer(v,min,max,label) {
  check(/^\d+$/.test(String(v ?? '')) && Number.isSafeInteger(Number(v)) && Number(v)>=min && Number(v)<=max, `Invalid ${label} (${min}..${max})`);
  return Number(v);
}
export async function fileFacts(path) {
  const st = await stat(path);
  check(st.isFile() && st.size > 0, `Expected a nonempty dataset file: ${path}`);
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return { bytes:st.size, sha256:hash.digest('hex') };
}
export function datasetInfo(bin,tokenizer,path) {
  const line=execFileSync(bin,['dataset-info','--tokenizer',tokenizer,'--data',path],{encoding:'utf8',stdio:['ignore','pipe','inherit']}).trim();
  const fields=Object.fromEntries(line.split(/\s+/).map(s=>s.split('=')));
  check(phaseOK(fields.phase) && /^\d+$/.test(fields.identity ?? ''),'Invalid Ethiel dataset metadata');
  return {phase:fields.phase,context:integer(fields.context,2,100000,'context'),identity:fields.identity,
    records:integer(fields.records,1,Number.MAX_SAFE_INTEGER,'records'),targets:integer(fields.targets,1,Number.MAX_SAFE_INTEGER,'targets')};
}
function validateFile(file,name) {
  check(file?.file===name && Number.isSafeInteger(file.bytes) && file.bytes>0 && hexHash(file.sha256),`Invalid metadata for ${name}`);
}
export function validateManifest(m,phase) {
  check(phaseOK(phase) && m?.schema==='ethiel.dataset.v1' && m.phase===phase,'Invalid dataset manifest schema or phase');
  check(Array.isArray(m.training) && m.training.length>=2 && m.training.length<=20,'Manifest must have 2..20 training shards');
  check(Number.isInteger(m.context) && m.context>=2 && m.context<=100000,'Invalid prepared context');
  validateFile(m.tokenizer,'tokenizer.ethtok');
  const identities=new Set();
  const checkData=(x,name)=>{
    validateFile(x,name);
    check(typeof x.identity==='string' && /^\d+$/.test(x.identity) && !identities.has(x.identity) &&
      Number.isSafeInteger(x.records) && x.records>0 && Number.isSafeInteger(x.targets) && x.targets>=x.records &&
      x.targets/x.records<=m.context,`Invalid or duplicate dataset record set: ${name}`);
    identities.add(x.identity);
  };
  for (const [i,x] of m.training.entries()) {
    check(x?.id===i,'Training shard IDs must be consecutive'); checkData(x,trainFile(i));
  }
  checkData(m.validation,'validation.ethdata'); checkData(m.test,'test.ethdata');
  const rows=m.training.map(x=>x.records), targets=m.training.map(x=>x.targets), audit=m.audit;
  check(audit?.coverage==='exact-once' && typeof audit.referenceIdentity==='string' && /^\d+$/.test(audit.referenceIdentity) &&
    Number.isSafeInteger(audit.records) && Number.isSafeInteger(audit.targets) &&
    audit.records===rows.reduce((a,b)=>a+b,0) && audit.targets===targets.reduce((a,b)=>a+b,0) &&
    audit.recordGap===Math.max(...rows)-Math.min(...rows) && audit.recordGap<=1 &&
    audit.targetGap===Math.max(...targets)-Math.min(...targets),'Invalid or inconsistent shard audit');
  return m;
}
export async function verifyLocalFile(path,expected) {
  const facts=await fileFacts(path);
  check(facts.bytes===expected.bytes && facts.sha256===expected.sha256,`Size or SHA-256 mismatch: ${expected.file}`);
}
export function allocationFor(m,round) {
  integer(round,1,100,'round');
  // Ownership of model parameters never changes; only the complete training files rotate.
  return m.training.map((_,worker)=>({worker,shard:m.training[(worker+round-1)%m.training.length].id}));
}
