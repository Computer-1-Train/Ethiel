import assert from 'node:assert/strict';
import {mkdir, readFile, stat, writeFile} from 'node:fs/promises';
import {dirname, join} from 'node:path';
import {createRequire} from 'node:module';
import {Hub} from '../scripts/hub/transport.mjs';
import {buildRangeManifest} from '../scripts/hub/plan-source-ranges.mjs';
import {fileFacts} from '../scripts/hub/dataset-metadata.mjs';
import {httpParquet, makeAssignments, readAssignedRows, readPageIds, filteredRangeSchema, sourceFooter, validateRanges} from '../scripts/hub/source-ranges.mjs';

const require=createRequire(new URL('../scripts/hub/package.json',import.meta.url));
const {parquetWriteFile}=await import(require.resolve('hyparquet-writer'));
const [root,tok]=process.argv.slice(2);
const source={repo:'tests/original',revision:'a'.repeat(40),column:'text'};
const model=new Hub('model','Nexuss0781/ethiel','b'.repeat(40));
const tokenizer=Object.assign(await fileFacts(tok),{file:'tokenizer.ethtok',repo:model.name,revision:model.revision,path:'tok/tokenizer.ethtok'});
await mkdir(dirname(model.path(tokenizer.path)),{recursive:true});
await writeFile(model.path(tokenizer.path),await readFile(tok));
const hub=new Hub('dataset',source.repo,source.revision);
const texts={};
async function mk(name,start,n) {
  const path=hub.path(name);
  await mkdir(dirname(path),{recursive:true});
  const values=Array.from({length:n},(_,i)=>`Fixture row ${i+start}. ${'data '.repeat(30)}\n`);
  texts[name]=values;
  parquetWriteFile({filename:path,rowGroupSize:3,columnData:[{name:'text',data:values,type:'STRING'},
    {name:'not_needed',data:values.map(s=>s.repeat(15)),type:'STRING'},
    {name:'page_id',data:values.map((_,i)=>i+start+1),type:'INT32'}]});
  return {path:name,bytes:(await stat(path)).size};
}
const a=await mk('corpus/train-00000-of-00002.parquet',0,7);
const b=await mk('corpus/train-00001-of-00002.parquet',7,6);
const v=await mk('corpus/validation.parquet',13,3);
const t=await mk('corpus/test.parquet',16,3);
const m=await buildRangeManifest({source,tokenizer,files:{train:[b,a],validation:[v],test:[t]},workers:2,context:64});
assert.deepEqual(m.training.map(s=>s.sourceRows),[7,6]);
const tail=makeAssignments({train:m.files.train,validation:[],test:[]},3,2);
assert.deepEqual(tail.training.map(s=>s.sourceRows),[3,3,3]);
assert.equal(tail.test.sourceRows,2);
assert.throws(()=>makeAssignments({train:m.files.train,validation:[],test:[]},2,0),/hold-outs/);
const bad=structuredClone(m);
bad.training[0].ranges[0].rowEnd-=1;
assert.throws(()=>validateRanges(bad,'pretrain'),/Noncanonical/);
const bytes=await readFile(hub.path(a.path));
const calls=[];
const request=async (url,opts)=>{
  assert.equal(url,'https://example.test/file.parquet');
  const [,first,last]=/^bytes=(\d+)-(\d+)$/.exec(opts.headers.Range);
  calls.push([+first,+last]);
  return new Response(bytes.subarray(+first,+last+1),{status:206,headers:{'Content-Range':`bytes ${first}-${last}/${bytes.length}`}});
};
const makeReader=(_source,spec)=>httpParquet('https://example.test/file.parquet',spec,request);
await sourceFooter(m.source,m.files.train[0],makeReader);
assert.equal(calls.length,2); assert.deepEqual(calls[0],[bytes.length-8,bytes.length-1]);
assert(calls[1][0]>0);
calls.length=0;
const slice={ranges:[{path:a.path,rowStart:4,rowEnd:6,groupStart:1,groupEnd:2}]};
const got=[];
for await(const text of readAssignedRows(m,slice,makeReader)) got.push(text);
assert.deepEqual(got,texts[a.path].slice(4,6));
assert(calls.reduce((n,[a,b])=>n+b-a+1,0)<bytes.length,'should fetch only footer and assigned column ranges');
await assert.rejects(httpParquet('https://example.test/file.parquet',a,async()=>new Response(bytes,{status:200})).slice(0,8),/refusing a full-file download/);
await assert.rejects(httpParquet('https://example.test/file.parquet',a,async()=>new Response(bytes.subarray(0,8),{status:206,headers:{'Content-Range':`bytes 1-8/${bytes.length}`}})).slice(0,8),/did not honor/);
await writeFile(join(root,'ranges.json'),JSON.stringify(m));
for(const split of ['validation','test']) {
  const actual=[];
  for await(const row of readAssignedRows(m,m[split])) actual.push(row);
  assert.deepEqual(actual,texts[m.files[split][0].path]);
}
console.log('Parquet footer, byte range, exact row coverage, and hold-out tests passed');

// Page IDs are scanned in Parquet order without reading article text. Preserve
// sparse selected rows across group and file boundaries, never excluded rows.
const ids=[];
for await(const id of readPageIds(m.source,m.files.train[0],'page_id')) ids.push(id);
assert.deepEqual(ids,[1,2,3,4,5,6,7]);
const filtered=structuredClone(m);
filtered.schema=filteredRangeSchema; filtered.heldOutRows=1;
filtered.files.validation=[]; filtered.files.test=[];
filtered.files.train[0].selected=Buffer.from([0b01011010]).toString('base64');
filtered.files.train[1].selected=Buffer.from([0b00110101]).toString('base64');
filtered.deduplication={method:'wikimedia-page-id',stageOneManifestRevision:'a'.repeat(40),stageOneManifestSha256:'b'.repeat(64),
  stageOneDistinctIds:5,candidateRows:13,excludedStageOneRows:4,excludedDuplicateRows:1};
Object.assign(filtered,makeAssignments(filtered.files,2,1));
validateRanges(filtered,'pretrain');
assert.deepEqual(filtered.training.map(x=>x.sourceRows),[3,3]);
const selection=[];
for(const entry of [...filtered.training,filtered.validation,filtered.test]) {
  for await(const row of readAssignedRows(filtered,entry)) selection.push(row);
}
assert.deepEqual(selection,[1,3,4,6,7,9,11,12].map(i=>[...texts[a.path],...texts[b.path]][i]));
const invalid=structuredClone(filtered); invalid.files.train[0].selected=Buffer.from([0b11011010]).toString('base64');
assert.throws(()=>validateRanges(invalid,'pretrain'),/bitmap/);
await writeFile(join(root,'ranges-filtered.json'),JSON.stringify(filtered));
console.log('Filtered assignments preserve exactly the allowed rows across files and groups');
