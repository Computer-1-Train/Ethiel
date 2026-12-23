// Export and publish only the previously archived experimental Stage 1B SFT weights.
import {listFiles} from '@huggingface/hub';
import {execFileSync} from 'node:child_process';
import {appendFile,mkdir,mkdtemp,readFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,datasetRevision,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';

const repo='Nexuss0781/ethiel', folder='Ethiel-351M-77M', archiveRevision='afe972948e0358ee0f25102bd99c9c0264f5261c';
const sha256='acf3020a1492e643f30e3769874813a2dd88015413ac3cb93472e274ef5feb6e';
const indexName='model.safetensors.index.json', marker='safetensors.json';
const n=20, parameters=351085056, activeParameters=77406720;
const shards=Array.from({length:n},(_,i)=>`model-${String(i+1).padStart(5,'0')}-of-00020.safetensors`);
const names=[indexName,...shards];
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
async function tree(revision,path) {
  const out=[];
  for await(const f of listFiles({repo:{type:'model',name:repo},revision,path,recursive:true,accessToken:process.env.HF_TOKEN}))
    out.push({path:f.path,type:f.type,oid:f.oid,bytes:f.size});
  return out.sort((a,b)=>a.path.localeCompare(b.path));
}
const cli=args=>execFileSync('./build/ethiel',args,{encoding:'utf8',stdio:['ignore','pipe','inherit']}).trim();
let work, phase='verify the pinned archive and live tree';
try {
  const store=new Hub('model',repo), source=new Hub('model',repo,archiveRevision), head=await store.snapshotModel();
  const archive=await source.json(`${folder}/archive.json`);
  check(archive?.folder===folder && archive.status==='experimental-not-promoted' && archive.parameters===parameters &&
    archive.nominalActiveParametersPerToken===activeParameters && archive.files?.['checkpoint.ethckpt']?.sha256===sha256 &&
    archive.training?.steps===5000,'Wrong archived Stage 1B SFT candidate');
  const existing=await tree(head.revision,folder), original=await tree(archiveRevision,folder);
  const live=await tree(head.revision,'models');
  check(original.every(f=>existing.some(e=>equal(f,e))) && live.some(f=>f.path==='models/result.json'), 'Archive or production tree unexpectedly changed');
  const exists=existing.some(f=>f.path===`${folder}/${marker}`);
  check(exists || equal(existing,original),'Refusing to overwrite a partially populated export');
  work=await mkdtemp(join(tmpdir(),'ethiel-sft-safetensors-'));
  phase='download and verify native weights and tokenizer';
  const native=join(work,'checkpoint.ethckpt'), tokenizer=join(work,'tokenizer.ethtok');
  for(const [name,path] of [['checkpoint.ethckpt',native],['tokenizer.ethtok',tokenizer]]) {
    await source.download(`${folder}/${name}`,path);
    await verifyLocalFile(path,{...archive.files[name],file:name});
  }
  phase='build the indexed FP32 export';
  const t=['--tokenizer',tokenizer], index=join(work,indexName);
  cli(['export',...t,'--checkpoint',native,'--out',index,'--shard-count',String(n)]);
  const parsed=JSON.parse(await readFile(index,'utf8'));
  check(parsed.metadata?.total_size===parameters*4 && equal([...new Set(Object.values(parsed.weight_map))].sort(),shards),
    'Safetensors index has unexpected shard coverage or tensor bytes');
  const tensors=Object.keys(parsed.weight_map).length;
  const nativeFlat=join(work,'native-canonical.safetensors');
  // Canonical flat export preserves tensors and inference metadata; native optimizer/plan fields are not part of Safetensors.
  cli(['export',...t,'--checkpoint',native,'--out',nativeFlat]);
  const canonical=await fileFacts(nativeFlat);
  await rm(nativeFlat);
  async function loadAndCompare(indexPath,label) {
    const fields=Object.fromEntries(cli(['inspect',...t,'--checkpoint',indexPath]).split(/\s+/).map(s=>s.split('=')));
    check(fields.phase==='sft' && Number(fields.step)===5000 && fields.optimizer==='0' && Number(fields.parameters)===parameters &&
      Number(fields.active_parameters)===activeParameters,`Wrong model or metadata in ${label}`);
    const out=join(work,`${label}-canonical.safetensors`);
    cli(['export',...t,'--checkpoint',indexPath,'--out',out]);
    await verifyLocalFile(out,{...canonical,file:`${label}: canonical full-tensor comparison`});
    await rm(out);
  }
  await loadAndCompare(index,'local');
  const files={};
  for(const filename of names) files[filename]=await fileFacts(join(work,filename));
  const doc={schema:'ethiel.indexed-safetensors.v1',folder,status:'experimental-not-promoted',dtype:'F32',
    source:{repo,revision:archiveRevision,checkpointSha256:sha256},parameters,activeParametersPerToken:activeParameters,
    tensors,shards:n,index:indexName,canonical,files,runtime:'Ethiel C++ with the archived tokenizer.ethtok'};
  phase='publish only into the dedicated folder';
  let revision;
  if(exists) {
    check(equal(await head.json(`${folder}/${marker}`),doc),'Refusing to overwrite a different indexed export');
    revision=head.revision;
  } else {
    const response=await store.publish(`Add ${n} verified Safetensors shards to ${folder}`,names.map(name=>[`${folder}/${name}`,join(work,name)]),
      [`${folder}/${marker}`,doc],head.revision);
    revision=response?.commit?.oid;
  }
  check(datasetRevision(revision),'Missing immutable Safetensors revision');
  phase='read back every shard and verify all tensor bytes';
  const published=new Hub('model',repo,revision), readback=join(work,'readback');
  await mkdir(readback);
  check(equal(await published.json(`${folder}/${marker}`),doc),'Safetensors metadata read-back mismatch');
  for(const name of names) {
    const dest=join(readback,name);
    await published.download(`${folder}/${name}`,dest);
    await verifyLocalFile(dest,{...files[name],file:name});
  }
  await loadAndCompare(join(readback,indexName),'published');
  const final=await tree(revision,folder);
  check(original.every(f=>final.some(e=>equal(e,f))) && final.length===original.length+names.length+1 &&
    equal(live,await tree(revision,'models')),'The original archive or production models/ changed');
  const url=`https://huggingface.co/${repo}/tree/${revision}/${folder}`;
  console.log(`::notice title=Published Safetensors verified::${JSON.stringify({url,revision,shards:n,tensors,parameters,canonicalSha256:canonical.sha256,index:`${folder}/${indexName}`,modelsUnchanged:true})}`);
  if(process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY,
    `[${folder}](${url}): ${n} FP32 Safetensors shards verified after download; all ${tensors} tensors match the native checkpoint. Production unchanged.\n`);
} catch(e) {
  console.error(`::error title=Safetensors publication failed::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
} finally { if(work) await rm(work,{recursive:true,force:true}); }
