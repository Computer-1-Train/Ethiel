// Archive the exact round-10 dense bundle without changing the live models/ head.
import {execFileSync} from 'node:child_process';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {check,datasetRevision,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';
import {Hub} from './transport.mjs';

const repo='Nexuss0781/ethiel', srcRevision='1709825d6f142872edecf6369cb07af2dddf00c4', target='Ethiel-103-4';
let work;
try {
  work=await mkdtemp(join(tmpdir(),'ethiel-archive-'));
  const original=new Hub('model',repo,srcRevision), main=new Hub('model',repo,'main');
  const result=await original.json('models/result.json'), indexName='model.safetensors.index.json';
  check(result?.series==='wikitext103-production-20261220' && result.round===10 && result.workers===20 &&
    result.phase==='pretrain' && (result.modelProfile??'dense')==='dense','Unexpected dense source release');
  const index=await original.json(`models/${indexName}`);
  const shards=[...new Set(Object.values(index?.weight_map??{}))].sort();
  const expected=Array.from({length:20},(_,i)=>`model-${String(i+1).padStart(5,'0')}-of-00020.safetensors`);
  check(JSON.stringify(shards)===JSON.stringify(expected) && index.metadata?.total_size===19018752,
    'The pinned release does not have the expected 20 weight shards');
  const files=[indexName,'tokenizer.ethtok','checkpoint.ethckpt','result.json',...shards], checksums={};
  for(const name of files) {
    const file=join(work,name);
    await original.download(`models/${name}`,file);
    checksums[name]=await fileFacts(file);
  }
  await verifyLocalFile(join(work,'checkpoint.ethckpt'),result.checkpoint);
  const meta=execFileSync('./build/ethiel',['inspect','--tokenizer',join(work,'tokenizer.ethtok'),'--checkpoint',join(work,indexName)],{encoding:'utf8'});
  check(meta.split(/\s+/).includes('parameters=4754688') && meta.split(/\s+/).includes('experts=1'),'Archived index did not load as the expected dense model');
  const archive={schema:'ethiel.model-archive.v1',name:target,source:{repo,revision:srcRevision,path:'models/'},
    parameters:4754688,round:10,shards:20,files:checksums};
  const readme=`# ${target}\n\nThe final 4.75M-parameter dense Ethiel model trained on WikiText-103. This bundle preserves the exact original checkpoint, tokenizer, index and all 20 weight files from round 10. Load \`model.safetensors.index.json\` with the matching \`tokenizer.ethtok\` in the Ethiel C++ runtime. File hashes are in \`archive.json\`.\n\n[Original pinned release](https://huggingface.co/${repo}/tree/${srcRevision}/models) · [Held-out evaluation](https://github.com/nexuss0781/Ethiel/actions/runs/50738288692)\n`;
  const existing=await main.json(`${target}/archive.json`);
  if(existing) check(JSON.stringify(existing)===JSON.stringify(archive),'Refusing to overwrite a different model archive');
  let pinned;
  if(existing) pinned=await main.snapshotModel();
  else {
    const committed=await main.publish(`Archive final dense WikiText-103 model as ${target}`,
      [...files.map(name=>[`${target}/${name}`,join(work,name)]),[`${target}/README.md`,new Blob([readme])]],
      [`${target}/archive.json`,archive]);
    const oid=committed?.commit?.oid;
    check(datasetRevision(oid),'Missing immutable archive revision');
    pinned=new Hub('model',repo,oid);
  }
  check(JSON.stringify(await pinned.json(`${target}/archive.json`))===JSON.stringify(archive),'Archive provenance read-back mismatch');
  for(const name of files) {
    const dest=join(work,`verify-${name}`);
    await pinned.download(`${target}/${name}`,dest);
    await verifyLocalFile(dest,{file:name,...checksums[name]});
  }
  check(typeof await (await pinned.blob(`${target}/README.md`))?.text()==='string','Archive README missing');
  console.log(`::notice title=Dense model archive verified::${repo}/${target} at ${pinned.revision}; all ${files.length} original files byte-verified; models/ left untouched.`);
  console.log(`https://huggingface.co/${repo}/tree/${pinned.revision}/${target}`);
} catch(e) {console.error(e.message); process.exitCode=1;}
finally {if(work) await rm(work,{recursive:true,force:true});}
