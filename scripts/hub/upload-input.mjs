import { readdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { requireThat as check } from './transport.mjs';
import { openInputStore } from './input-store.mjs';
import { manifestName, manifestLimit, validateManifest, verifyLocalFile } from './dataset-metadata.mjs';

try {
  const dir=process.argv[2]; check(dir,'Usage: node scripts/hub/upload-input.mjs STAGED_DIRECTORY');
  const hub=openInputStore();
  const entries=new Set(await readdir(dir)), tok=join(dir,'tokenizer.ethtok');
  check(entries.has('tokenizer.ethtok'),'Missing tokenizer.ethtok');
  const files=[['tokenizer.ethtok',tok]];
  for(const phase of ['pretrain','sft']) if(entries.has(phase)) {
    const folder=join(dir,phase), paths=await readdir(folder);
    const path=join(folder,manifestName), text=await readFile(path,'utf8');
    check(Buffer.byteLength(text)<=manifestLimit,'Dataset manifest exceeds size limit');
    const m=validateManifest(JSON.parse(text),phase);
    await verifyLocalFile(tok,m.tokenizer);
    const expected=[...m.training,m.validation,m.test];
    check(paths.filter(f=>f.startsWith('train-')&&f.endsWith('.ethdata')).length===m.training.length,'Unexpected training file count');
    for(const entry of expected) {
      const local=join(folder,entry.file); await verifyLocalFile(local,entry);
      files.push([`${phase}/${entry.file}`,local]);
    }
    for(const file of [manifestName,'train-shards.tsv','train-shards-report.txt'])
      if(paths.includes(file)) files.push([`${phase}/${file}`,join(folder,file)]);
  }
  check(files.length>1,'Missing prepared phase');
  for(const file of ['WIKITEXT2-SOURCE.md','WIKITEXT103-SOURCE.md'])
    if(entries.has(file)) files.push([file,join(dir,file)]);
  await hub.ensureTracking();
  const result=await hub.publish('Upload verified Ethiel datasets and manifests',files);
  console.log(result?.commit?.oid ?? result?.commit?.id ?? JSON.stringify(result ?? {}));
} catch (e) {console.error(e.message); process.exitCode=1;}
