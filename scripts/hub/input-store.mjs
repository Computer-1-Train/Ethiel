import { Hub, repoName } from './transport.mjs';

// The standard WikiText-2 run needs only the existing HF_TOKEN secret.
// Checkpoints use runs/; prepared inputs are isolated under this prefix.
export const WIKITEXT_INPUT = Object.freeze({type:'model',repo:'Nexuss0781/ethiel',prefix:'inputs/wikitext-2'});

export function inputLocation(env=process.env) {
  if(env.ETHIEL_INPUT_MODE==='coherence') return {...WIKITEXT_INPUT,prefix:'inputs/language-coherence/v1'};
  if(env.ETHIEL_INPUT_MODE==='source') return {...WIKITEXT_INPUT,prefix:'inputs/source-ranges'};
  const override=env.HF_INPUT_REPO?.trim();
  const name=env.ETHIEL_DATASET || 'wikitext-2';
  if(!['wikitext-2','wikitext-103-v1'].includes(name)) throw new Error('Unsupported built-in dataset');
  if(override) return {type:'dataset',repo:repoName(override),prefix:''};
  return name==='wikitext-2'?WIKITEXT_INPUT:{...WIKITEXT_INPUT,prefix:`inputs/${name}`};
}

export function openInputStore(revision='main',env=process.env) {
  const location=inputLocation(env);
  const hub=new Hub(location.type,location.repo,revision);
  const remotePath=path=>location.prefix?`${location.prefix}/${path}`:path;
  return {
    location, remotePath,
    blob: file=>hub.blob(remotePath(file)),
    download: (file,to)=>hub.download(remotePath(file),to),
    ensureTracking: ()=>hub.ensureTracking(),
    publish: (message,files)=>hub.publish(message,files.map(([name,value])=>[remotePath(name),value])),
  };
}
