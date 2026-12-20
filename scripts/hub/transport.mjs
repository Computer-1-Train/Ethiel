import { commit, downloadFile, modelInfo } from '@huggingface/hub';
import { openAsBlob, createWriteStream } from 'node:fs';
import { copyFile, mkdir, rename, rm } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

export function requireThat(condition, message) {
  if (!condition) throw new Error(message);
}
export function repoName(name) {
  requireThat(/^[\w.-]+\/[\w.-]+$/.test(name ?? '') && name.split('/').every(x => x !== '.' && x !== '..'), 'Expected a Hugging Face owner/repo name');
  return name;
}
function safePath(path) {
  requireThat(path.split('/').every(x => x && x !== '.' && x !== '..' && /^[\w.-]+$/.test(x)), 'Invalid Hub path');
  return path;
}
async function retry(operation) {
  for (let attempt = 0; ; ++attempt) {
    try { return await operation(); }
    catch (e) {
      const status = e.statusCode ?? e.status ?? e.response?.status;
      if (attempt >= 3 || (status && ![408, 409, 425, 429, 500, 502, 503, 504].includes(status))) throw e;
      await new Promise(resolve => setTimeout(resolve, (2 ** attempt + Math.random()) * 1000));
    }
  }
}
// The disk adapter exercises the exact coordinator/worker protocol in local CI tests.
export class Hub {
  constructor(type, name, revision = 'main') {
    this.type = type; this.name = repoName(name); this.revision = revision;
    this.local = process.env.ETHIEL_TEST_HUB;
    this.accessToken = process.env.HF_TOKEN;
    requireThat(this.local || this.accessToken, 'Set HF_TOKEN (a Hugging Face token scoped to the relevant repositories)');
  }
  path(file) { return join(this.local, this.type, this.name, this.revision, safePath(file)); }
  async blob(file) {
    safePath(file);
    if (this.local) {
      try { return await openAsBlob(this.path(file)); }
      catch (e) { if (e.code === 'ENOENT' || e.cause?.code === 'ENOENT' || e.name === 'TypeError') return null; throw e; }
    }
    return retry(() => downloadFile({repo:{type:this.type,name:this.name}, path:file, revision:this.revision,
      accessToken:this.accessToken, parallelDownloads:false, fetch:(req,opt)=>fetch(req,{...opt,cache:'no-store'})}));
  }
  async snapshotModel() {
    if(this.local) return this;
    const {sha}=await retry(()=>modelInfo({name:this.name,revision:this.revision,additionalFields:['sha'],
      accessToken:this.accessToken,fetch:(req,opt)=>fetch(req,{...opt,cache:'no-store'})}));
    requireThat(/^[0-9a-f]{40}$/.test(sha ?? ''),'Could not resolve an immutable model revision');
    return new Hub('model',this.name,sha);
  }
  async json(file) {
    const b = await this.blob(file);
    if (!b) return null;
    requireThat(b.size <= 1024 * 1024, 'Hub marker is larger than expected');
    return JSON.parse(await b.text());
  }
  async download(file, to) {
    const b = await this.blob(file);
    requireThat(b && b.size > 0, `Missing Hub input: ${this.name}/${file}`);
    await mkdir(dirname(to), {recursive:true});
    try {
      await pipeline(Readable.fromWeb(b.stream()),createWriteStream(`${to}.part`));
      await rename(`${to}.part`,to);
    } catch (e) { await rm(`${to}.part`,{force:true}); throw e; }
  }
  async ensureTracking() {
    const file=".gitattributes";
    const blob=await this.blob(file);
    const old=blob ? await blob.text() : "";
    const lines=["*.ethckpt", "*.ethpart", "*.ethdata", "*.safetensors", "train-shards.tsv"].map(glob=>`${glob} filter=lfs diff=lfs merge=lfs -text`);
    const existing=new Set(old.split(/\r?\n/));
    const missing=lines.filter(line=>!existing.has(line));
    if(missing.length) await this.publish("Track Ethiel binary artifacts with LFS",[[file,new Blob([old.trimEnd()+"\n"+missing.join("\n")+"\n"])]]);
  }
  async publish(title, files, marker, parentCommit) {
    // Last operation is the completion marker. The Hub makes the commit visible atomically.
    const entries = [...files, ...(marker ? [[marker[0], new Blob([JSON.stringify(marker[1])+'\n'])]] : [])];
    if (this.local) {
      for (const [file, source] of entries) {
        const target = this.path(file); await mkdir(dirname(target),{recursive:true});
        if (typeof source === 'string') await copyFile(source,`${target}.part`);
        else await pipeline(Readable.fromWeb(source.stream()), createWriteStream(`${target}.part`));
        await rename(`${target}.part`,target);
      }
    } else {
      const operations = await Promise.all(entries.map(async ([path,source]) => ({operation:'addOrUpdate',path:safePath(path),
        content:typeof source === 'string' ? await openAsBlob(source) : source})));
      return retry(() => commit({repo:{type:this.type,name:this.name},branch:this.revision,parentCommit,title,operations,accessToken:this.accessToken}));
    }
  }
}
