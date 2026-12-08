"""Verify archived arithmetic/hashes; optionally re-evaluate the released checkpoint."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def read(name): return json.loads((ROOT/name).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
def close(a,b): assert math.isclose(a,b,abs_tol=1e-10),(a,b)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args()
    r,c,h=read('results.json'),read('config.json'),read('history.json')
    assert r['config']==c
    assert sha(ROOT/'model_definition.py')==c['source_sha256']
    assert sha(ROOT/'controlled_continuation.py')==c['runner_sha256']
    assert sha(ROOT/'data_manifest.json')==c['data_manifest_sha256']
    assert [e['epoch'] for e in h]==list(range(7))
    selected=max(h,key=lambda e:(e['validation']['full']['accuracy'],-e['validation']['full']['loss']))
    assert selected['epoch']==r['best_epoch']==6
    assert selected['validation']==r['validation']
    for split in ['validation','test']:
        for head,m in r[split].items():
            cm=m['confusion_matrix']; n=sum(map(sum,cm)); f1s=[]
            assert n==m['sample_count']==c['split_sizes'][split]
            close(sum(cm[i][i] for i in range(4))/n,m['accuracy'])
            for i,name in enumerate(c['classes']):
                tp=cm[i][i]; support=sum(cm[i]); predicted=sum(row[i] for row in cm)
                precision=tp/predicted if predicted else 0; recall=tp/support if support else 0
                f1=2*precision*recall/(precision+recall) if precision+recall else 0
                assert support==m['per_class'][name]['support']
                for k,v in [('precision',precision),('recall',recall),('f1',f1)]: close(v,m['per_class'][name][k])
                f1s.append(f1)
            close(sum(f1s)/4,m['macro_f1'])
    manifest=read('data_manifest.json')
    assert dict(Counter(row['split'] for row in manifest))==c['split_sizes']
    assert len({row['path'] for row in manifest})==7200
    print('PASS: source/runner/manifest hashes; all head metrics; validation selection; split counts.')
    if args.data:
        for row in manifest:
            assert sha(args.data/row['path'])==row['file_sha256'],'Dataset mismatch: '+row['path']
        print('PASS: 7200 image file hashes.')
    if args.checkpoint:
        assert args.data,'--data is required with --checkpoint'
        assert sha(args.checkpoint)==read('artifact_manifest.json')['assets']['best_model.pth']['sha256']
        import torch
        import model_definition as model_source
        from controlled_continuation import evaluate
        torch.set_num_threads(4)
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        assert checkpoint['config']==c and checkpoint['best_epoch']==r['best_epoch']
        _,val,test,classes=model_source.build_dataloaders(args.data,224,32,0,0.2,42)
        model=model_source.MultiScaleViTMIMOUNet(4,pretrained=False,decoder_channels=256,fusion_dropout=0.1)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        model.to(args.device)
        for split,loader in [('validation',val),('test',test)]:
            actual=evaluate(model,loader,torch.device(args.device),classes)
            for head in actual:
                assert actual[head]['confusion_matrix']==r[split][head]['confusion_matrix'],(split,head)
            print('PASS:',split,'all four confusion matrices match saved records.')

if __name__=='__main__': main()
