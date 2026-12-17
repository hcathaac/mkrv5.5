"""One authorised native step, with receipt and recoverable private checkpoint."""
import json,sys,hashlib,os
from pathlib import Path
import research_pipeline as rp

def step(root,out):
    root=Path(root).resolve()
    out=Path(out).resolve()
    rp.require(not out.is_relative_to(root) and out.suffix.lower()=='.zip','New private ZIP outside workspace required')
    start=rp.status(root)
    rp.require(start['profile']=='ita_scoped','Scoped ITA workspace required')
    g=start['next_gate']
    rp.require(start['pending'] is not None and g in range(1,7),'Human approval required or no further gate')
    with out.open('xb') as handle:
        try:
            rp.advance(root)
        finally:
            raw=rp.checkpoint(root)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    end=rp.status(root)
    rp.require(end['next_gate']==g+1 and end['approvals'][-1]['approval_id']==start['pending']['approval_id'],'Unexpected transition')
    rp.require(hashlib.sha256(out.read_bytes()).digest()==hashlib.sha256(raw).digest(),'Checkpoint write mismatch')
    return dict(gate=g,next_gate=g+1,status=end['status'],checkpoint_sha256=rp.digest(raw),approval_id=end['approvals'][-1]['approval_id'],evidence=[a['path'] for a in end['artifacts'][len(start['artifacts']):]])

if __name__=='__main__':
    try:
        if len(sys.argv)!=3:raise ValueError('Usage: python ita_step.py WORKSPACE NEW_PRIVATE.zip')
        print(json.dumps(step(*sys.argv[1:]),indent=2))
    except Exception as exc:
        print(json.dumps(dict(status='BLOCKED',error=str(exc),action='Read verified status before any retry. Do not approve on behalf of the reviewer.')))
        sys.exit(1)
