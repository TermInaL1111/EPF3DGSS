"""Restrict host I/O to the exact event slice the upstream dataset retains. Renderer and scoring unchanged."""
import sys
from pathlib import Path
from unittest.mock import patch
from inc_replica_render import inc,np,run,INC,read

original_load=np.load
original_dataset=inc.get_dataset

def bounded(cfg):
    folder=Path(cfg['data']['datadir'])
    times=np.loadtxt(folder/'poses_ts.txt')[::cfg['data']['interval_selection']]
    times=times[cfg['data']['training_start_index']:cfg['data']['training_end_index']]
    gap=times[1]-times[0]
    def load(path,*args,**kwargs):
        if str(path).endswith('gray_events_data.npy'):
            e=original_load(path,mmap_mode='r')
            def lower(t):
                i,j=0,len(e)
                while i<j:
                    m=(i+j)//2
                    if e[m,2]<t:i=m+1
                    else:j=m
                return i
            left,right=lower(times[0]-gap),lower(times[-1]+gap)
            assert right-left==read(INC/folder.name/'cohort.json')['source_events_loaded']
            return e[left:right]
        return original_load(path,*args,**kwargs)
    with patch.object(np,'load',load):
        ds=original_dataset(cfg)
    assert np.array_equal(ds.poses_ts,times)
    assert len(ds.events)==read(INC/folder.name/'cohort.json')['source_events_loaded']
    return ds

if __name__=='__main__':
    with patch.object(inc,'get_dataset',bounded):run(int(sys.argv[1]))
