from scene_counts import COUNTS,loadcount
from indoor_train_1216 import Clips
import torch,cv2,numpy as np

class SceneClips(Clips):
    def __getitem__(self,index):
        cv2.setNumThreads(1)
        seq,i=self.rows[index]
        folder=COUNTS/seq
        v,y,ns=super().__getitem__(index)
        pairs=[]
        for j in range(i+1,i+15,2):
            events=loadcount(folder/str(j)).astype(np.int32)+loadcount(folder/str(j+1))
            # Native axes are negative/positive. Preserve events per pixel, not per resized area.
            pair=cv2.resize(events[::-1].transpose(1,2,0).astype(np.float32),(640,480),interpolation=cv2.INTER_AREA)
            pairs.append(pair.transpose(2,0,1))
        return v,y,ns,torch.from_numpy(np.stack(pairs))
