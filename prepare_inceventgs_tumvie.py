"""Build the upstream IncEventGS TUM-VIE layout from an official raw release."""

import argparse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tarfile import open as open_tar
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from dsec_data import camera_matrix


def prepare(root, sequence, output, calibration_set='A'):
    calibration = root/f'camera-calibration{calibration_set}.json'
    marker = root/f'mocap-imu-calibration{calibration_set}.json'
    raw = root/sequence
    event_file = (raw/f'{sequence}-events_left.h5').resolve(strict=True)
    data = json.loads(calibration.read_text())
    values = data['value0']['intrinsics'][0]['intrinsics']
    k = camera_matrix([values[field] for field in ('fx','fy','cx','cy')])
    d = np.array([values[f'k{i}'] for i in range(1,5)])
    size = tuple(data['value0']['resolution'][0])
    maps = cv2.fisheye.initUndistortRectifyMap(k,d,np.eye(3),k,size,cv2.CV_32FC1)

    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'tumvie'
        scene = stage/sequence
        frames = scene/'left_images_undistorted'
        frames.mkdir(parents=True)
        copyfile(calibration,stage/calibration.name)
        copyfile(marker,stage/'mocap-imu-calib.json')
        (scene/event_file.name).symlink_to(event_file)
        rectified = deepcopy(data)
        for i in range(1,5):
            rectified['value0']['intrinsics'][0]['intrinsics'][f'k{i}'] = 0.
        (scene/'calib_undist.json').write_text(json.dumps(rectified,indent=2)+'\n')
        with open_tar(raw/f'{sequence}-vi_gt_data.tar.gz',mode='r|gz') as archive:
            for member in archive:
                name = Path(member.name)
                if name.as_posix() in ('mocap_data.txt','left_images/image_timestamps_left.txt'):
                    dest = (scene if name.name=='mocap_data.txt' else frames)/name.name
                    with archive.extractfile(member) as stream:
                        dest.write_bytes(stream.read())
                elif name.parent==Path('left_images') and name.suffix=='.jpg':
                    with archive.extractfile(member) as stream:
                        image = cv2.imdecode(np.frombuffer(stream.read(),dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
                    if image is None or image.shape[::-1]!=size:
                        raise ValueError(f'Invalid raw TUM-VIE image {name}')
                    image = cv2.remap(image,*maps,cv2.INTER_LINEAR)
                    if not cv2.imwrite(str(frames/name.name),image,[cv2.IMWRITE_JPEG_QUALITY,100]):
                        raise OSError(f'Could not write rectified frame {name.name}')
        timestamps = np.loadtxt(BytesIO((frames/'image_timestamps_left.txt').read_bytes()))
        names = sorted(frames.glob('*.jpg'))
        indices = [int(name.stem) for name in names]
        if len(indices)!=len(timestamps) or indices!=list(range(indices[0],indices[0]+len(indices))):
            raise ValueError('Rectified images do not match the timestamps')
        stage.rename(output)
    print(sequence,len(timestamps),'rectified visual frames',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('sequence',choices=('mocap-desk','mocap-desk2','mocap-1d-trans','mocap-3d-trans','mocap-6dof'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--calibration',choices=('A','B'),default='A')
    args = parser.parse_args()
    prepare(args.root,args.sequence,args.output,args.calibration)
