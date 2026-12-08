import unittest,tempfile
from pathlib import Path
import numpy as np
import cv2
from pipeline import detect,PID,transform,SRC,DST,W,H
from make_demo import scene,writer
from run_video import process_video
class PipelineTests(unittest.TestCase):
    def test_transform(self):
        actual=cv2.perspectiveTransform(SRC.reshape(1,4,2),transform())[0]
        np.testing.assert_allclose(actual,DST,atol=.01)
    def test_lanes(self):
        for off in [-35,0,35]:
            r=detect(scene(off)); self.assertTrue(r['valid']); self.assertLess(abs(r['center']-(240+off)),5)
    def test_dim(self): self.assertTrue(detect(scene(0,'dim'))['valid'])
    def test_dashed(self): self.assertTrue(detect(scene(0,'dashed'))['valid'])
    def test_missing(self): self.assertFalse(detect(scene(0,'missing'))['valid'])
    def test_occluded(self): self.assertFalse(detect(scene(0,'occluded'))['valid'])
    def test_marker(self):
        self.assertTrue(detect(scene(marker=True))['marker']); self.assertFalse(detect(scene(marker=False))['marker'])
    def test_bad_frames(self):
        for frame in [None,np.zeros((0,0,3),np.uint8),np.zeros((4,4)),np.zeros((4,4,3),float)]:
            with self.assertRaises(ValueError): detect(frame)
    def test_pid(self):
        p=PID(); self.assertGreater(p.step(.2,.1),0); self.assertLessEqual(abs(p.step(100,.1)),1); self.assertIsNone(p.step(None,.1)); self.assertEqual(p.integral,0)
        with self.assertRaises(ValueError): p.step(1,0)
    def test_video(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'input.mp4'; dest=Path(d)/'out.mp4'; w=writer(src); w.write(scene()); w.release()
            result=process_video(src,dest); self.assertEqual(len(result),1); self.assertTrue(dest.is_file()); self.assertTrue(dest.with_suffix('.csv').is_file())
            with self.assertRaises(ValueError): process_video(src,src)
            with self.assertRaises(FileNotFoundError): process_video(Path(d)/'missing.mp4',dest)
if __name__=='__main__': unittest.main()
