"""Default CLI contract without any OpenCV installation or test-time model weights."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import predict


class PredictionIO(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frames = self.root / 'frames'
        self.frames.mkdir()
        self.labels = np.zeros((32, 46), np.uint8)
        self.labels[9:20, 11:22] = 1
        self.mask_path = self.root / 'mask.png'
        Image.fromarray(self.labels * 255).save(self.mask_path)
        for i in range(3):
            Image.new('RGB', (46, 32), (199, 70, 10+i*40)).save(self.frames / f'{i:05}.jpg')

    def run_predict(self, source):
        destination = self.root / 'output'
        calls = []
        def mock_track(stream, labels):
            np.testing.assert_array_equal(self.labels, labels)
            for index, image in enumerate(stream):
                self.assertEqual(image.shape, (32, 46, 3))
                self.assertTrue(image.flags.c_contiguous)
                np.testing.assert_allclose(image[0, 0], [10+index*40, 70, 199], atol=6)
                calls.append(index)
                if index:
                    yield np.roll(labels, index, axis=1)
        modules = {'cv2': None, 'kernel': types.SimpleNamespace(track=mock_track)}
        args = list(map(str, (source, self.mask_path, destination)))
        with patch.dict(sys.modules, modules), redirect_stdout(StringIO()):
            predict.main(args)
            self.assertEqual(calls, [0, 1, 2])
            self.assertEqual(sorted(p.name for p in destination.iterdir()), ['00001.png', '00002.png'])
            for index in (1, 2):
                with Image.open(destination / f'{index:05}.png') as result:
                    np.testing.assert_array_equal(np.asarray(result), np.roll(self.labels, index, axis=1))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                predict.main(args)
            self.assertEqual(calls, [0, 1, 2])

    def test_directory(self):
        self.run_predict(self.frames)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'requires FFmpeg executable')
    def test_mp4(self):
        video = self.root / 'rgb.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(self.frames/'%05d.jpg'),
                        '-c:v', 'mpeg4', '-q:v', '2', str(video)], check=True)
        self.run_predict(video)

    def test_wrong_shape(self):
        Image.new('RGB', (30, 20)).save(self.frames / '00000.jpg')
        module = types.SimpleNamespace(track=lambda stream, labels: iter(stream))
        with patch.dict(sys.modules, {'cv2': None, 'kernel': module}), \
                redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            predict.main(list(map(str, (self.frames, self.mask_path, self.root / 'output'))))
        self.assertIn('different dimensions', err.getvalue())
