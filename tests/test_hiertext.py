import unittest

try:
    import numpy as np
    import cv2
except ModuleNotFoundError:
    raise unittest.SkipTest('training image dependencies unavailable')

from train.hiertext import Index, rectify, select


class PhotoTest(unittest.TestCase):
    def test_distance_boundary(self):
        index = Index()
        index.insert(('first', 0))
        self.assertTrue(index.matches(('first', 0xFFFFFFFF)))
        self.assertTrue(index.matches(('near', (1 << 48) | (1 << 32) | 1)))
        self.assertFalse(index.matches(('other', (1 << 48) | (1 << 32) | (1 << 16) | 1)))

    def test_oriented_crop(self):
        rgb = np.zeros((24, 48, 3), np.uint8)
        rgb[:, :24] = 255
        pts = np.array([[0, 0], [47, 0], [47, 23], [0, 23]])
        for angle in [0, 90, 180, 270]:
            rotation = cv2.getRotationMatrix2D((24, 12), angle, 1.)
            rotation[:, 2] += (16, 28)
            image = cv2.warpAffine(rgb, rotation, (80, 80))
            vertices = cv2.transform(pts[None].astype('float32'), rotation)[0]
            crop = np.asarray(rectify(image, vertices))
            self.assertEqual(crop.shape[:2], (23, 47))
            self.assertGreater(crop[:, :10].mean(), crop[:, -10:].mean())

    def test_selection_does_not_rank_by_label(self):
        word = dict(legible=True, handwritten=False, vertical=False, text='AB',
                    vertices=[[0,0], [47,0], [47,23], [0,23]])
        words = [word, dict(word), dict(word, text='-'), dict(word, handwritten=True)]
        photo = dict(image_id='a', image_width=48, image_height=24,
                     paragraphs=[dict(lines=[dict(words=words)])])
        before = [r[1] for r in select(photo)]
        word['text'] = '1234'
        self.assertEqual(sorted(before), [0,1])
        self.assertEqual(before, [r[1] for r in select(photo)])
