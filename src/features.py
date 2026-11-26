"""Reconstructed from thesis Figures 21–22; original feature calculation."""
import cv2
import dlib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import distance

def image_resize(image, width=None, height=None, inter=cv2.INTER_AREA):
    h, w = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    return cv2.resize(image, dim, interpolation=inter)

def get_lip_movements_sequence(video, fps, img_width=500,
                               detector=None, predictor=None,
                               sequence_differences=True):
    if detector is None:
        detector = dlib.get_frontal_face_detector()
    if predictor is None:
        predictor = dlib.shape_predictor('models/shape_predictor_68_face_landmarks.dat')
    sequence = []
    lip_ids = [61, 62, 63, 65, 66, 67]
    landmarks = {lm: {'x': [], 'y': []} for lm in lip_ids}
    rect = None
    for frame in video.iter_frames(fps=fps):
        image = image_resize(frame, width=img_width)
        # Retain the original screenshot's conversion convention.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)
        if not len(faces):
            sequence.append(0)
            continue
        rect = faces[0]
        shape = predictor(gray, rect)
        for lm in lip_ids:
            landmarks[lm]['x'].append(shape.part(lm).x)
            landmarks[lm]['y'].append(shape.part(lm).y)
    if rect is None:
        raise ValueError('No face detected in the clip')
    for lm in lip_ids:
        for axis in ('x', 'y'):
            landmarks[lm][axis] = gaussian_filter(landmarks[lm][axis], sigma=1)
    # The thesis uses the last detected face rectangle for all distances.
    for i in range(len(landmarks[67]['x'])):
        def point(lm):
            return landmarks[lm]['x'][i], landmarks[lm]['y'][i]
        lip_separation = sum(distance.euclidean(point(a), point(b))
                             for a, b in [(67, 61), (66, 62), (65, 63)]) / 3
        lip_separation /= ((rect.right() - rect.left()) * (rect.bottom() - rect.top()))
        sequence.append(lip_separation)
    if sequence_differences:
        sequence = np.array([abs(sequence[i] - sequence[i-1]) for i in range(1, len(sequence))])
    return gaussian_filter(sequence, sigma=1)
