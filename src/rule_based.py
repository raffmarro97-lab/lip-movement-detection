"""Reconstructed frame-level experiment (Figures 31–36)."""
import argparse
from pathlib import Path
import cv2
import dlib
import numpy as np
import matplotlib.pyplot as plt
from moviepy.editor import VideoFileClip
from .features import get_lip_movements_sequence

def run(video_path, predictor_path, show=True):
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))
    with VideoFileClip(str(video_path)) as video:
        lip_sequence = get_lip_movements_sequence(video, fps=30, img_width=500,
            detector=detector, predictor=predictor, sequence_differences=False)
    threshold = np.percentile(lip_sequence, 33)
    cap = cv2.VideoCapture(str(video_path))
    speaking_frames = silence_frames = i = 0
    try:
        # The original loop reads one frame before classifying the subsequent frames.
        ret, frame_prev = cap.read()
        if not ret:
            raise OSError('Cannot read video')
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while i < frame_count:
            ret, frame_current = cap.read()
            if not ret:
                break
            if i >= len(lip_sequence):
                raise ValueError('Feature sequence is shorter than video loop')
            gray_current = cv2.cvtColor(frame_current, cv2.COLOR_BGR2GRAY)
            gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY)
            faces = detector(gray_current)
            mask = None
            for face in faces:
                shape = predictor(gray_current, face)
                mouth_points = (shape.part(48).x, shape.part(54).x,
                                shape.part(51).y, shape.part(57).y)
                x_min = np.min(mouth_points[:2]) - 5
                x_max = np.max(mouth_points[:2]) + 5
                y_min = np.min(mouth_points[2:]) - 5
                y_max = np.max(mouth_points[2:]) + 3
                cv2.rectangle(gray_current, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
                mask = np.zeros(frame_current.shape[:2], dtype=np.uint8)
                mask[y_min:y_max, x_min:x_max] = 255
            if mask is not None:
                kernel = np.ones((3, 3), np.uint8)
                mouth_gray_current = cv2.bitwise_and(gray_current, gray_current, mask=mask)
                _, thresh = cv2.threshold(mouth_gray_current, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(frame_current, contours, -1, (0, 255, 0), 3)
            is_speaking = lip_sequence[i] > threshold
            if is_speaking:
                speaking_frames += 1
            else:
                silence_frames += 1
            if show:
                plt.imshow(cv2.cvtColor(frame_current, cv2.COLOR_BGR2RGB))
                plt.title('Speaking' if is_speaking else 'Silence')
                plt.show()
            i += 1
            frame_prev = frame_current
    finally:
        cap.release()
    print('Numero totale di Silence frames:', silence_frames)
    print('Numero totale di Speaking frames:', speaking_frames)
    return silence_frames, speaking_frames

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', default='data/Eric_Durow_Cut_clip.mp4')
    parser.add_argument('--predictor', default='models/shape_predictor_68_face_landmarks.dat')
    parser.add_argument('--no-display', action='store_true')
    args = parser.parse_args()
    run(args.video, args.predictor, show=not args.no_display)
