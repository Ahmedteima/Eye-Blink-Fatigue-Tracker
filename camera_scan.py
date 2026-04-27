"""Quick camera diagnostic — lists every VideoCapture index that opens."""
import cv2

print('Scanning camera indices 0-9...\n')

backends = [
    ('CAP_DSHOW (DirectShow)', cv2.CAP_DSHOW),
    ('CAP_MSMF  (Media Foundation)', cv2.CAP_MSMF),
    ('CAP_ANY   (default)', cv2.CAP_ANY),
]

for name, backend in backends:
    print(f'-- {name} --')
    found = False
    for idx in range(10):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ret, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        be = cap.getBackendName()
        print(f'  index {idx}: opened=True  read={ret}  size={w}x{h}  backend={be}')
        cap.release()
        found = True
    if not found:
        print('  (no cameras opened with this backend)')
    print()
