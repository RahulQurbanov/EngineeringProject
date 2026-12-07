# T28 – Camera Setup and Processing Time

## Hardware
- CPU: Intel Core i5-8250U @ 1.60 GHz
- GPU: Intel UHD Graphics 620
- Camera resolution: 640 × 480
- Camera access: Successfully tested using OpenCV.

## Processing time
Face detection and gaze estimation were measured together using `GazeEstimator.estimate_faces(frame)`.

- Average: 533.4 ms per sampled frame
- Median: 491 ms
- Minimum: 55.7 ms
- Maximum: 1296.8 ms

Test output: `capture_Raphael/samples/performance_test.csv`

## Limitation
Processing time varies with the number of detected faces. The measurement does not establish a guaranteed 1 FPS capture rate. Face detection and gaze estimation were not timed separately.
