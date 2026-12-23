# Real-Time Multi-Face Recognition

Detects, tracks and identifies several faces at once in a live camera feed. New people can be added from a few photographs, without retraining the model.

<p align="center">
  <img src="assets/face-recognition.gif" alt="Several faces recognised in a video stream" />
</p>

## Pipeline

| Stage | Method |
|---|---|
| Face detection | SCRFD (default) or YOLOv5-face |
| Alignment | Landmark-based alignment |
| Tracking | ByteTrack |
| Recognition | ArcFace embeddings |
| Matching | Cosine similarity |

<p align="center">
  <img src="assets/sequence-diagram.png" alt="Sequence diagram of the recognition pipeline" />
</p>

## Installation

```bash
conda create -n face-dev python=3.9
conda activate face-dev
pip install torch==1.9.1+cpu torchvision==0.10.1+cpu torchaudio==0.9.1 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
```

Model weights are not included. Download them from the links in each folder and place them there:

- [SCRFD weights](face_detection/scrfd/weights/README.md)
- [YOLOv5-face weights](face_detection/yolov5_face/weights/README.md)
- [ArcFace weights](face_recognition/arcface/weights/README.md)

## Usage

1. Create a folder for each person and add their photographs:

   ```
   datasets/new_persons/
   ├── person-1/
   │   ├── image1.jpg
   │   └── image2.jpg
   └── person-2/
       └── image1.jpg
   ```

2. Register the new people:

   ```bash
   python add_persons.py
   ```

3. Start recognition:

   ```bash
   python recognize.py
   ```

`detect.py` runs detection only, and `tracking.py` runs detection with tracking.

Face data is biometric personal data. Obtain consent before collecting or processing it.

## References

- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [YOLOv5-face](https://github.com/deepcam-cn/yolov5-face)
- [InsightFace: ArcFace](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch)
- [InsightFace-REST](https://github.com/SthPhoenix/InsightFace-REST)

## License

[MIT License](LICENSE.md), copyright Vector Nguyễn.
