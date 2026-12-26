from __future__ import annotations
import ctypes, json, sys, threading, time
from dataclasses import dataclass
from pathlib import Path
import cv2
import mss
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QSlider, QSpinBox,
    QVBoxLayout, QWidget)

@dataclass
class Detection:
    x1: float; y1: float; x2: float; y2: float; score: float; class_id: int

class ModelRunner:
    """Local model adapter: ONNX Runtime, optional NCNN, or optional TFLite."""
    def __init__(self, path: str, input_size: int = 640):
        self.path = Path(path); self.kind = self.path.suffix.lower()
        self.input_size = input_size; self.names = {}
        sidecar = self.path.with_suffix(".json")
        if sidecar.exists():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            self.input_size = int(meta.get("inputSize", meta.get("input_size", input_size)))
            names = meta.get("names", meta.get("class_names", []))
            self.names = ({i: str(v) for i, v in enumerate(names)} if isinstance(names, list)
                          else {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else {})
        if self.kind == ".onnx":
            import onnxruntime as ort
            available = ort.get_available_providers()
            providers = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in available]
            providers.append("CPUExecutionProvider")
            self.session = ort.InferenceSession(str(self.path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            shape = self.session.get_inputs()[0].shape
            self.nhwc = len(shape) == 4 and isinstance(shape[-1], int) and shape[-1] in (320,416,512,640,800,1024)
            self.backend = " / ".join(self.session.get_providers())
        elif self.kind == ".param":
            import ncnn
            self.net = ncnn.Net()
            self.net.opt.use_vulkan_compute = False
            if self.net.load_param(str(self.path)) != 0 or self.net.load_model(str(self.path.with_suffix(".bin"))) != 0:
                raise RuntimeError("NCNN could not load this .param/.bin pair.")
            self.ncnn = ncnn; self.backend = "NCNN CPU"
        elif self.kind == ".tflite":
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                try: from tensorflow.lite import Interpreter
                except ImportError as exc: raise RuntimeError("Install tflite-runtime or TensorFlow to use TFLite.") from exc
            self.session = Interpreter(model_path=str(self.path), num_threads=4)
            self.session.allocate_tensors()
            self.input_detail = self.session.get_input_details()[0]
            self.output_details = self.session.get_output_details()
            self.backend = "TFLite CPU"
        else:
            raise RuntimeError("Choose .onnx, .param (+ matching .bin), or .tflite.")

    def infer(self, frame, threshold, iou):
        h, w = frame.shape[:2]; size = self.input_size
        scale = min(size / w, size / h)
        nw, nh = round(w * scale), round(h * scale)
        resized = cv2.resize(frame, (nw, nh))
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        px, py = (size - nw)//2, (size - nh)//2
        canvas[py:py+nh, px:px+nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        if self.kind == ".onnx":
            tensor = rgb.astype(np.float32) / 255.0
            tensor = tensor[None] if self.nhwc else np.transpose(tensor, (2,0,1))[None]
            output = self.session.run(None, {self.input_name: tensor})[0]
        elif self.kind == ".tflite":
            tensor = rgb[None] if self.input_detail["dtype"] == np.uint8 else (rgb.astype(np.float32)/255.0)[None]
            self.session.set_tensor(self.input_detail["index"], tensor); self.session.invoke()
            output = self.session.get_tensor(self.output_details[0]["index"])
        else:
            mat = self.ncnn.Mat.from_pixels_resize(rgb, self.ncnn.Mat.PixelType.PIXEL_RGB, size, size, size, size)
            mat.substract_mean_normalize([0,0,0], [1/255,1/255,1/255])
            ex = self.net.create_extractor(); ex.input("in0", mat)
            ret, out = ex.extract("out0")
            if ret != 0: raise RuntimeError("NCNN inference failed. Check model input/output blob names.")
            output = np.asarray(out)
        items = decode_yolo(output, threshold, px, py, scale, w, h, size)
        if not items: return []
        boxes = [[d.x1,d.y1,d.x2-d.x1,d.y2-d.y1] for d in items]
        keep = cv2.dnn.NMSBoxes(boxes, [d.score for d in items], threshold, iou)
        return [items[int(i)] for i in np.asarray(keep).reshape(-1)]

def decode_yolo(output, threshold, px, py, scale, width, height, size):
    a = np.asarray(output, dtype=np.float32).squeeze()
    if a.ndim == 3: a = a[0]
    if a.ndim != 2: raise RuntimeError(f"Unsupported model output tensor: {np.asarray(output).shape}")
    if a.shape[0] <= 256 and a.shape[0] < a.shape[1]: a = a.T
    if a.shape[1] < 6: raise RuntimeError(f"Unsupported YOLO output layout: {a.shape}")
    detections = []
    for row in a:
        if len(row) == 6:
            x1,y1,x2,y2,score,cls = map(float,row)
            cls = int(cls)
        else:
            # YOLOv8 raw: xywh + class scores. YOLOv5 raw: xywh + objectness + class scores.
            if len(row) == 85:  # standard YOLOv5: xywh, objectness, 80 class scores
                scores = row[5:]; cls = int(np.argmax(scores)); score = float(row[4] * scores[cls])
            else:  # YOLOv8: xywh followed by class scores
                scores = row[4:]; cls = int(np.argmax(scores)); score = float(scores[cls])
            if score < threshold: continue
            cx,cy,bw,bh = map(float,row[:4])
            x1,y1,x2,y2 = cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2
        if score < threshold: continue
        if max(abs(x1),abs(y1),abs(x2),abs(y2)) <= 1.5:
            x1*=size; x2*=size; y1*=size; y2*=size
        x1,x2 = (x1-px)/scale,(x2-px)/scale
        y1,y2 = (y1-py)/scale,(y2-py)/scale
        x1,x2 = np.clip([x1,x2],0,width); y1,y2 = np.clip([y1,y2],0,height)
        if x2>x1 and y2>y1: detections.append(Detection(float(x1),float(y1),float(x2),float(y2),float(score),cls))
    return detections

class Overlay(QWidget):
    def __init__(self):
        super().__init__(); self.items=[]; self.names={}
        self.draw_outline=True; self.draw_fill=False; self.draw_labels=True; self.fill_alpha=55
        self.setWindowFlags(Qt.FramelessWindowHint|Qt.WindowStaysOnTopHint|Qt.Tool|Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_TranslucentBackground); self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setGeometry(QApplication.primaryScreen().geometry())
    def showEvent(self, event):
        super().showEvent(event)
        # Keep the visualization from feeding its own boxes back into screen capture.
        if sys.platform == "win32":
            try:
                ctypes.windll.user32.SetWindowDisplayAffinity(int(self.winId()), 0x00000011)
            except Exception:
                pass
    def set_items(self, items, names): self.items,self.names=items,names; self.update()
    def paintEvent(self, event):
        p=QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        for d in self.items:
            c=QColor(80,220,255,235); x,y=int(d.x1),int(d.y1); w,h=int(d.x2-d.x1),int(d.y2-d.y1)
            if self.draw_fill: p.fillRect(x,y,w,h,QColor(c.red(),c.green(),c.blue(),self.fill_alpha))
            if self.draw_outline: p.setPen(QPen(c,2)); p.drawRect(x,y,w,h)
            if self.draw_labels:
                label=f"{self.names.get(d.class_id, 'class '+str(d.class_id))}  {d.score:.0%}"
                p.setFont(QFont("Segoe UI",9,QFont.DemiBold)); p.setPen(c); p.drawText(x,max(15,y-6),label)

class Worker(QThread):
    updated=Signal(object,object,float,str); failed=Signal(str)
    def __init__(self, runner, monitor_index, confidence, iou, fps, roi):
        super().__init__(); self.runner=runner; self.monitor_index=monitor_index
        self.confidence=confidence; self.iou=iou; self.fps=fps; self.roi=roi
        self.stop_event=threading.Event()
    def stop(self): self.stop_event.set(); self.wait(5000)
    def run(self):
        try:
            with mss.mss() as sct:
                monitors=sct.monitors[1:]
                if not monitors: raise RuntimeError("No capturable Windows display was found.")
                monitor=monitors[min(self.monitor_index,len(monitors)-1)]
                delay=1/max(1,self.fps)
                while not self.stop_event.is_set():
                    started=time.perf_counter()
                    frame=cv2.cvtColor(np.asarray(sct.grab(monitor))[:,:,:3],cv2.COLOR_RGB2BGR)
                    if self.roi:
                        h,w=frame.shape[:2]; side=int(min(w,h)*.72); x,y=(w-side)//2,(h-side)//2
                        found=self.runner.infer(frame[y:y+side,x:x+side],self.confidence,self.iou)
                        found=[Detection(d.x1+x,d.y1+y,d.x2+x,d.y2+y,d.score,d.class_id) for d in found]
                    else: found=self.runner.infer(frame,self.confidence,self.iou)
                    elapsed=time.perf_counter()-started
                    self.updated.emit(found,self.runner.names,1/max(elapsed,1e-6),self.runner.backend)
                    self.stop_event.wait(max(0,delay-elapsed))
        except Exception as exc: self.failed.emit(str(exc))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("AimBuddy Desktop — Vision Lab"); self.resize(540,610)
        self.runner=None; self.worker=None; self.overlay=Overlay()
        self.model_label=QLabel("No model loaded"); self.status=QLabel("Load a local model to begin."); self.status.setWordWrap(True)
        self.display=QComboBox()
        with mss.mss() as sct:
            for i,m in enumerate(sct.monitors[1:]): self.display.addItem(f"Display {i+1} · {m['width']}×{m['height']}",i)
        self.conf=QSlider(Qt.Horizontal); self.conf.setRange(5,95); self.conf.setValue(35)
        self.iou=QSlider(Qt.Horizontal); self.iou.setRange(10,90); self.iou.setValue(45)
        self.fps=QSpinBox(); self.fps.setRange(1,60); self.fps.setValue(20)
        self.roi=QCheckBox("Centered region of interest")
        self.outline=QCheckBox("Detection outlines"); self.outline.setChecked(True)
        self.fill=QCheckBox("Transparent region fill")
        self.labels=QCheckBox("Class labels and confidence"); self.labels.setChecked(True)
        self.opacity=QSlider(Qt.Horizontal); self.opacity.setRange(5,180); self.opacity.setValue(55)
        self.load=QPushButton("Load model"); self.load.clicked.connect(self.load_model)
        self.start=QPushButton("Start screen detection"); self.start.clicked.connect(self.toggle)
        form=QFormLayout(); form.addRow("Model",self.model_label); form.addRow("Display",self.display)
        form.addRow("Confidence",self.conf); form.addRow("NMS IoU",self.iou); form.addRow("Capture FPS",self.fps); form.addRow("Fill opacity",self.opacity)
        layout=QVBoxLayout(); title=QLabel("AIMBUDDY DESKTOP"); title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title); layout.addWidget(self.load); layout.addLayout(form)
        for w in (self.roi,self.outline,self.fill,self.labels,self.start,self.status): layout.addWidget(w)
        note=QLabel("Local visual detection only. No game input, camera steering, or automated aiming."); note.setWordWrap(True); layout.addWidget(note)
        root=QWidget(); root.setLayout(layout); self.setCentralWidget(root)
        self.setStyleSheet("QMainWindow,QWidget{background:#101216;color:#e8edf2;font-family:'Segoe UI';} QPushButton{background:#202832;border:1px solid #465462;border-radius:8px;padding:10px;} QSlider::groove:horizontal{height:5px;background:#36414c;} QSlider::handle:horizontal{background:#62d8ef;width:14px;margin:-5px 0;border-radius:7px;}")
        for control in (self.outline,self.fill,self.labels): control.stateChanged.connect(self.sync_overlay)
        self.opacity.valueChanged.connect(self.sync_overlay)
    def load_model(self):
        path,_=QFileDialog.getOpenFileName(self,"Load model","","Models (*.onnx *.param *.tflite)")
        if not path:return
        try:
            self.runner=ModelRunner(path); self.model_label.setText(Path(path).name)
            self.status.setText(f"Loaded · {self.runner.backend} · input {self.runner.input_size}px")
        except Exception as exc: QMessageBox.critical(self,"Model load failed",str(exc))
    def sync_overlay(self):
        self.overlay.draw_outline=self.outline.isChecked(); self.overlay.draw_fill=self.fill.isChecked()
        self.overlay.draw_labels=self.labels.isChecked(); self.overlay.fill_alpha=self.opacity.value()
    def toggle(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop(); self.worker=None; self.overlay.hide(); self.start.setText("Start screen detection"); self.status.setText("Detection stopped."); return
        if not self.runner:
            QMessageBox.information(self,"Load a model","Load an ONNX, NCNN or TFLite model first."); return
        self.sync_overlay()
        self.worker=Worker(self.runner,self.display.currentData() or 0,self.conf.value()/100,self.iou.value()/100,self.fps.value(),self.roi.isChecked())
        self.worker.updated.connect(self.on_update); self.worker.failed.connect(self.on_error)
        self.worker.start(); self.overlay.show(); self.start.setText("Stop screen detection")
        self.status.setText("Capturing selected Windows display…")
    def on_update(self,items,names,fps,backend):
        self.overlay.set_items(items,names); self.status.setText(f"Running · {len(items)} objects · {fps:.1f} inference FPS · {backend}")
    def on_error(self,message):
        if self.worker and self.worker.isRunning(): self.worker.stop()
        self.worker=None; self.overlay.hide(); self.start.setText("Start screen detection")
        QMessageBox.critical(self,"Detection stopped",message)
    def closeEvent(self,event):
        if self.worker and self.worker.isRunning(): self.worker.stop()
        self.overlay.close(); event.accept()

def main():
    if sys.platform == "win32":
        try: ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception: pass
    app=QApplication(sys.argv); app.setStyle("Fusion")
    window=MainWindow(); window.show(); sys.exit(app.exec())
if __name__=="__main__": main()
