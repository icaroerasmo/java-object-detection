package com.icaroerasmo.model;

import lombok.AllArgsConstructor;
import lombok.Data;
import org.bytedeco.opencv.opencv_core.Rect;

import java.util.List;
import java.util.Map;

@Data
@AllArgsConstructor
public class FaceRecognition {
    private List<DetectedFaces> faces;
    /** Exact identity per detected person rectangle, when recognition ran per crop. */
    private Map<Rect, DetectedFaces> byPersonRect;

    public FaceRecognition(List<DetectedFaces> faces) {
        this(faces, Map.of());
    }

    @Data
    @AllArgsConstructor
    public static class DetectedFaces {
        private String personName;
        private Double distance;
        private Rect faceRect;
    }
}
