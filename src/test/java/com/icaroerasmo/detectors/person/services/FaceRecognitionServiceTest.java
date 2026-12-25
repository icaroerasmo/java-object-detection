package com.icaroerasmo.detectors.person.services;

import com.icaroerasmo.model.FaceRecognition;
import com.icaroerasmo.repository.TrainedDatasetRepository;
import com.icaroerasmo.repository.TrainingMetadataRepository;
import com.icaroerasmo.utils.MatUtil;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Rect;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.opencv.global.opencv_core.CV_8UC3;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.mockito.Mockito.mock;

/**
 * Regression tests for per-person crop identification: every detected person is
 * cropped from the original frame and identified on its own, with face rects
 * translated back to full-frame coordinates and unique identities per frame.
 */
class FaceRecognitionServiceTest {

    private final List<Rect> ownedRects = new ArrayList<>();
    private final List<Mat> ownedMats = new ArrayList<>();

    private Rect rect(int x, int y, int w, int h) {
        Rect rect = new Rect(x, y, w, h);
        ownedRects.add(rect);
        return rect;
    }

    private static void fill(Mat mat, int blue, int green, int red) {
        org.bytedeco.javacpp.indexer.UByteIndexer indexer = mat.createIndexer();
        try {
            for (int y = 0; y < mat.rows(); y++) {
                for (int x = 0; x < mat.cols(); x++) {
                    indexer.put(y, x, 0, blue);
                    indexer.put(y, x, 1, green);
                    indexer.put(y, x, 2, red);
                }
            }
        } finally {
            indexer.release();
        }
    }

    private static int pixel(Mat mat, int x, int y, int channel) {
        org.bytedeco.javacpp.indexer.UByteIndexer indexer = mat.createIndexer();
        try {
            return indexer.get(y, x, channel);
        } finally {
            indexer.release();
        }
    }

    /** Deterministic crop-level recognizer: the ROI width selects the identity. */
    private static class CropAwareService extends FaceRecognitionService {
        private final List<Mat> seenCrops = new ArrayList<>();

        CropAwareService() {
            super(mock(DeepLearningFaceDetectionService.class), new MatUtil(),
                mock(TrainingMetadataRepository.class), mock(TrainedDatasetRepository.class));
        }

        @Override
        List<FaceRecognition.DetectedFaces> recognizeFaces(FaceRecognitionRuntime runtime, Mat image) {
            seenCrops.add(image.clone());
            if (image.cols() == 120 && image.rows() == 200) {
                return List.of(new FaceRecognition.DetectedFaces("Icaro", 0.20, new Rect(20, 30, 40, 40)));
            }
            if (image.cols() == 140 && image.rows() == 200) {
                return List.of(new FaceRecognition.DetectedFaces("Rafaela", 0.18, new Rect(30, 40, 40, 40)));
            }
            return List.of();
        }
    }

    @Test
    void identifiesEachPersonFromItsOwnCropAndTranslatesFaceRect() {
        CropAwareService service = new CropAwareService();
        Mat frame = new Mat(400, 800, CV_8UC3, new Scalar(0, 0, 0, 0));
        ownedMats.add(frame);
        // Distinct colours prove each recognition pass sees the person's own ROI.
        Mat icaroRoi = new Mat(frame, new Rect(10, 20, 120, 200));
        Mat rafaelaRoi = new Mat(frame, new Rect(400, 30, 140, 200));
        fill(icaroRoi, 10, 20, 30);
        fill(rafaelaRoi, 200, 100, 50);
        icaroRoi.release();
        rafaelaRoi.release();

        List<Rect> people = List.of(rect(10, 20, 120, 200), rect(400, 30, 140, 200));
        FaceRecognition result = service.testPeople(new FaceRecognitionRuntime(null, java.util.Map.of()), frame, people);

        assertEquals(2, service.seenCrops.size());
        assertEquals(120, service.seenCrops.get(0).cols());
        assertEquals(200, service.seenCrops.get(0).rows());
        assertEquals(10, pixel(service.seenCrops.get(0), 0, 0, 0));
        assertEquals(140, service.seenCrops.get(1).cols());
        assertEquals(200, service.seenCrops.get(1).rows());
        assertEquals(200, pixel(service.seenCrops.get(1), 0, 0, 0));

        assertEquals(2, result.getFaces().size());
        assertEquals("Icaro", result.getByPersonRect().get(people.get(0)).getPersonName());
        assertEquals("Rafaela", result.getByPersonRect().get(people.get(1)).getPersonName());
        FaceRecognition.DetectedFaces first = result.getFaces().get(0);
        FaceRecognition.DetectedFaces second = result.getFaces().get(1);
        assertEquals("Icaro", first.getPersonName());
        assertEquals("Rafaela", second.getPersonName());
        assertEquals(30, first.getFaceRect().x());
        assertEquals(50, first.getFaceRect().y());
        assertEquals(430, second.getFaceRect().x());
        assertEquals(70, second.getFaceRect().y());
    }

    @Test
    void duplicateKnownIdentityIsDemotedToUnknownForAllButClosestPerson() {
        List<FaceRecognition.DetectedFaces> perPerson = new ArrayList<>();
        perPerson.add(new FaceRecognition.DetectedFaces("Icaro", 0.30, rect(10, 10, 20, 20)));
        perPerson.add(new FaceRecognition.DetectedFaces("Icaro", 0.12, rect(200, 10, 20, 20)));
        perPerson.add(new FaceRecognition.DetectedFaces("Rafaela", 0.20, rect(400, 10, 20, 20)));

        FaceRecognitionService.applyUniqueIdentities(perPerson);

        assertEquals("Unknown", perPerson.get(0).getPersonName());
        assertEquals("Icaro", perPerson.get(1).getPersonName());
        assertEquals("Rafaela", perPerson.get(2).getPersonName());
    }

    @Test
    void clampToFrameKeepsRoiInsideFrameAndRejectsInvalidRects() {
        Rect clamped = FaceRecognitionService.clampToFrame(rect(-20, -10, 100, 100), 800, 400);
        assertEquals(0, clamped.x());
        assertEquals(0, clamped.y());
        assertEquals(80, clamped.width());
        assertEquals(90, clamped.height());

        assertNull(FaceRecognitionService.clampToFrame(null, 800, 400));
        assertNull(FaceRecognitionService.clampToFrame(rect(900, 0, 50, 50), 800, 400));
    }
}
