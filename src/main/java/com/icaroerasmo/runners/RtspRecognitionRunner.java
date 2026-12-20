package com.icaroerasmo.runners;

import com.icaroerasmo.detectors.movement.MovementAlertPolicy;
import com.icaroerasmo.detectors.movement.MovementDetector;
import com.icaroerasmo.detectors.movement.MovementResultStore;
import com.icaroerasmo.detectors.person.services.FaceRecognitionRuntime;
import com.icaroerasmo.detectors.person.services.FaceRecognitionService;
import com.icaroerasmo.detectors.person.services.FaceRecognizerHolderService;
import com.icaroerasmo.pipeline.CameraPipeline;
import com.icaroerasmo.pipeline.RtspCameraStreamWorker;
import com.icaroerasmo.properties.CameraProperties;
import com.icaroerasmo.properties.StreamsProperties;
import com.icaroerasmo.properties.TrainingProperties;
import com.icaroerasmo.service.RtspFrameExtractorService;
import com.icaroerasmo.service.TelegramPublisherService;
import lombok.RequiredArgsConstructor;
import lombok.extern.log4j.Log4j2;
import org.jetbrains.annotations.NotNull;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Component;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

@Log4j2
@Component
@RequiredArgsConstructor
public class RtspRecognitionRunner {

    private final FaceRecognitionService faceRecognitionService;
    private final FaceRecognizerHolderService faceRecognizerHolderService;
    private final RtspFrameExtractorService rtspFrameExtractorService;
    private final TelegramPublisherService telegramPublisherService;
    private final StreamsProperties streamsProperties;
    private final TrainingProperties trainingProperties;
    private final CameraPipeline cameraPipeline;
    private final MovementDetector movementDetector;
    private final MovementResultStore movementResultStore;
    @Qualifier("movementAlertPolicy")
    private final MovementAlertPolicy movementAlertPolicy;
    @Qualifier("petAlertPolicy")
    private final MovementAlertPolicy petAlertPolicy;

    /**
     * Worker pool plus one future per camera. Promoted from {@link #start} locals
     * so the stalled-stream supervisor can cancel a stuck worker and resubmit a
     * fresh one. Volatile because it is written during startup and read by the
     * scheduler thread.
     */
    private volatile CameraStreamWorkers streamWorkers;

    /**
     * Startup orchestration only. The per-camera reconnect/hibernate/backoff
     * lifecycle and the per-frame pipeline live in {@link RtspCameraStreamWorker}
     * and {@link CameraPipeline}.
     */
    public void start(String... args) throws Exception {

        try {
            File trainingRootDir = getTrainedFile();
            FaceRecognitionRuntime faceRecognizer = faceRecognitionService.ensureTrained(trainingRootDir.toPath());

            // Initialize the holder with the trained recognizer
            faceRecognizerHolderService.updateRecognizer(faceRecognizer);

            List<CameraProperties> cameraProperties = streamsProperties.getCameras();
            if (cameraProperties == null || cameraProperties.isEmpty()) {
                throw new IllegalStateException("No cameras configured under object-detection.streams.cameras");
            }

            // Cameras with enabled=false are skipped entirely: no frame grab, no
            // detection worker, no reconnect/retry, so a broken stream costs nothing.
            List<CameraProperties> activeCameras = enabledCameras(cameraProperties);
            if (activeCameras.isEmpty()) {
                log.warn("All {} configured camera(s) are disabled (enabled: false) - nothing to process",
                        cameraProperties.size());
                return;
            }
            log.info("Starting {} of {} configured camera(s)", activeCameras.size(), cameraProperties.size());

            // Pool grows on demand: a worker stuck in a native grab never frees its
            // thread, so a fixed-size pool could starve the supervisor's resubmission.
            streamWorkers = new CameraStreamWorkers(Executors.newCachedThreadPool(), this::createWorker);

            for (CameraProperties camera : activeCameras) {
                if (camera.getUrl() == null || camera.getUrl().isBlank()) {
                    continue;
                }

                streamWorkers.submit(camera);
            }

            // Wait for all camera streams to complete (they run indefinitely, so this won't return)
            for (Future<?> future : streamWorkers.futures().values()) {
                try {
                    future.get(); // This will block if the task is still running
                } catch (CancellationException e) {
                    log.info("Camera stream was resubmitted by the stalled-stream supervisor");
                } catch (Exception e) {
                    log.error("Camera stream processing failed", e);
                }
            }

            // No shutdown(): the pool must stay open so stalled streams can be
            // resubmitted for the whole lifetime of the application.

        } catch (Exception e) {
            log.error("Error in RtspRecognitionRunner", e);
            throw e;
        }
    }

    /**
     * Cancels the current worker of a camera (interrupting a blocked join) and
     * submits a fresh one. Called by {@link StreamStallSupervisor} when the
     * camera's frame heartbeat stalls.
     */
    public void restartCamera(CameraProperties camera) {
        if (streamWorkers == null) {
            throw new IllegalStateException("Camera stream workers have not been started yet");
        }
        streamWorkers.submit(camera);
    }

    private Runnable createWorker(CameraProperties camera) {
        return new RtspCameraStreamWorker(
            camera,
            rtspFrameExtractorService,
            telegramPublisherService,
            cameraPipeline,
            movementDetector,
            movementResultStore,
            movementAlertPolicy,
            petAlertPolicy
        );
    }

    /**
     * Returns only the cameras that should actually be processed, i.e. the ones
     * with {@code enabled} not set to {@code false}. Null entries are dropped so
     * the result can be used for counting threads safely.
     */
    static List<CameraProperties> enabledCameras(List<CameraProperties> all) {
        if (all == null || all.isEmpty()) {
            return new ArrayList<>();
        }
        List<CameraProperties> enabled = new ArrayList<>(all.size());
        for (CameraProperties camera : all) {
            if (camera != null && camera.isEnabled()) {
                enabled.add(camera);
            }
        }
        return enabled;
    }

    @NotNull
    private File getTrainedFile() {
        String trainingRootFolder = trainingProperties.getRootFolder();

        // Try 1: Check if it's an absolute path or relative path on filesystem
        File filesystemFolder = new File(trainingRootFolder);
        if (filesystemFolder.exists() && filesystemFolder.isDirectory()) {
            log.debug("Found training folder on filesystem: {}", filesystemFolder.getAbsolutePath());
            return filesystemFolder;
        }

        // Try 2: Check in /app/train (Docker runtime path)
        File dockerFolder = new File("/app/train");
        if (dockerFolder.exists() && dockerFolder.isDirectory()) {
            log.debug("Found training folder in Docker path: {}", dockerFolder.getAbsolutePath());
            return dockerFolder;
        }

        // Try 3: Check classpath (development/JAR with embedded resources)
        ClassPathResource trainingResource = new ClassPathResource(trainingRootFolder);
        if (trainingResource.exists()) {
            try {
                File trainingRootDir = trainingResource.getFile();
                log.debug("Found training folder on classpath: {}", trainingRootDir.getAbsolutePath());
                return trainingRootDir;
            } catch (IOException ex) {
                log.warn("Unable to extract training folder from JAR classpath, will try to use JAR resources", ex);
                // If JAR extraction fails, we'll create a fallback or error
                throw new IllegalStateException("Training root folder '" + trainingRootFolder + "' found in JAR but cannot be extracted. " +
                        "For Docker, mount training data at /app/train or set TRAINING_ROOT_FOLDER environment variable.", ex);
            }
        }

        // No training folder found anywhere
        throw new IllegalStateException(
                "Training root folder '" + trainingRootFolder + "' not found in any of the following locations:\n" +
                "1. Filesystem path: " + filesystemFolder.getAbsolutePath() + "\n" +
                "2. Docker path: /app/train\n" +
                "3. Classpath resource: " + trainingRootFolder + "\n" +
                "Please ensure your training dataset is available in one of these locations.");
    }

}
