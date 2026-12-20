package com.icaroerasmo.runners;

import com.icaroerasmo.properties.CameraProperties;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.locks.LockSupport;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for the worker pool: one future per camera, and a resubmit always
 * replaces (cancels) the previous worker instead of adding a second one.
 */
class CameraStreamWorkersTest {

    private ExecutorService executor;
    private List<CameraProperties> builtFor;
    private CameraStreamWorkers workers;

    @BeforeEach
    void setUp() {
        executor = Executors.newCachedThreadPool();
        builtFor = new ArrayList<>();
        workers = new CameraStreamWorkers(executor, camera -> {
            builtFor.add(camera);
            // Blocks until interrupted, like a worker stuck in a native grab.
            return () -> LockSupport.park();
        });
    }

    @AfterEach
    void tearDown() {
        executor.shutdownNow();
    }

    private CameraProperties camera(String name) {
        CameraProperties camera = new CameraProperties();
        camera.setName(name);
        camera.setUrl("rtsp://example.local/" + name);
        return camera;
    }

    @Test
    void keepsOneFuturePerCamera() {
        workers.submit(camera("cam1"));
        workers.submit(camera("cam2"));

        assertEquals(2, workers.futures().size());
        assertEquals(2, builtFor.size());
    }

    @Test
    void resubmitReplacesTheWorkerWithoutDuplicatingIt() {
        workers.submit(camera("cam1"));
        Future<?> first = workers.futures().get("cam1");

        workers.submit(camera("cam1"));
        Future<?> second = workers.futures().get("cam1");

        assertEquals(1, workers.futures().size());
        assertNotSame(first, second);
        assertTrue(first.isCancelled(), "the previous worker must be cancelled");
        assertFalse(second.isCancelled());
        assertEquals(2, builtFor.size());
    }

    @Test
    void resubmitDoesNotDisturbOtherCameras() {
        workers.submit(camera("cam1"));
        workers.submit(camera("cam2"));
        Future<?> other = workers.futures().get("cam2");

        workers.submit(camera("cam1"));

        assertSame(other, workers.futures().get("cam2"));
        assertFalse(other.isCancelled());
        assertEquals(2, workers.futures().size());
    }
}
