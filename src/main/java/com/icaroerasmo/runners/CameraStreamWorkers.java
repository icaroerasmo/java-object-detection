package com.icaroerasmo.runners;

import com.icaroerasmo.properties.CameraProperties;
import lombok.RequiredArgsConstructor;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.function.Function;

/**
 * Owns the camera worker thread pool and keeps a single future per camera, so a
 * stalled stream can be cancelled and resubmitted without duplicating workers.
 *
 * <p>The pool grows on demand: a worker blocked inside a native grab never
 * frees its thread, and a fixed-size pool would starve the resubmission.
 */
@RequiredArgsConstructor
public class CameraStreamWorkers {

    private final ExecutorService executor;
    private final Function<CameraProperties, Runnable> workerFactory;

    private final Map<String, Future<?>> futures = new ConcurrentHashMap<>();

    /**
     * Submits the worker of a camera, cancelling and replacing any worker
     * previously registered under the same camera.
     */
    public synchronized Future<?> submit(CameraProperties camera) {
        String key = key(camera);
        Future<?> previous = futures.get(key);
        if (previous != null) {
            previous.cancel(true);
        }
        Future<?> future = executor.submit(workerFactory.apply(camera));
        futures.put(key, future);
        return future;
    }

    /**
     * @return an immutable snapshot of the current future of each camera.
     */
    public Map<String, Future<?>> futures() {
        return Map.copyOf(futures);
    }

    private static String key(CameraProperties camera) {
        if (camera.getName() != null) {
            return camera.getName();
        }
        return camera.getUrl() != null ? camera.getUrl() : "unknown";
    }
}
