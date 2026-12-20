package com.icaroerasmo.runners;

import com.icaroerasmo.properties.CameraProperties;
import com.icaroerasmo.service.StreamHeartbeatRegistry;
import lombok.RequiredArgsConstructor;
import lombok.extern.log4j.Log4j2;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;
import java.util.function.Supplier;

/**
 * Restarts camera stream workers whose frame heartbeat stopped updating.
 *
 * <p>The heartbeat is refreshed by the frame producer/consumer, so a worker
 * whose native grab blocked (thread interrupts do not break out of it) shows up
 * as a stale heartbeat while the worker itself stays alive. Two consecutive
 * stale checks trigger a cancel + resubmit of the worker. If the heartbeat
 * still never recovers after the allowed restarts, the JVM is halted so the
 * container restart policy brings the module back with fresh threads.
 */
@Log4j2
@RequiredArgsConstructor
public class StreamStallSupervisor {

    /** Heartbeat older than this counts as stale. */
    public static final long STALL_THRESHOLD_NANOS = TimeUnit.SECONDS.toNanos(90);

    /** Consecutive stale checks required before a worker is restarted. */
    public static final int STRIKE_LIMIT = 2;

    /** Restarts allowed while the heartbeat stays dead before the JVM is halted. */
    public static final int MAX_RESTART_ATTEMPTS = 3;

    private final StreamHeartbeatRegistry heartbeatRegistry;
    private final Supplier<List<CameraProperties>> cameras;
    private final Consumer<CameraProperties> restartAction;
    private final Runnable haltAction;

    private final Map<String, Integer> strikes = new ConcurrentHashMap<>();
    private final Map<String, Integer> restartAttempts = new ConcurrentHashMap<>();
    private final AtomicBoolean halted = new AtomicBoolean();

    /**
     * Checks every enabled camera and restarts the workers whose heartbeat has
     * been stale on two consecutive checks.
     *
     * @param nowNanos current time on the same clock as the heartbeat
     * @return the cameras restarted during this sweep
     */
    public List<String> sweep(long nowNanos) {
        List<String> restarted = new ArrayList<>();
        List<CameraProperties> configured = cameras.get();
        if (configured == null || configured.isEmpty()) {
            return restarted;
        }

        for (CameraProperties camera : RtspRecognitionRunner.enabledCameras(configured)) {
            if (camera.getName() == null) {
                continue;
            }
            try {
                check(camera, nowNanos, restarted);
            } catch (Exception e) {
                log.error("Stalled-stream check failed for camera '{}'", camera.getName(), e);
            }
        }
        return restarted;
    }

    private void check(CameraProperties camera, long nowNanos, List<String> restarted) {
        String name = camera.getName();
        Long lastBeat = heartbeatRegistry.lastBeatNano(name);

        if (lastBeat == null) {
            // Producer not running (connecting, retrying or hibernating): there is
            // no stuck thread to recover, so the reconnect lifecycle owns it.
            strikes.remove(name);
            restartAttempts.remove(name);
            return;
        }

        if (nowNanos - lastBeat < STALL_THRESHOLD_NANOS) {
            strikes.remove(name);
            restartAttempts.remove(name);
            return;
        }

        int strike = strikes.merge(name, 1, Integer::sum);
        if (strike < STRIKE_LIMIT) {
            log.warn("Camera '{}' heartbeat stale for {}s ({}/{})",
                name, TimeUnit.NANOSECONDS.toSeconds(nowNanos - lastBeat), strike, STRIKE_LIMIT);
            return;
        }
        strikes.remove(name);

        int attempts = restartAttempts.merge(name, 1, Integer::sum);
        if (attempts > MAX_RESTART_ATTEMPTS) {
            haltOnce(name);
            return;
        }

        log.warn("Camera '{}' heartbeat stalled for {}s - restarting stream worker ({}/{})",
            name, TimeUnit.NANOSECONDS.toSeconds(nowNanos - lastBeat), attempts, MAX_RESTART_ATTEMPTS);
        restartAction.accept(camera);
        restarted.add(name);
    }

    private void haltOnce(String name) {
        if (!halted.compareAndSet(false, true)) {
            return;
        }
        log.error("Camera '{}' heartbeat still dead after {} worker restarts - halting JVM for container restart",
            name, MAX_RESTART_ATTEMPTS);
        haltAction.run();
    }
}
