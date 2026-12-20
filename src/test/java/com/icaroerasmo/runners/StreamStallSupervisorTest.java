package com.icaroerasmo.runners;

import com.icaroerasmo.properties.CameraProperties;
import com.icaroerasmo.service.StreamHeartbeatRegistry;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for the stalled-stream supervisor: strike hysteresis, restart
 * scoping to enabled cameras and the last-resort halt. The restart and halt
 * actions are recorded instead of executed, so no worker or JVM is touched.
 */
class StreamStallSupervisorTest {

    private StreamHeartbeatRegistry registry;
    private List<CameraProperties> cameras;
    private List<String> restarted;
    private AtomicInteger haltCount;
    private StreamStallSupervisor supervisor;

    @BeforeEach
    void setUp() {
        registry = new StreamHeartbeatRegistry();
        cameras = new ArrayList<>();
        restarted = new ArrayList<>();
        haltCount = new AtomicInteger();
        supervisor = new StreamStallSupervisor(
            registry,
            () -> cameras,
            camera -> restarted.add(camera.getName()),
            haltCount::incrementAndGet);
    }

    private CameraProperties camera(String name, boolean enabled) {
        CameraProperties camera = new CameraProperties();
        camera.setName(name);
        camera.setUrl("rtsp://example.local/" + name);
        camera.setEnabled(enabled);
        return camera;
    }

    private StreamHeartbeatRegistry.Beat openHeartbeat(String name) {
        StreamHeartbeatRegistry.Beat beat = registry.newBeat();
        registry.open(name, beat);
        return beat;
    }

    /**
     * A sweep time far enough ahead of "now" that any heartbeat opened before
     * the call is older than the stall threshold.
     */
    private long staleNow() {
        return System.nanoTime() + StreamStallSupervisor.STALL_THRESHOLD_NANOS + TimeUnit.SECONDS.toNanos(1);
    }

    @Test
    void freshHeartbeatIsNeverRestarted() {
        cameras.add(camera("cam1", true));
        openHeartbeat("cam1");

        assertTrue(supervisor.sweep(System.nanoTime()).isEmpty());
        assertTrue(supervisor.sweep(System.nanoTime()).isEmpty());

        assertTrue(restarted.isEmpty());
        assertEquals(0, haltCount.get());
    }

    @Test
    void staleHeartbeatRestartsOnlyAfterTwoConsecutiveStrikes() {
        cameras.add(camera("cam1", true));
        openHeartbeat("cam1");

        assertTrue(supervisor.sweep(staleNow()).isEmpty(), "first stale check is only a strike");

        assertEquals(List.of("cam1"), supervisor.sweep(staleNow()), "second stale check restarts");
        assertEquals(1, restarted.size());
        assertEquals(0, haltCount.get());
    }

    @Test
    void disabledCameraIsNeverRestarted() {
        cameras.add(camera("cam1", true));
        cameras.add(camera("cam2", false));
        openHeartbeat("cam1");
        openHeartbeat("cam2");

        assertTrue(supervisor.sweep(staleNow()).isEmpty());
        assertEquals(List.of("cam1"), supervisor.sweep(staleNow()));
        assertTrue(supervisor.sweep(staleNow()).isEmpty());

        assertEquals(List.of("cam1"), restarted, "the disabled camera must stay out of supervision");
        assertEquals(0, haltCount.get());
    }

    @Test
    void cameraWithoutHeartbeatIsNotSupervised() {
        // Enabled, but its producer never started (still connecting or hibernating).
        cameras.add(camera("cam1", true));

        for (int i = 0; i < 5; i++) {
            assertTrue(supervisor.sweep(staleNow()).isEmpty());
        }

        assertTrue(restarted.isEmpty());
        assertEquals(0, haltCount.get());
    }

    @Test
    void cameraWithoutNameIsSkipped() {
        CameraProperties unnamed = new CameraProperties();
        unnamed.setUrl("rtsp://example.local/unnamed");
        cameras.add(unnamed);

        assertTrue(supervisor.sweep(staleNow()).isEmpty());
        assertTrue(restarted.isEmpty());
    }

    @Test
    void restartIsNotRepeatedOnTheFollowingSweep() {
        cameras.add(camera("cam1", true));
        openHeartbeat("cam1");

        assertTrue(supervisor.sweep(staleNow()).isEmpty());
        assertEquals(List.of("cam1"), supervisor.sweep(staleNow()));

        // Strikes restart after every resubmit, so the next stale check must not
        // cancel and submit a second worker right away.
        assertTrue(supervisor.sweep(staleNow()).isEmpty());
        assertEquals(1, restarted.size());
    }

    @Test
    void heartbeatUpdateClearsPendingStrike() {
        cameras.add(camera("cam1", true));
        StreamHeartbeatRegistry.Beat beat = openHeartbeat("cam1");

        assertTrue(supervisor.sweep(staleNow()).isEmpty(), "first stale check is only a strike");

        registry.beat(beat);
        assertTrue(supervisor.sweep(System.nanoTime()).isEmpty(), "fresh heartbeat clears the strike");

        assertTrue(supervisor.sweep(staleNow()).isEmpty(), "stale again counts as a new first strike");
        assertTrue(restarted.isEmpty());
    }

    @Test
    void haltsAfterMaxRestartAttemptsWithoutFurtherRestarts() {
        cameras.add(camera("cam1", true));
        openHeartbeat("cam1");

        for (int i = 0; i < StreamStallSupervisor.MAX_RESTART_ATTEMPTS; i++) {
            assertTrue(supervisor.sweep(staleNow()).isEmpty());
            assertEquals(List.of("cam1"), supervisor.sweep(staleNow()));
        }
        assertEquals(StreamStallSupervisor.MAX_RESTART_ATTEMPTS, restarted.size());
        assertEquals(0, haltCount.get());

        // The heartbeat never recovered: one more cycle reaches the last resort.
        assertTrue(supervisor.sweep(staleNow()).isEmpty());
        assertTrue(supervisor.sweep(staleNow()).isEmpty());
        assertEquals(1, haltCount.get());
        assertEquals(StreamStallSupervisor.MAX_RESTART_ATTEMPTS, restarted.size());

        // Halting is a one-shot decision; later sweeps neither restart nor halt.
        supervisor.sweep(staleNow());
        supervisor.sweep(staleNow());
        assertEquals(1, haltCount.get());
        assertEquals(StreamStallSupervisor.MAX_RESTART_ATTEMPTS, restarted.size());
    }
}
