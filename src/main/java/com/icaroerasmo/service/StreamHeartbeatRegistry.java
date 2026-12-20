package com.icaroerasmo.service;

import org.springframework.stereotype.Component;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Tracks, per camera, when the frame pipeline last made progress. The frame
 * producer registers the camera when it starts and the consumer refreshes the
 * timestamp after every frame handed to the pipeline, so a producer blocked
 * inside a native grab (where thread interrupts do not help) shows up as a
 * stale heartbeat while the worker itself stays alive.
 *
 * <p>Cameras enter the map only when a producer actually starts, which keeps
 * disabled or still-connecting cameras out of the supervision scope.
 */
@Component
public class StreamHeartbeatRegistry {

    private final Map<String, Beat> beats = new ConcurrentHashMap<>();

    /**
     * Creates the heartbeat handle of a single producer run. The camera is not
     * tracked until {@link #open(String, Beat)} is called by the producer.
     */
    public Beat newBeat() {
        return new Beat();
    }

    /**
     * Starts tracking the camera as actively producing.
     */
    public void open(String cameraName, Beat beat) {
        if (cameraName == null || beat == null) {
            return;
        }
        beat.lastBeatNanos = System.nanoTime();
        beats.put(cameraName, beat);
    }

    /**
     * Refreshes the heartbeat of an open producer run.
     */
    public void beat(Beat beat) {
        if (beat != null) {
            beat.lastBeatNanos = System.nanoTime();
        }
    }

    /**
     * Stops tracking the camera run. The entry is removed only when the given
     * handle is still the current one, so a superseded run exiting late cannot
     * clear the entry of the run that replaced it.
     */
    public void close(String cameraName, Beat beat) {
        if (cameraName == null || beat == null) {
            return;
        }
        beats.remove(cameraName, beat);
    }

    /**
     * @return the last heartbeat timestamp in nanoseconds, or {@code null} when
     * the camera is not being tracked (no producer running).
     */
    public Long lastBeatNano(String cameraName) {
        if (cameraName == null) {
            return null;
        }
        Beat beat = beats.get(cameraName);
        return beat == null ? null : beat.lastBeatNanos;
    }

    /**
     * Handle of a single producer run; carries its last heartbeat timestamp.
     */
    public static final class Beat {
        private volatile long lastBeatNanos;

        private Beat() {
        }
    }
}
