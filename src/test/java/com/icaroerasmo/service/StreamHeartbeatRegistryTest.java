package com.icaroerasmo.service;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for the per-camera frame heartbeat registry. No threads or Spring
 * context are involved: every method is driven directly.
 */
class StreamHeartbeatRegistryTest {

    private StreamHeartbeatRegistry registry;

    @BeforeEach
    void setUp() {
        registry = new StreamHeartbeatRegistry();
    }

    @Test
    void cameraEntersTheMapOnlyWhenTheProducerOpensIt() {
        StreamHeartbeatRegistry.Beat beat = registry.newBeat();
        assertNull(registry.lastBeatNano("cam1"), "a handle alone must not register the camera");

        registry.open("cam1", beat);
        assertNotNull(registry.lastBeatNano("cam1"));
        assertNull(registry.lastBeatNano("cam2"));
    }

    @Test
    void beatRefreshesTheTimestamp() {
        StreamHeartbeatRegistry.Beat beat = registry.newBeat();
        registry.open("cam1", beat);
        Long first = registry.lastBeatNano("cam1");

        registry.beat(beat);
        Long second = registry.lastBeatNano("cam1");

        assertNotNull(second);
        assertTrue(second >= first);
    }

    @Test
    void closeOnlyRemovesTheRunThatOwnsTheEntry() {
        StreamHeartbeatRegistry.Beat superseded = registry.newBeat();
        registry.open("cam1", superseded);

        StreamHeartbeatRegistry.Beat current = registry.newBeat();
        registry.open("cam1", current);

        registry.close("cam1", superseded);
        assertNotNull(registry.lastBeatNano("cam1"),
            "a superseded run exiting late must not clear the entry of the run that replaced it");

        registry.close("cam1", current);
        assertNull(registry.lastBeatNano("cam1"));
    }

    @Test
    void nullNamesAndHandlesAreIgnored() {
        StreamHeartbeatRegistry.Beat beat = registry.newBeat();
        registry.open(null, beat);
        registry.beat(null);
        registry.close(null, beat);

        assertNull(registry.lastBeatNano(null));
        assertNull(registry.lastBeatNano("cam1"));
    }
}
