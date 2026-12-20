package com.icaroerasmo.config;

import com.icaroerasmo.properties.GeneralProperties;
import com.icaroerasmo.properties.StreamsProperties;
import com.icaroerasmo.runners.RtspRecognitionRunner;
import com.icaroerasmo.runners.StreamStallSupervisor;
import com.icaroerasmo.service.StreamHeartbeatRegistry;
import jakarta.annotation.PostConstruct;
import lombok.RequiredArgsConstructor;
import lombok.extern.log4j.Log4j2;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.util.StringUtils;

import java.util.Locale;

@Log4j2
@Configuration
@RequiredArgsConstructor
public class BeansAndConfig {

    private final GeneralProperties generalProperties;

    @PostConstruct
    public void init() {
        setLocale();
    }

    /**
     * Wires the stalled-stream supervisor to the runner's worker pool. The halt
     * action is only reached when the frame heartbeat stays dead after every
     * allowed worker restart, i.e. a native grab is stuck where interrupts do
     * not unblock it.
     */
    @Bean
    public StreamStallSupervisor streamStallSupervisor(StreamHeartbeatRegistry heartbeatRegistry,
                                                       StreamsProperties streamsProperties,
                                                       RtspRecognitionRunner rtspRecognitionRunner) {
        return new StreamStallSupervisor(
            heartbeatRegistry,
            streamsProperties::getCameras,
            rtspRecognitionRunner::restartCamera,
            // halt(0) instead of System.exit(0): the graceful shutdown path already
            // hung Spring modules with native workers in this project, and the
            // container restart policy (unless-stopped) cleans up the leftover
            // native threads.
            () -> Runtime.getRuntime().halt(0));
    }

    private void setLocale() {
        if (StringUtils.hasText(generalProperties.getLocale())) {
            Locale.setDefault(Locale.forLanguageTag(generalProperties.getLocale()));
            log.info("Locale set to: {}", generalProperties.getLocale());
        }
    }
}
