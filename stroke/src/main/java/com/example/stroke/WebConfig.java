package com.example.stroke;

import org.springframework.context.annotation.Configuration;
import org.springframework.web.servlet.config.annotation.ResourceHandlerRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

@Configuration
public class WebConfig implements WebMvcConfigurer {

	private static String strokeUiLocation() {
		Path[] candidates = new Path[] {
				Paths.get("stroke-detection-ui").toAbsolutePath().normalize(),
				Paths.get("..", "stroke-detection-ui").toAbsolutePath().normalize(),
		};
		for (Path p : candidates) {
			if (Files.isDirectory(p) && Files.isRegularFile(p.resolve("index.html"))) {
				String uri = p.toUri().toString();
				return uri.endsWith("/") ? uri : uri + "/";
			}
		}
		return Paths.get("..", "stroke-detection-ui").toAbsolutePath().normalize().toUri().toString();
	}

	@Override
	public void addResourceHandlers(ResourceHandlerRegistry registry) {
		registry.addResourceHandler("/**")
				.addResourceLocations(strokeUiLocation());
	}
}
