package com.example.stroke;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.*;
import org.springframework.http.client.ClientHttpResponse;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.client.DefaultResponseErrorHandler;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;

@CrossOrigin(origins = "*")
@RestController
public class UploadController {

	private final RestTemplate restTemplate = createRestTemplate();

	private static RestTemplate createRestTemplate() {
		RestTemplate rt = new RestTemplate();
		rt.setErrorHandler(new DefaultResponseErrorHandler() {
			@Override
			public boolean hasError(ClientHttpResponse response) throws IOException {
				return false;
			}
		});
		return rt;
	}

	@Value("${ml.predict.url:http://localhost:5000/predict}")
	private String predictUrl;

	@PostMapping("/upload")
	public ResponseEntity<String> upload(@RequestParam("file") MultipartFile file) {
		if (file == null || file.isEmpty()) {
			return ResponseEntity.badRequest()
					.body("{\"error\":\"No file uploaded\"}");
		}

		try {
			ByteArrayResource fileAsResource = new ByteArrayResource(file.getBytes()) {
				@Override
				public String getFilename() {
					String n = file.getOriginalFilename();
					return (n != null && !n.isBlank()) ? n : "scan.png";
				}
			};

			MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
			body.add("file", fileAsResource);

			HttpHeaders headers = new HttpHeaders();
			headers.setContentType(MediaType.MULTIPART_FORM_DATA);

			HttpEntity<MultiValueMap<String, Object>> requestEntity = new HttpEntity<>(body, headers);

			ResponseEntity<String> response = restTemplate.exchange(
					predictUrl,
					HttpMethod.POST,
					requestEntity,
					String.class);

			MediaType ct = response.getHeaders().getContentType();
			HttpHeaders out = new HttpHeaders();
			if (ct != null) {
				out.setContentType(ct);
			} else {
				out.setContentType(MediaType.APPLICATION_JSON);
			}
			return new ResponseEntity<>(response.getBody(), out, response.getStatusCode());
		} catch (ResourceAccessException e) {
			return ResponseEntity.status(HttpStatus.BAD_GATEWAY).body(
					"{\"error\":\"Cannot reach the ML service. Start Flask in ml-model (port 5000).\"}");
		} catch (Exception e) {
			String msg = e.getMessage() != null ? e.getMessage().replace("\"", "'") : "Upload failed";
			return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
					.body("{\"error\":\"" + msg + "\"}");
		}
	}
}
