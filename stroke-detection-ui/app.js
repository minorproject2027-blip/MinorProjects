(function () {
    "use strict";

    function apiBase() {
        if (window.location.protocol === "file:") {
            return "http://localhost:8080";
        }
        return "";
    }

    function mapModelPrediction(raw, confidencePct) {
        var p = (raw || "").toLowerCase();
        var confStr = confidencePct != null ? confidencePct : "";
        var display = "";
        var voice = "";

        if (p === "normal") {
            display = "Normal — " + confStr + " confidence";
            voice =
                "The scanned image shows clear signs consistent with a normal brain scan. Confidence: " +
                confStr +
                ".";
        } else if (p === "ischemic") {
            display = "Ischemic stroke — " + confStr + " confidence";
            voice =
                "The scanned image shows clear signs consistent with ischemic stroke. Confidence: " +
                confStr +
                ".";
        } else if (p === "hemorrhagic") {
            display = "Hemorrhage (hemorrhagic stroke) — " + confStr + " confidence";
            voice =
                "The scanned image shows clear signs consistent with hemorrhagic stroke. Confidence: " +
                confStr +
                ".";
        } else {
            display = (raw || "Unknown") + " — " + confStr + " confidence";
            voice =
                "The scanned image classification result is " +
                (raw || "unknown") +
                ". Confidence: " +
                confStr +
                ".";
        }

        return { display: display, voice: voice };
    }

    let voiceEnabled = true;
    const spokenScrollIds = new Set();
    const pageLoadStart = Date.now();

    function loadVoicesWhenReady() {
        return new Promise((resolve) => {
            const v = window.speechSynthesis.getVoices();
            if (v.length) {
                resolve(v);
                return;
            }
            window.speechSynthesis.addEventListener(
                "voiceschanged",
                function handler() {
                    window.speechSynthesis.removeEventListener("voiceschanged", handler);
                    resolve(window.speechSynthesis.getVoices());
                },
                { once: true }
            );
        });
    }

    function pickSoothingVoice() {
        const voices = window.speechSynthesis.getVoices();
        if (!voices.length) return null;

        const needles = [
            "Sonia Online (Natural) - English (United Kingdom)",
            "Maisie Online (Natural)",
            "Libby Online (Natural)",
            "Natasha Online (Natural)",
            "Aria Online (Natural)",
            "Microsoft Aria Online (Natural)",
            "Google UK English Female",
            "Google US English",
            "Samantha",
            "Karen",
            "Victoria",
            "Jenny",
            "Zira",
        ];

        for (const n of needles) {
            const f = voices.find((x) => x.name.includes(n));
            if (f) return f;
        }

        const neural = voices.find(
            (x) => /natural|neural|premium/i.test(x.name) && /en/i.test(x.lang || "")
        );
        if (neural) return neural;

        const en = voices.filter((v) => /^en(-|$)/i.test(v.lang || ""));
        return en[0] || voices[0];
    }

    function speak(text, options) {
        options = options || {};
        if (!voiceEnabled || !text) return;

        window.speechSynthesis.cancel();

        const u = new SpeechSynthesisUtterance(text);
        const v = pickSoothingVoice();
        if (v) u.voice = v;
        u.rate = options.rate != null ? options.rate : 0.9;
        u.pitch = options.pitch != null ? options.pitch : 0.98;
        u.volume = options.volume != null ? options.volume : 1;

        u.onend = function () {
            if (options.onEnd) options.onEnd();
        };
        u.onerror = function () {
            if (options.onEnd) options.onEnd();
        };

        window.speechSynthesis.speak(u);
    }

    function setFloatingSpeaking(active) {
        const fs = document.getElementById("floatingSphere");
        if (fs) fs.classList.toggle("floating-sphere--speaking", active);
    }

    function typeText(element, text) {
        if (!element) return;
        element.textContent = "";
        let i = 0;
        function step() {
            if (i < text.length) {
                element.textContent += text.charAt(i);
                i++;
                setTimeout(step, 16);
            }
        }
        step();
    }

    function initVoiceToggle() {
        const voiceToggle = document.getElementById("voiceToggle");
        if (!voiceToggle) return;

        voiceToggle.addEventListener("click", function () {
            voiceEnabled = voiceToggle.getAttribute("aria-pressed") !== "true";
            voiceToggle.setAttribute("aria-pressed", voiceEnabled ? "true" : "false");
            voiceToggle.innerHTML = voiceEnabled
                ? '<span class="voice-led"></span> Voice ON'
                : '<span class="voice-led"></span> Voice OFF';
            if (!voiceEnabled) {
                window.speechSynthesis.cancel();
                setFloatingSpeaking(false);
            }
        });
    }

    function initSidebar() {
        const sidebar = document.getElementById("sidebar");
        const openBtn = document.getElementById("menuOpen");
        const closeBtn = document.getElementById("menuClose");
        const backdrop = document.getElementById("sidebarBackdrop");

        function open() {
            if (sidebar) sidebar.classList.add("sidebar--open");
            if (backdrop) backdrop.classList.add("visible");
            document.body.classList.add("menu-open");
        }
        function close() {
            if (sidebar) sidebar.classList.remove("sidebar--open");
            if (backdrop) backdrop.classList.remove("visible");
            document.body.classList.remove("menu-open");
        }

        if (openBtn) openBtn.addEventListener("click", open);
        if (closeBtn) closeBtn.addEventListener("click", close);
        if (backdrop) backdrop.addEventListener("click", close);

        document.querySelectorAll(".sidebar-nav a").forEach(function (a) {
            a.addEventListener("click", function () {
                if (window.innerWidth < 1024) close();
            });
        });
    }

    function initFloatingAssistant() {
        const wrap = document.getElementById("floatingAssistant");
        const sphere = document.getElementById("floatingSphere");
        const caption = document.getElementById("floatingCaption");
        if (!wrap || !sphere) return;

        function positionFromScroll() {
            const doc = document.documentElement;
            const max = Math.max(1, doc.scrollHeight - window.innerHeight);
            const t = window.scrollY / max;
            const marginTop = window.innerHeight * 0.12;
            const travel = window.innerHeight * 0.58;
            const topPx = marginTop + t * travel;
            wrap.style.top = topPx + "px";
        }

        let ticking = false;
        window.addEventListener(
            "scroll",
            function () {
                if (!ticking) {
                    window.requestAnimationFrame(function () {
                        positionFromScroll();
                        ticking = false;
                    });
                    ticking = true;
                }
            },
            { passive: true }
        );
        positionFromScroll();
        window.addEventListener("resize", positionFromScroll);

        const labeled = document.querySelectorAll("[data-scroll-label]");
        const obs = new IntersectionObserver(
            function (entries) {
                entries.forEach(function (entry) {
                    if (!entry.isIntersecting || entry.intersectionRatio < 0.25) return;
                    const el = entry.target;
                    const label = el.getAttribute("data-scroll-label");
                    const sid = el.getAttribute("data-scroll-id") || label;
                    if (caption && label) caption.textContent = label;

                    if (!voiceEnabled || !label) return;

                    const key = (document.body.getAttribute("data-page") || "page") + ":" + sid;
                    if (spokenScrollIds.has(key)) return;

                    const line = el.getAttribute("data-scroll-voice");
                    if (!line) return;

                    const isHome = document.body.getAttribute("data-page") === "home";
                    if (isHome && Date.now() - pageLoadStart < 4500) return;

                    spokenScrollIds.add(key);

                    window.speechSynthesis.cancel();
                    setFloatingSpeaking(true);
                    speak(line, {
                        onEnd: function () {
                            setFloatingSpeaking(false);
                        },
                    });
                });
            },
            { threshold: [0, 0.25, 0.4] }
        );

        labeled.forEach(function (el) {
            obs.observe(el);
        });
    }

    const NEURA_VOICE = {
        home: "Home. Neura is online. Use the menu to open each briefing module.",
        diagnostics:
            "Diagnostics console. Here you can read the simulated assessment output after you run the lab pipeline.",
    };

    function initPageIntro() {
        const page = document.body.getAttribute("data-page");

        if (page === "diagnostics") {
            try {
                if (sessionStorage.getItem("neuraDiag")) return;
            } catch (e) {}
        }

        if (page === "diagnostics" && NEURA_VOICE.diagnostics) {
            loadVoicesWhenReady().then(function () {
                setTimeout(function () {
                    if (!voiceEnabled) return;
                    setFloatingSpeaking(true);
                    speak(NEURA_VOICE.diagnostics, {
                        onEnd: function () {
                            setFloatingSpeaking(false);
                        },
                    });
                }, 400);
            });
            return;
        }

        if (page !== "home" || !NEURA_VOICE.home) return;

        loadVoicesWhenReady().then(function () {
            setTimeout(function () {
                if (!voiceEnabled) return;
                setFloatingSpeaking(true);
                speak(NEURA_VOICE.home, {
                    onEnd: function () {
                        setFloatingSpeaking(false);
                    },
                });
            }, 500);
        });
    }

    window.triggerUpload = function () {
        const fi = document.getElementById("fileInput");
        if (fi) fi.click();
    };

    function setLabBridgeStatus(ok) {
        const el = document.getElementById("labStatusBridge");
        if (!el) return;
        const dot = el.querySelector(".status-dot");
        const msg = el.querySelector(".lab-status-msg");
        if (ok) {
            if (msg) msg.textContent = " Spring bridge (8080): connected";
            if (dot) {
                dot.classList.remove("warn");
                dot.classList.add("on");
            }
        } else {
            if (msg) msg.textContent = " Spring bridge (8080): offline — open via http://localhost:8080";
            if (dot) {
                dot.classList.remove("on");
                dot.classList.add("warn");
            }
        }
    }

    function probeSpringBridge() {
        const base = apiBase();
        fetch(base + "/api/health", { method: "GET" })
            .then(function (r) {
                setLabBridgeStatus(r.ok);
            })
            .catch(function () {
                setLabBridgeStatus(false);
            });
    }

    function initLab() {
        const fileInput = document.getElementById("fileInput");
        if (!fileInput) return;

        probeSpringBridge();

        const uploadZone = document.getElementById("uploadZone");
        const fileNameEl = document.getElementById("fileName");
        const labBadge = document.getElementById("labBadge");

        fileInput.addEventListener("change", function () {
            const file = this.files[0];
            if (!file) return;
            if (!file.type.startsWith("image/")) {
                alert("Please upload a valid image file.");
                return;
            }
            if (fileNameEl) fileNameEl.textContent = file.name;
            if (labBadge) labBadge.textContent = "FILE STAGED";

            const reader = new FileReader();
            reader.onload = function () {
                const prev = document.getElementById("preview");
                if (prev) prev.src = reader.result;
            };
            reader.readAsDataURL(file);
        });

        if (uploadZone) {
            ["dragenter", "dragover"].forEach(function (ev) {
                uploadZone.addEventListener(ev, function (e) {
                    e.preventDefault();
                    uploadZone.classList.add("dragover");
                });
            });
            ["dragleave", "drop"].forEach(function (ev) {
                uploadZone.addEventListener(ev, function (e) {
                    e.preventDefault();
                    uploadZone.classList.remove("dragover");
                });
            });
            uploadZone.addEventListener("drop", function (e) {
                const dt = e.dataTransfer;
                if (!dt || !dt.files.length) return;
                fileInput.files = dt.files;
                fileInput.dispatchEvent(new Event("change", { bubbles: true }));
            });
        }
    }

    window.analyze = async function () {
        const name = document.getElementById("name");
        const age = document.getElementById("age");
        const fileInput = document.getElementById("fileInput");
        const analyzeBtn = document.getElementById("analyzeBtn");
        if (!name || !age || !fileInput) return;

        const n = name.value.trim();
        const a = age.value;
        const file = fileInput.files[0];

        if (!n || !a || !file) {
            alert("Please fill all details and upload a scan.");
            return;
        }

        function readFileAsDataUrl(f) {
            return new Promise(function (resolve, reject) {
                const reader = new FileReader();
                reader.onload = function () {
                    resolve(reader.result);
                };
                reader.onerror = function () {
                    reject(new Error("Failed to read the selected file."));
                };
                reader.readAsDataURL(f);
            });
        }

        function getStrokeVerdictAndType(pred) {
            var p = (pred || "").toLowerCase();
            if (p === "normal") {
                return {
                    strokeVerdict: "No Stroke Detected",
                    strokeType: "Normal scan",
                    relevantTerm: "normal",
                };
            }
            if (p === "ischemic") {
                return {
                    strokeVerdict: "Stroke Detected",
                    strokeType: "Ischemic stroke",
                    relevantTerm: "ischemic stroke",
                };
            }
            if (p === "hemorrhagic") {
                return {
                    strokeVerdict: "Stroke Detected",
                    strokeType: "Hemorrhagic stroke",
                    relevantTerm: "hemorrhagic stroke",
                };
            }
            return {
                strokeVerdict: "Result Uncertain",
                strokeType: p || "unknown",
                relevantTerm: p || "unknown",
            };
        }

        function buildVoiceLine(pred) {
            var info = getStrokeVerdictAndType(pred);
            return (
                "The Scanned image shows clear signs of " +
                info.relevantTerm +
                " prediction@"
            );
        }

        function buildGuidanceHtml(pred) {
            var disclaimer =
                "<p><strong>Consult a doctor:</strong> This is educational and not medical advice.</p>";

            if (pred === "ischemic") {
                return (
                    disclaimer +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Emergency actions</h4>" +
                    "<ul>" +
                    "<li>Call your local emergency number immediately if symptoms are present.</li>" +
                    "<li>Note the exact time symptoms started (or the last time the person was known well).</li>" +
                    "<li>Avoid giving food or drink while waiting for medical help, especially if swallowing is difficult.</li>" +
                    "<li>Keep the person seated/lying comfortably and monitor breathing.</li>" +
                    "</ul>" +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Precautions &amp; lifestyle changes</h4>" +
                    "<ul>" +
                    "<li>Follow all prescribed treatment plans (medication, follow-ups, and monitoring).</li>" +
                    "<li>Manage blood pressure, cholesterol, and blood sugar with your clinician.</li>" +
                    "<li>Adopt a heart-healthy diet and stay physically active as advised.</li>" +
                    "<li>Avoid smoking and limit alcohol intake.</li>" +
                    "</ul>" +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Do’s</h4>" +
                    "<ul>" +
                    "<li>Take medications exactly as prescribed and do not stop suddenly.</li>" +
                    "<li>Attend rehabilitation and therapy sessions if recommended.</li>" +
                    "<li>Keep a log of symptoms and medication adherence for appointments.</li>" +
                    "</ul>" +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Don’ts</h4>" +
                    "<ul>" +
                    "<li>Do not ignore warning signs such as sudden weakness, speech trouble, or facial droop.</li>" +
                    "<li>Do not self-medicate with aspirin or anticoagulants unless your doctor advises.</li>" +
                    "<li>Do not resume driving or strenuous activity without clinician clearance.</li>" +
                    "</ul>"
                );
            }

            if (pred === "hemorrhagic") {
                return (
                    disclaimer +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Risk warnings</h4>" +
                    "<ul>" +
                    "<li>Hemorrhagic stroke can worsen quickly; treat warning signs as an emergency.</li>" +
                    "<li>Call emergency services for severe headache, vomiting, confusion, or new neurological deficits.</li>" +
                    "<li>Avoid over-the-counter NSAIDs (e.g., ibuprofen/naproxen) unless your doctor instructs otherwise.</li>" +
                    "</ul>" +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Emergency actions</h4>" +
                    "<ul>" +
                    "<li>Call your local emergency number immediately if symptoms are present.</li>" +
                    "<li>Inform clinicians about any blood thinners or recent medication changes.</li>" +
                    "<li>Keep the person safe and prevent falls or head injury.</li>" +
                    "<li>Follow dispatcher instructions while waiting for EMS.</li>" +
                    "</ul>" +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Recovery tips</h4>" +
                    "<ul>" +
                    "<li>Rehabilitation and therapy (speech/physical/occupational) can support recovery.</li>" +
                    "<li>Follow blood pressure and monitoring plans closely to reduce re-bleeding risk.</li>" +
                    "<li>Use a structured recovery routine and track progress with your care team.</li>" +
                    "</ul>" +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Do’s</h4>" +
                    "<ul>" +
                    "<li>Attend all follow-up appointments and take medications exactly as prescribed.</li>" +
                    "<li>Report any sudden worsening (headache, confusion, weakness) right away.</li>" +
                    "</ul>" +
                    "<h4 style='margin-top:0.75rem;color:var(--accent);'>Don’ts</h4>" +
                    "<ul>" +
                    "<li>Do not stop or start blood-thinning medications without clinician guidance.</li>" +
                    "<li>Do not ignore worsening symptoms; seek urgent evaluation.</li>" +
                    "</ul>"
                );
            }

            return (
                disclaimer +
                "<h4 style='margin-top:0.75rem;color:var(--accent);'>General precautions</h4>" +
                "<ul>" +
                "<li>If you have stroke-like symptoms, treat them as an emergency regardless of prediction.</li>" +
                "<li>Maintain regular medical checkups and manage risk factors (BP, glucose, lipids).</li>" +
                "<li>Adopt healthy lifestyle habits: sleep, nutrition, exercise, and stress management.</li>" +
                "</ul>"
            );
        }

        const labBadge = document.getElementById("labBadge");
        const mlStatus = document.getElementById("labStatusMl");
        if (labBadge) labBadge.textContent = "RUNNING";
        if (analyzeBtn) analyzeBtn.disabled = true;
        setFloatingSpeaking(true);

        const scanDataUrl = await readFileAsDataUrl(file).catch(function () {
            return null;
        });

        const formData = new FormData();
        formData.append("file", file);

        const base = apiBase();
        let res = null;
        try {
            res = await fetch(base + "/upload", {
                method: "POST",
                body: formData,
            });
        } catch (err) {
            alert(
                "Could not reach the Spring bridge at " +
                    base +
                    ". Start the stroke app (port 8080) and open this page from http://localhost:8080/lab.html — " +
                    (err && err.message ? err.message : "network error")
            );
            if (labBadge) labBadge.textContent = "ERROR";
            setFloatingSpeaking(false);
            if (analyzeBtn) analyzeBtn.disabled = false;
            return;
        }

        var text = null;
        try {
            text = await res.text();
        } catch (e) {
            text = "";
        }

        var data = null;
        try {
            data = JSON.parse(text);
        } catch (e) {
            data = { error: text || "Invalid response from server" };
        }

        if (!res.ok || data.error) {
            var msg = data.error || "Analysis failed (" + res.status + ")";
            alert(msg);
            if (labBadge) labBadge.textContent = "ERROR";
            setFloatingSpeaking(false);
            if (analyzeBtn) analyzeBtn.disabled = false;
            return;
        }

        var pred = data.prediction;
        var conf = typeof data.confidence === "number" ? data.confidence : 0;
        var confPct = Math.round(conf * 1000) / 10 + "%";
        var mapped = mapModelPrediction(pred, confPct);

        if (mlStatus) {
            var dotMl = mlStatus.querySelector(".status-dot");
            var msgMl = mlStatus.querySelector(".lab-status-msg");
            if (msgMl) msgMl.textContent = " ML pipeline: last run OK";
            if (dotMl) {
                dotMl.classList.remove("warn");
                dotMl.classList.add("on");
            }
        }

        var info = getStrokeVerdictAndType(pred);
        var voiceLine = buildVoiceLine(pred);
        var guidanceHtml = buildGuidanceHtml(pred);

        try {
            sessionStorage.setItem(
                "neuraDiag",
                JSON.stringify({
                    display: mapped.display,
                    meta:
                        "Patient: " +
                        n +
                        ", age " +
                        a +
                        ". Model output only - not medical advice.",
                    voice: voiceLine,
                    scanDataUrl: scanDataUrl,
                    heatmapOverlay: data.heatmap_overlay || null,
                    strokeVerdict: info.strokeVerdict,
                    strokeType: info.strokeType,
                    guidanceHtml: guidanceHtml,
                })
            );
        } catch (e) {}

        if (labBadge) labBadge.textContent = "IDLE";
        setFloatingSpeaking(false);
        if (analyzeBtn) analyzeBtn.disabled = false;
        window.location.href = "diagnostics.html";
    };

    function initDiagnosticsPage() {
        const resultText = document.getElementById("resultText");
        const resultMeta = document.getElementById("resultMeta");
        const aiText = document.getElementById("aiVoiceText");

        const uploadedScan = document.getElementById("uploadedScan");
        const heatmapSection = document.getElementById("heatmapSection");
        const heatmapOverlay = document.getElementById("heatmapOverlay");
        const strokeVerdict = document.getElementById("strokeVerdict");
        const strokeType = document.getElementById("strokeType");
        const guidanceContent = document.getElementById("guidanceContent");

        let data = null;
        try {
            const raw = sessionStorage.getItem("neuraDiag");
            if (raw) data = JSON.parse(raw);
        } catch (e) {}

        if (data && resultText) {
            resultText.textContent = data.display;
            if (resultMeta) resultMeta.textContent = data.meta;

            if (uploadedScan && data.scanDataUrl) uploadedScan.src = data.scanDataUrl;
            if (strokeVerdict) strokeVerdict.textContent = data.strokeVerdict || "";
            if (strokeType) strokeType.textContent = data.strokeType || "";
            if (guidanceContent && data.guidanceHtml)
                guidanceContent.innerHTML = data.guidanceHtml;

            if (heatmapSection && heatmapOverlay && data.heatmapOverlay) {
                heatmapSection.style.display = "block";
                heatmapOverlay.src = "data:image/png;base64," + data.heatmapOverlay;
            } else if (heatmapSection) {
                heatmapSection.style.display = "none";
            }

            if (data.voice) {
                typeText(aiText, data.voice);
                if (voiceEnabled) {
                    setFloatingSpeaking(true);
                    speak(data.voice, {
                        onEnd: function () {
                            setFloatingSpeaking(false);
                        },
                    });
                }
            }
        } else if (resultText) {
            resultText.textContent =
                "Awaiting a lab run. Open Imaging Lab to upload and analyze.";
        }
    }

    document.addEventListener("DOMContentLoaded", function () {
        initVoiceToggle();
        initSidebar();
        initFloatingAssistant();
        initLab();

        if (document.body.getAttribute("data-page") === "diagnostics") {
            initDiagnosticsPage();
        }

        initPageIntro();
    });
})();

