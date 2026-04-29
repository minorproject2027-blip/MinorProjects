(function () {
    "use strict";

    const WELCOME_SPEAK = "Welcome to Neura.";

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

        const ranked = [
            "Sonia Online (Natural) - English (United Kingdom)",
            "Maisie Online (Natural)",
            "Libby Online (Natural)",
            "Natasha Online (Natural)",
            "Aria Online (Natural)",
            "Microsoft Aria Online (Natural)",
            "Google UK English Female",
            "Samantha",
            "Karen",
            "Victoria",
            "Jenny",
            "Zira",
        ];

        for (const needle of ranked) {
            const found = voices.find((x) => x.name.includes(needle));
            if (found) return found;
        }

        const neural = voices.find((x) => /natural|neural|premium/i.test(x.name) && /en/i.test(x.lang || ""));
        if (neural) return neural;

        const en = voices.filter((v) => /^en(-|$)/i.test(v.lang || ""));
        return en[0] || voices[0];
    }

    function speakWelcome(onEnd) {
        window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(WELCOME_SPEAK);
        const voice = pickSoothingVoice();
        if (voice) u.voice = voice;
        u.rate = 0.9;
        u.pitch = 0.98;
        u.volume = 1;
        u.onend = function () {
            if (onEnd) onEnd();
        };
        u.onerror = function () {
            if (onEnd) onEnd();
        };
        window.speechSynthesis.speak(u);
    }

    function goHome() {
        const screen = document.getElementById("splashScreen");
        if (screen) {
            screen.classList.add("splash-exit");
        }
        setTimeout(function () {
            window.location.href = "home.html";
        }, 900);
    }

    const titleEl = document.getElementById("splashTitle");
    const subEl = document.getElementById("splashSub");
    const fallback = document.getElementById("splashFallback");
    const enterBtn = document.getElementById("splashEnterBtn");

    function runAfterSubtitle() {
        loadVoicesWhenReady().then(function () {
            let finished = false;
            function done() {
                if (finished) return;
                finished = true;
                setTimeout(goHome, 1000);
            }

            try {
                speakWelcome(done);
            } catch (e) {
                done();
            }

            setTimeout(function () {
                if (!finished && !window.speechSynthesis.speaking) {
                    if (fallback) fallback.hidden = false;
                }
            }, 3200);
        });
    }

    requestAnimationFrame(function () {
        if (titleEl) titleEl.classList.add("splash-title--visible");
    });

    setTimeout(function () {
        if (subEl) subEl.classList.add("splash-sub--visible");
    }, 1400);

    setTimeout(function () {
        runAfterSubtitle();
    }, 4200);

    if (enterBtn) {
        enterBtn.addEventListener("click", function () {
            window.speechSynthesis.cancel();
            goHome();
        });
    }
})();
