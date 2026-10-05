/* DubSync AI - Enterprise Video Dubbing & Lip Sync Frontend */

document.addEventListener("DOMContentLoaded", () => {
  // ----------------------------------------------------
  // 1. Welcome Splash Screen Intro & Auto-Transition
  // ----------------------------------------------------
  const welcomeSplash = document.getElementById("welcomeSplash");
  const skipWelcomeBtn = document.getElementById("skipWelcomeBtn");

  function dismissWelcomeSplash() {
    if (welcomeSplash && !welcomeSplash.classList.contains("fade-out")) {
      welcomeSplash.classList.add("fade-out");
      setTimeout(() => {
        welcomeSplash.style.display = "none";
      }, 600);
    }
  }

  if (welcomeSplash) {
    // Check if user has already been welcomed in this browser session
    const hasWelcomed = sessionStorage.getItem("dubsync_welcomed");
    if (hasWelcomed) {
      welcomeSplash.style.display = "none";
    } else {
      sessionStorage.setItem("dubsync_welcomed", "true");
      // Auto-transition to home page after 1.8 seconds
      setTimeout(() => {
        dismissWelcomeSplash();
      }, 1800);
    }

    skipWelcomeBtn?.addEventListener("click", () => {
      dismissWelcomeSplash();
    });
  }

  // ----------------------------------------------------
  // 2. Navigation Scroll Effect & Active Highlight
  // ----------------------------------------------------
  const navbar = document.querySelector(".navbar-custom");

  window.addEventListener("scroll", () => {
    if (window.scrollY > 50) {
      navbar?.classList.add("scrolled");
    } else {
      navbar?.classList.remove("scrolled");
    }
  });

  const currentPath = window.location.pathname;
  const navLinks = document.querySelectorAll(".navbar-custom .nav-link");

  navLinks.forEach((link) => {
    const href = link.getAttribute("href");
    if (
      href === currentPath ||
      (currentPath === "/" && href === "/home") ||
      (currentPath.includes("upload") && href.includes("upload")) ||
      (currentPath.includes("history") && href.includes("history")) ||
      (currentPath.includes("about") && href.includes("about"))
    ) {
      navLinks.forEach((l) => l.classList.remove("active"));
      link.classList.add("active");
    }
  });

  // ----------------------------------------------------
  // 3. SyncStudio Real-Time Processing Engine (studio.html only)
  // ----------------------------------------------------
  const dubbingWorkspace = document.getElementById("dubbingWorkspace");
  if (dubbingWorkspace) {
    const uploadZone = document.getElementById("uploadZone");
    const fileInput = document.getElementById("fileInput");
    const videoUrlInput = document.getElementById("videoUrlInput");
    const targetLangSelect = document.getElementById("targetLang");
    const emailNotificationInput = document.getElementById("emailNotification");
    const startDubbingBtn = document.getElementById("startDubbingBtn");

    const uploadCard = document.getElementById("uploadCard");
    const pipelineSection = document.getElementById("pipelineSection");
    const syncStudioSection = document.getElementById("syncStudioSection");

    const progressFill = document.getElementById("overallProgressFill");
    const progressText = document.getElementById("overallProgressText");
    const pipelineSpinner = document.getElementById("pipelineSpinner");
    const pipelineTitleText = document.getElementById("pipelineTitleText");
    const consoleLogs = document.getElementById("consoleLogs");
    const segmentBadge = document.getElementById("segmentBadge");
    const segmentsSection = document.getElementById("segmentsSection");
    const segmentsList = document.getElementById("segmentsList");

    const originalVideo = document.getElementById("originalVideo");
    const dubbedVideo = document.getElementById("dubbedVideo");
    const directDownloadBtn = document.getElementById("directDownloadBtn");
    const resetStudioBtn = document.getElementById("resetStudioBtn");
    const outputLanguageBadge = document.getElementById("outputLanguageBadge");
    const bleuScoreElem = document.getElementById("bleuScore");
    const syncConfidenceElem = document.getElementById("syncConfidence");

    let selectedFile = null;
    let activeJobId = null;
    let pollTimer = null;

    // File Drag & Drop events
    if (uploadZone) {
      ["dragenter", "dragover"].forEach((eventName) => {
        uploadZone.addEventListener(eventName, (e) => {
          e.preventDefault();
          uploadZone.style.borderColor = "var(--primary)";
          uploadZone.style.background = "rgba(99, 102, 241, 0.08)";
        });
      });

      ["dragleave", "drop"].forEach((eventName) => {
        uploadZone.addEventListener(eventName, (e) => {
          e.preventDefault();
          uploadZone.style.borderColor = "rgba(255, 255, 255, 0.15)";
          uploadZone.style.background = "rgba(255, 255, 255, 0.02)";
        });
      });

      uploadZone.addEventListener("drop", (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
          onFileSelected(files[0]);
        }
      });

      fileInput?.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
          onFileSelected(e.target.files[0]);
        }
      });
    }

    function onFileSelected(file) {
      selectedFile = file;
      const title = document.getElementById("uploadPromptTitle");
      const sub = document.getElementById("uploadPromptSubtitle");
      if (title) title.innerHTML = `<i class="bi bi-file-earmark-check text-success me-2"></i> Selected: <strong class="text-white">${file.name}</strong>`;
      if (sub) sub.textContent = `Size: ${(file.size / (1024 * 1024)).toFixed(2)} MB | Ready for autonomous localization`;
    }

    // Trigger Real-Time Job Submission
    startDubbingBtn?.addEventListener("click", async () => {
      const videoUrl = videoUrlInput?.value.trim() || "";

      if (!selectedFile && !videoUrl) {
        appendLog("Please select a video file or enter a valid video URL.", "warning");
        return;
      }

      const formData = new FormData();
      formData.append("source_language", "en");
      formData.append("source_accent", "universal");
      const qualityProfileVal = document.querySelector('input[name="quality_profile"]:checked')?.value || 
                                document.getElementById("qualityProfile")?.value || 
                                "fast";
      formData.append("quality_profile", qualityProfileVal);
      formData.append("save_to_history", "true");

      const email = emailNotificationInput?.value.trim();
      if (email) formData.append("email", email);

      if (videoUrl) {
        formData.append("video_url", videoUrl);
        formData.append("input_mode", "url");
      } else if (selectedFile) {
        formData.append("video", selectedFile);
        formData.append("input_mode", "file");
      }

      // Switch UI to active pipeline state
      uploadCard?.classList.add("d-none");
      dubbingWorkspace?.classList.remove("d-none");
      pipelineSection?.classList.remove("d-none");
      syncStudioSection?.classList.add("d-none");

      if (consoleLogs) consoleLogs.innerHTML = "";
      appendLog("Submitting video to autonomous AI dubbing engine...", "info");
      updateProgressBar(5, "Submitting Video");

      try {
        startDubbingBtn.disabled = true;
        const res = await fetch("/api/jobs", {
          method: "POST",
          body: formData
        });

        const data = await res.json();
        if (!res.ok || !data.success) {
          throw new Error(data.error || "Failed to start dubbing job.");
        }

        activeJobId = data.job_id;
        appendLog(`Job initiated successfully! Session ID: ${activeJobId}`, "success");
        
        // If local file, set preview source
        if (selectedFile && originalVideo) {
          originalVideo.src = URL.createObjectURL(selectedFile);
        }

        // Start Real-time live status polling
        startStatusPolling(activeJobId);

      } catch (err) {
        console.error(err);
        appendLog(`Error starting pipeline: ${err.message}`, "error");
        uploadCard?.classList.remove("d-none");
        dubbingWorkspace?.classList.add("d-none");
        startDubbingBtn.disabled = false;
      }
    });

  // ----------------------------------------------------
  // 4. Real-Time Status & Log Polling
  // ----------------------------------------------------
  function startStatusPolling(jobId) {
    if (pollTimer) clearInterval(pollTimer);

    let loggedStepCount = 0;

    pollTimer = setInterval(async () => {
      try {
        // 1. Fetch Job Status
        const statusRes = await fetch(`/api/jobs/${jobId}/status`);
        const statusData = await statusRes.json();

        if (statusData.success && statusData.job) {
          const job = statusData.job;
          updateProgressBar(job.progress, job.current_step);
          updateStepIndicators(job.status);

          // Handle >10 min segmentation badge
          if (job.is_segmented && segmentBadge) {
            segmentBadge.classList.remove("d-none");
          }

          // 2. Fetch Job Logs
          const logsRes = await fetch(`/api/jobs/${jobId}/logs`);
          const logsData = await logsRes.json();
          if (logsData.success && logsData.logs && logsData.logs.length > loggedStepCount) {
            for (let i = loggedStepCount; i < logsData.logs.length; i++) {
              const logEntry = logsData.logs[i];
              appendLog(`[${logEntry.step_name}] ${logEntry.message}`, logEntry.status === "failed" ? "error" : "info");
            }
            loggedStepCount = logsData.logs.length;
          }

          // 3. Check for Completion or Failure
          if (job.status === "completed") {
            clearInterval(pollTimer);
            onPipelineCompleted(job);
          } else if (job.status === "failed") {
            clearInterval(pollTimer);
            onPipelineFailed(job.error_message || "Unknown error during AI processing.");
          }
        }
      } catch (e) {
        console.warn("Polling status error:", e);
      }
    }, 1200);
  }

  function updateProgressBar(percent, text) {
    if (progressFill) progressFill.style.width = `${percent}%`;
    if (progressText) progressText.textContent = `${percent}%`;
    if (pipelineTitleText) pipelineTitleText.textContent = text || "Processing...";
  }

  function updateStepIndicators(status) {
    const s = (status || "").toLowerCase();
    const statusToStep = {
      "queued": 1,
      "uploading": 1,
      "checking_length": 1,
      "extracting_audio": 2,
      "transcribing": 3,
      "translating": 4,
      "detecting_pauses": 5,
      "aligning_pauses": 5,
      "generating_speech": 6,
      "synthesizing_speech": 6,
      "aligning_audio": 7,
      "timing_adjustment": 7,
      "lip_sync": 8,
      "merging_lipsync": 8,
      "finalizing": 9,
      "completed": 10
    };

    const currentStepNum = statusToStep[s] || 1;

    for (let i = 1; i <= 8; i++) {
      const stepElem = document.getElementById(`step${i}`);
      if (!stepElem) continue;
      const badge = stepElem.querySelector(".badge");

      if (i < currentStepNum || status === "completed") {
        stepElem.className = "pipeline-step p-2 rounded glass-card border-success";
        if (badge) {
          badge.className = "badge bg-success";
          badge.textContent = "Done";
        }
      } else if (i === currentStepNum) {
        stepElem.className = "pipeline-step p-2 rounded glass-card border-info";
        if (badge) {
          badge.className = "badge bg-info text-dark";
          badge.textContent = "Active";
        }
      } else {
        stepElem.className = "pipeline-step p-2 rounded glass-card";
        if (badge) {
          badge.className = "badge bg-secondary text-white-50";
          badge.textContent = "Pending";
        }
      }
    }
  }

  function appendLog(message, type = "info") {
    if (!consoleLogs) return;
    const timeStr = new Date().toLocaleTimeString();
    const entry = document.createElement("div");
    entry.className = "mb-1";

    let color = "#e2e8f0";
    if (type === "success") color = "#4ade80";
    if (type === "error") color = "#f87171";
    if (type === "warning") color = "#fbbf24";

    entry.innerHTML = `<span style="color: #64748b;">[${timeStr}]</span> <span style="color: ${color};">${message}</span>`;
    consoleLogs.appendChild(entry);
    consoleLogs.scrollTop = consoleLogs.scrollHeight;
  }

  function onPipelineCompleted(job) {
    if (pipelineSpinner) pipelineSpinner.classList.add("d-none");
    updateProgressBar(100, "Module 8: Complete - Video Dubbed");
    appendLog("Video localization and lip synchronization completed successfully!", "success");

    // Reveal video workspace
    syncStudioSection?.classList.remove("d-none");

    // Setup dubbed video player
    if (dubbedVideo && job.output_video_url) {
      dubbedVideo.src = job.output_video_url;
    }

    if (directDownloadBtn && job.output_video_url) {
      directDownloadBtn.href = job.output_video_url;
    }

    if (outputLanguageBadge) {
      outputLanguageBadge.textContent = job.target_language === "hi" ? "Target: Hindi (हिंदी)" : "Target: Kannada (ಕನ್ನಡ)";
    }

    if (bleuScoreElem && job.bleu_score) {
      bleuScoreElem.textContent = `${job.bleu_score} BLEU`;
    }

    if (syncConfidenceElem && job.lse_score) {
      syncConfidenceElem.textContent = `${job.lse_score}% LSE`;
    }

    // Handle Segments for videos > 10 min
    if (job.is_segmented && job.segments && job.segments.length > 0 && segmentsSection && segmentsList) {
      segmentsSection.classList.remove("d-none");
      segmentsList.innerHTML = "";
      job.segments.forEach((seg) => {
        const btn = document.createElement("a");
        btn.className = "btn btn-outline-warning btn-sm d-inline-flex align-items-center gap-1";
        btn.href = `/download/${job.id}`;
        btn.innerHTML = `<i class="bi bi-play-circle"></i> Segment ${seg.segment_index} (${Math.round(seg.duration)}s)`;
        segmentsList.appendChild(btn);
      });
    }

    // Synchronize play/pause between the two players
    if (originalVideo && dubbedVideo) {
      originalVideo.onplay = () => dubbedVideo.play();
      originalVideo.onpause = () => dubbedVideo.pause();
      originalVideo.onseeking = () => {
        dubbedVideo.currentTime = originalVideo.currentTime;
      };
    }
  }

  function onPipelineFailed(errorMessage) {
    if (pipelineSpinner) pipelineSpinner.classList.add("d-none");
    appendLog(`Pipeline error: ${errorMessage}`, "error");
    console.error(`AI Processing Failed: ${errorMessage}`);
  }

  // Reset Studio Button
  resetStudioBtn?.addEventListener("click", () => {
    location.reload();
  });
}

  // ----------------------------------------------------
  // 4. Hero Interactive Particle Background Canvas
  // ----------------------------------------------------
  const heroCanvas = document.getElementById("heroParticlesCanvas");
  if (heroCanvas) {
    const ctx = heroCanvas.getContext("2d");
    let width = (heroCanvas.width = heroCanvas.parentElement.offsetWidth || window.innerWidth);
    let height = (heroCanvas.height = heroCanvas.parentElement.offsetHeight || 600);

    const particles = [];
    const particleCount = window.innerWidth < 768 ? 25 : 45;
    let mouse = { x: null, y: null, radius: 120 };

    window.addEventListener("resize", () => {
      if (heroCanvas.parentElement) {
        width = heroCanvas.width = heroCanvas.parentElement.offsetWidth;
        height = heroCanvas.height = heroCanvas.parentElement.offsetHeight;
      }
    });

    const heroSection = document.querySelector(".hero-section");
    if (heroSection) {
      heroSection.addEventListener("mousemove", (e) => {
        const rect = heroCanvas.getBoundingClientRect();
        mouse.x = e.clientX - rect.left;
        mouse.y = e.clientY - rect.top;
      });

      heroSection.addEventListener("mouseleave", () => {
        mouse.x = null;
        mouse.y = null;
      });
    }

    class Particle {
      constructor() {
        this.x = Math.random() * width;
        this.y = Math.random() * height;
        this.vx = (Math.random() - 0.5) * 0.8;
        this.vy = (Math.random() - 0.5) * 0.8;
        this.radius = Math.random() * 2 + 1;
        this.baseRadius = this.radius;
      }

      update() {
        this.x += this.vx;
        this.y += this.vy;

        if (this.x < 0 || this.x > width) this.vx *= -1;
        if (this.y < 0 || this.y > height) this.vy *= -1;

        if (mouse.x !== null && mouse.y !== null) {
          const dx = mouse.x - this.x;
          const dy = mouse.y - this.y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < mouse.radius) {
            const angle = Math.atan2(dy, dx);
            const force = (mouse.radius - dist) / mouse.radius;
            this.x -= Math.cos(angle) * force * 2;
            this.y -= Math.sin(angle) * force * 2;
          }
        }
      }

      draw(isLight) {
        ctx.beginPath();
        ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
        ctx.fillStyle = isLight ? "rgba(21, 128, 61, 0.6)" : "rgba(119, 221, 119, 0.7)";
        ctx.fill();
      }
    }

    for (let i = 0; i < particleCount; i++) {
      particles.push(new Particle());
    }

    function animateParticles() {
      ctx.clearRect(0, 0, width, height);
      const isLight = document.body.classList.contains("light-theme");

      for (let i = 0; i < particles.length; i++) {
        particles[i].update();
        particles[i].draw(isLight);

        for (let j = i + 1; j < particles.length; j++) {
          const dx = particles[i].x - particles[j].x;
          const dy = particles[i].y - particles[j].y;
          const dist = Math.sqrt(dx * dx + dy * dy);

          if (dist < 110) {
            const alpha = (1 - dist / 110) * (isLight ? 0.25 : 0.35);
            ctx.beginPath();
            ctx.moveTo(particles[i].x, particles[i].y);
            ctx.lineTo(particles[j].x, particles[j].y);
            ctx.strokeStyle = isLight
              ? `rgba(2, 132, 199, ${alpha})`
              : `rgba(6, 182, 212, ${alpha})`;
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }
      }

      requestAnimationFrame(animateParticles);
    }

    animateParticles();
  }
});
