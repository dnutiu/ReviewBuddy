/* ==========================================================================
   ReviewBuddy Documentation Site — Interactive Behaviors
   Zero-dependency ES module following Apple Design & Modern Web Guidance
   ========================================================================== */

// Conditional Popover API polyfill only when native support is missing
if (!Object.hasOwn(HTMLElement.prototype, "popover")) {
  import("https://unpkg.com/@oddbird/popover-polyfill@latest/dist/popover.min.js").catch(() => {});
}

// Centralized polite live announcer for copy feedback & interactive status
function getAnnouncer() {
  let el = document.getElementById("rb-live-announcer");
  if (!el) {
    el = document.createElement("div");
    el.id = "rb-live-announcer";
    el.className = "sr-live";
    el.setAttribute("aria-live", "polite");
    el.setAttribute("aria-atomic", "true");
    document.body.appendChild(el);
  }
  return el;
}

function announce(message) {
  const el = getAnnouncer();
  el.textContent = "";
  window.setTimeout(() => {
    el.textContent = message;
  }, 30);
}

/* --------------------------------------------------------------------------
   1. Two-State System-Aware Theme Toggle
   -------------------------------------------------------------------------- */
function initThemeToggle() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const toggleBtn = document.querySelector("[data-theme-toggle]");
  if (!meta || !toggleBtn) return;

  const osDark = window.matchMedia("(prefers-color-scheme: dark)");

  function getStoredScheme() {
    try {
      const value = localStorage.getItem("color-scheme");
      return value === "light" || value === "dark" ? value : null;
    } catch {
      return null;
    }
  }

  function applyScheme(value) {
    meta.content = value ?? "light dark";
  }

  function currentRenderedScheme() {
    const stored = getStoredScheme();
    if (stored) return stored;
    return osDark.matches ? "dark" : "light";
  }

  toggleBtn.addEventListener("click", () => {
    const rendered = currentRenderedScheme();
    const target = rendered === "dark" ? "light" : "dark";
    const system = osDark.matches ? "dark" : "light";

    if (target === system) {
      // Revert to system default instead of invisibly pinning
      try {
        localStorage.removeItem("color-scheme");
      } catch {
        // Ignore storage restrictions; still update the live document
      }
      applyScheme(null);
      announce(`Theme reset to system preference (${system}).`);
    } else {
      try {
        localStorage.setItem("color-scheme", target);
      } catch {
        // Ignore storage restrictions; still update the live document
      }
      applyScheme(target);
      announce(`Switched to ${target} theme.`);
    }
  });

  window.addEventListener("storage", (event) => {
    if (event.key === "color-scheme") {
      const next = event.newValue === "light" || event.newValue === "dark" ? event.newValue : null;
      applyScheme(next);
    }
  });
}

/* --------------------------------------------------------------------------
   2. Responsive Site Navigation (Measures natural width, zero hard breakpoints)
   -------------------------------------------------------------------------- */
function initNavbar() {
  const header = document.querySelector(".site-header");
  const inner = header?.querySelector(".header-inner");
  const menu = header?.querySelector(".site-menu");
  if (!header || !inner || !menu) return;

  let lastCollapsedWidth = 0;

  function measure() {
    const isCurrentlyWide = header.classList.contains("is-wide");
    const headerWidth = header.clientWidth;

    // While collapsed, only remeasure when header grows to avoid thrashing
    if (!isCurrentlyWide && headerWidth <= lastCollapsedWidth && lastCollapsedWidth > 0) {
      return;
    }

    const wasOpen = !isCurrentlyWide && menu.matches(":popover-open");
    header.classList.add("is-measuring", "is-wide");
    menu.removeAttribute("popover");

    const fitsInline = inner.scrollWidth <= inner.clientWidth + 1;

    if (fitsInline) {
      lastCollapsedWidth = 0;
    } else {
      header.classList.remove("is-wide");
      menu.setAttribute("popover", "auto");
      lastCollapsedWidth = headerWidth;
      if (wasOpen && typeof menu.showPopover === "function") {
        try {
          menu.showPopover();
        } catch {
          // Ignore if popover cannot reopen synchronously
        }
      }
    }

    requestAnimationFrame(() => {
      header.classList.remove("is-measuring");
    });
  }

  // Close mobile popover when clicking a same-page anchor link
  menu.addEventListener("click", (event) => {
    const link = event.target.closest("a");
    if (link && menu.hasAttribute("popover") && typeof menu.hidePopover === "function") {
      try {
        menu.hidePopover();
      } catch {
        // Ignore
      }
    }
  });

  const ro = new ResizeObserver(measure);
  ro.observe(header);
  ro.observe(menu);
  if (document.fonts?.ready) {
    document.fonts.ready.then(measure);
  }
  measure();

  // Soft scroll-edge elevation on sticky translucent chrome
  function onScroll() {
    header.classList.toggle("is-scrolled", window.scrollY > 8);
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

/* --------------------------------------------------------------------------
   3. Copy-to-Clipboard with Blur-Bridged Morphing Feedback
   -------------------------------------------------------------------------- */
function initCopyButtons() {
  document.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-copy]");
    if (!button) return;

    const codeWindow = button.closest(".code-window");
    const codeEl = codeWindow?.querySelector("pre code");
    const text = codeEl?.textContent ?? "";
    if (!text) return;

    let copied = false;
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      // Fallback for non-HTTPS local file previews
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        copied = document.execCommand("copy");
      } catch {
        copied = false;
      }
      ta.remove();
    }

    if (!copied) return;

    const label = button.querySelector(".copy-label");
    if (!label) return;

    if (button._resetTimer) {
      window.clearTimeout(button._resetTimer);
    }

    button.classList.add("is-transitioning");
    window.setTimeout(() => {
      label.textContent = "Copied";
      button.classList.remove("is-transitioning");
      button.classList.add("is-copied");
      announce("Code snippet copied to clipboard.");
    }, 90);

    button._resetTimer = window.setTimeout(() => {
      button.classList.add("is-transitioning");
      window.setTimeout(() => {
        label.textContent = "Copy";
        button.classList.remove("is-transitioning", "is-copied");
      }, 90);
    }, 1800);
  });
}

/* --------------------------------------------------------------------------
   4. Accessible Tabs (Roving tabindex, Arrow keys, hidden="until-found")
   -------------------------------------------------------------------------- */
function initTabs() {
  const tabGroups = document.querySelectorAll("[data-tabs]");

  for (const group of tabGroups) {
    const tablist = group.querySelector('[role="tablist"]');
    const tabs = Array.from(tablist?.querySelectorAll('[role="tab"]') ?? []);
    const panels = Array.from(group.querySelectorAll('[role="tabpanel"]'));
    if (!tablist || tabs.length === 0) continue;

    function selectTab(nextTab, { focus = false } = {}) {
      const targetId = nextTab.dataset.tabTarget;
      for (const tab of tabs) {
        const isSelected = tab === nextTab;
        tab.setAttribute("aria-selected", String(isSelected));
        tab.tabIndex = isSelected ? 0 : -1;
      }
      for (const panel of panels) {
        const isMatch = panel.id === targetId;
        if (isMatch) {
          panel.removeAttribute("hidden");
        } else {
          panel.hidden = "until-found";
        }
      }
      if (focus) {
        nextTab.focus();
      }
      nextTab.scrollIntoView({ block: "nearest", inline: "nearest" });
    }

    // Initialize tabindex
    const initial = tabs.find((t) => t.getAttribute("aria-selected") === "true") ?? tabs[0];
    for (const tab of tabs) {
      tab.tabIndex = tab === initial ? 0 : -1;
    }

    tablist.addEventListener("click", (event) => {
      const tab = event.target.closest('[role="tab"]');
      if (tab && tabs.includes(tab)) {
        selectTab(tab);
      }
    });

    tablist.addEventListener("keydown", (event) => {
      const currentIndex = tabs.indexOf(document.activeElement);
      if (currentIndex === -1) return;

      let nextIndex = null;
      if (event.key === "ArrowRight") nextIndex = (currentIndex + 1) % tabs.length;
      else if (event.key === "ArrowLeft") nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") nextIndex = 0;
      else if (event.key === "End") nextIndex = tabs.length - 1;

      if (nextIndex !== null) {
        event.preventDefault();
        selectTab(tabs[nextIndex], { focus: true });
      }
    });

    // Keep tabs synced when browser find-in-page reveals a hidden="until-found" panel
    for (const panel of panels) {
      panel.addEventListener("beforematch", () => {
        const ownerTab = tabs.find((t) => t.dataset.tabTarget === panel.id);
        if (ownerTab) selectTab(ownerTab);
      });
    }
  }
}

/* --------------------------------------------------------------------------
   5. Interactive Demo Walkthrough (Landing Page)
   -------------------------------------------------------------------------- */
function initDemoWalkthrough() {
  const buttons = Array.from(document.querySelectorAll("[data-demo-step]"));
  const caption = document.getElementById("demo-live-caption");
  if (buttons.length === 0 || !caption) return;

  for (const button of buttons) {
    button.addEventListener("click", () => {
      for (const b of buttons) {
        b.setAttribute("aria-pressed", String(b === button));
      }
      caption.textContent = button.dataset.demoCaption ?? "";
    });
  }
}

/* --------------------------------------------------------------------------
   6. Guide Page Sidebar Scrollspy
   -------------------------------------------------------------------------- */
function initScrollspy() {
  const navLinks = Array.from(document.querySelectorAll(".sidebar-nav a[href^='#']"));
  if (navLinks.length === 0) return;

  const sections = navLinks
    .map((link) => {
      const id = link.getAttribute("href").slice(1);
      return { link, target: document.getElementById(id) };
    })
    .filter((entry) => entry.target);

  if (sections.length === 0) return;

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          for (const item of sections) {
            item.link.classList.toggle("is-active", item.target === entry.target);
          }
        }
      }
    },
    { rootMargin: "-20% 0px -65% 0px", threshold: 0 }
  );

  for (const item of sections) {
    observer.observe(item.target);
  }
}

/* --------------------------------------------------------------------------
   7. Subtle Scroll Reveals (Respects prefers-reduced-motion)
   -------------------------------------------------------------------------- */
function initReveal() {
  const targets = document.querySelectorAll("[data-reveal]");
  if (targets.length === 0) return;

  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    for (const el of targets) el.classList.add("is-visible");
    return;
  }

  document.documentElement.classList.add("js-ready");

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      }
    },
    { rootMargin: "0px 0px -40px 0px", threshold: 0.08 }
  );

  for (const el of targets) {
    observer.observe(el);
  }
}

/* --------------------------------------------------------------------------
   8. Interactive Provider Configurator (providers.html)
   Exact fields verified against src/reviewbuddy/config.py & README.md
   -------------------------------------------------------------------------- */
const PROVIDERS = {
  openai: {
    name: "OpenAI",
    provider: "openai",
    defaultId: "gpt-6-luna",
    supportsReasoning: true,
    defaultReasoning: "medium",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "API key",
    docsUrl: "https://developers.openai.com/api/docs/models/gpt-6-luna",
    docsLabel: "GPT-6 Luna model reference",
    summary:
      "The default cloud provider in ReviewBuddy's documentation. Supports reasoning effort levels (low, medium, high) and tool calling for inspecting repository files.",
    envLines: ["OPENAI_API_KEY=your_openai_api_key"],
    note: "Remove legacy OPENAI_MODEL from .env when switching providers through configuration.yaml.",
  },
  anthropic: {
    name: "Anthropic",
    provider: "anthropic",
    defaultId: "claude-opus-5-5",
    supportsReasoning: true,
    defaultReasoning: "medium",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "API key",
    docsUrl: "https://platform.claude.com/docs/en/about-claude/models/overview",
    docsLabel: "Claude model IDs",
    summary:
      "Run Claude models such as Claude Opus 5.5 with configurable reasoning effort and full tool-calling support for reading Git blobs and diff hunks.",
    envLines: ["ANTHROPIC_API_KEY=your_anthropic_api_key"],
    note: "Omit reasoning_effort to fall back to Anthropic's default thinking behavior.",
  },
  google: {
    name: "Google Gemini",
    provider: "google",
    defaultId: "gemini-4-neon",
    supportsReasoning: true,
    defaultReasoning: "medium",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "API key",
    docsUrl: "https://aistudio.google.com/docs/models/gemini-4-neon",
    docsLabel: "Gemini 4 Neon model reference",
    summary:
      "Use Gemini 4 Neon via a paid Gemini API project with adjustable reasoning effort and large context capacity for multi-file merge requests.",
    envLines: ["GOOGLE_API_KEY=your_google_api_key"],
    note: "Use an API key from a paid Gemini API project to avoid free-tier rate limits during concurrent MR reviews.",
  },
  "google-vertex": {
    name: "Google Vertex AI",
    provider: "google-vertex",
    defaultId: "gemini-4-neon",
    supportsReasoning: true,
    defaultReasoning: "medium",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "GCP ADC",
    docsUrl: "https://cloud.google.com/vertex-ai/generative-ai/docs/models",
    docsLabel: "Vertex AI model reference",
    summary:
      "Run Gemini or Claude (claude-*) models on Google Cloud Vertex AI using Application Default Credentials (Workload Identity, GCE/GKE metadata, or a mounted service account JSON file).",
    envLines: [
      "GOOGLE_CLOUD_PROJECT=your-gcp-project-id",
      "GOOGLE_CLOUD_LOCATION=global",
      "# Optional when not using Workload Identity or GCE/GKE metadata:",
      "# GOOGLE_APPLICATION_CREDENTIALS=/etc/reviewbuddy/gcp-credentials.json",
    ],
    note: "Gemini models use LangChain's ChatGoogleGenerativeAI Vertex AI backend; model IDs starting with claude- route to ChatAnthropic backed by anthropic.AnthropicVertex.",
  },
  deepseek: {
    name: "DeepSeek",
    provider: "deepseek",
    defaultId: "deepseek-v4-pro",
    supportsReasoning: true,
    defaultReasoning: "high",
    defaultTimeout: 90,
    defaultContext: "1000000",
    defaultMaxOutput: "393216",
    authBadge: "API key",
    docsUrl: "https://api-docs.deepseek.com/",
    docsLabel: "DeepSeek API docs",
    summary:
      "Supports deepseek-v4-pro and deepseek-flash. ReviewBuddy defaults DeepSeek to 1M context tokens and 384K max output tokens; override either if using a smaller model.",
    envLines: ["DEEPSEEK_API_KEY=your_deepseek_api_key"],
    note: "DeepSeek treats reasoning_effort: medium as high (its default effort).",
  },
  ollama: {
    name: "Ollama (Local)",
    provider: "ollama",
    defaultId: "gpt-oss:20b",
    supportsReasoning: false,
    defaultReasoning: "",
    defaultTimeout: 180,
    defaultContext: "65536",
    defaultMaxOutput: "",
    authBadge: "No API key",
    docsUrl: "https://ollama.com/library/gpt-oss",
    docsLabel: "Ollama model library",
    summary:
      "Keep source code completely on-premises with a local Ollama server. Needs no API key; defaults to http://localhost:11434 and passes context_tokens directly as num_ctx.",
    envLines: [
      "# Point Docker Desktop containers to Ollama on your host:",
      "OLLAMA_HOST=http://host.docker.internal:11434",
    ],
    note: "Run `ollama pull gpt-oss:20b` first, and configure enough context length on the Ollama server for patches, instructions, and tool outputs.",
  },
  mistral: {
    name: "Mistral",
    provider: "mistral",
    defaultId: "mistral-large-latest",
    supportsReasoning: false,
    defaultReasoning: "",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "API key",
    docsUrl: "https://docs.langchain.com/oss/python/integrations/chat/mistralai",
    docsLabel: "LangChain Mistral setup",
    summary:
      "Connect directly to Mistral Large through LangChain's native Mistral adapter. Uses the selected model's default reasoning behavior.",
    envLines: ["MISTRAL_API_KEY=your_mistral_api_key"],
    note: "Choose a Mistral model with reliable function calling so the agent can call read_file, list_files, and read_patch.",
  },
  xai: {
    name: "xAI",
    provider: "xai",
    defaultId: "grok-4.5",
    supportsReasoning: true,
    defaultReasoning: "",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "API key",
    docsUrl: "https://docs.langchain.com/oss/python/integrations/chat/xai",
    docsLabel: "LangChain xAI setup",
    summary:
      "Run Grok 4.5 for GitLab reviews with optional reasoning effort configuration and native tool calling.",
    envLines: ["XAI_API_KEY=your_xai_api_key"],
    note: "Omit reasoning_effort to use the model's default reasoning settings.",
  },
  "aws-bedrock": {
    name: "AWS Bedrock",
    provider: "aws-bedrock",
    defaultId: "amazon.nova-pro-v1:0",
    supportsReasoning: false,
    defaultReasoning: "",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "IAM / Boto3",
    docsUrl: "https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-pro.html",
    docsLabel: "Amazon Nova Pro model card",
    summary:
      "Authenticate through Boto3's standard credential chain — local AWS profiles, ECS/EKS workload IAM roles, or explicit Compose environment variables.",
    envLines: [
      "AWS_DEFAULT_REGION=us-east-1",
      "# Optional explicit credentials (omit when using IAM roles or AWS profiles):",
      "# AWS_ACCESS_KEY_ID=your_access_key",
      "# AWS_SECRET_ACCESS_KEY=your_secret_key",
      "# AWS_SESSION_TOKEN=optional_temporary_token",
    ],
    note: "The IAM principal needs bedrock:InvokeModel permission for the selected model or inference profile. AWS_REGION is also accepted.",
  },
  openrouter: {
    name: "OpenRouter",
    provider: "openrouter",
    defaultId: "openai/gpt-5-mini",
    supportsReasoning: true,
    defaultReasoning: "medium",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "API key",
    docsUrl: "https://openrouter.ai/openai/gpt-5-mini",
    docsLabel: "OpenRouter catalog",
    summary:
      "Route reviews to any model in the OpenRouter catalog using its full vendor/model ID. Supports reasoning_effort when the upstream model exposes it.",
    envLines: ["OPENROUTER_API_KEY=your_openrouter_api_key"],
    note: "Make sure the selected OpenRouter route supports both tool calling and structured JSON outputs.",
  },
  "azure-openai": {
    name: "Azure OpenAI",
    provider: "azure-openai",
    defaultId: "my-gpt-4-1-mini-deployment",
    supportsReasoning: true,
    defaultReasoning: "",
    defaultTimeout: 90,
    defaultContext: "",
    defaultMaxOutput: "",
    authBadge: "Key + Endpoint",
    docsUrl: "https://docs.langchain.com/oss/python/integrations/chat/azure_chat_openai",
    docsLabel: "LangChain Azure OpenAI setup",
    summary:
      "Target your enterprise Azure OpenAI deployment. Set model.id to your exact Azure deployment name and supply your resource endpoint.",
    envLines: [
      "AZURE_OPENAI_API_KEY=your_azure_openai_api_key",
      "AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com",
      "AZURE_OPENAI_API_VERSION=2024-10-21",
    ],
    note: "AZURE_OPENAI_API_VERSION defaults to 2024-10-21 if omitted.",
  },
};

function initProviderConfigurator() {
  const root = document.querySelector("[data-provider-configurator]");
  if (!root) return;

  const choiceButtons = Array.from(root.querySelectorAll("[data-provider-choice]"));
  const modelIdInput = root.querySelector("#cfg-model-id");
  const timeoutInput = root.querySelector("#cfg-timeout");
  const contextInput = root.querySelector("#cfg-context");
  const reasoningButtons = Array.from(root.querySelectorAll("[data-reasoning]"));
  const modeButtons = Array.from(root.querySelectorAll("[data-config-mode]"));
  const reasoningHint = root.querySelector("#cfg-reasoning-hint");

  const metaName = root.querySelector("#cfg-meta-name");
  const metaBadge = root.querySelector("#cfg-meta-badge");
  const metaSummary = root.querySelector("#cfg-meta-summary");
  const metaNote = root.querySelector("#cfg-meta-note");
  const metaDocs = root.querySelector("#cfg-meta-docs");

  const yamlCode = root.querySelector("#cfg-yaml-code");
  const yamlFilename = root.querySelector("#cfg-yaml-filename");
  const envCode = root.querySelector("#cfg-env-code");

  const state = {
    providerKey: "openai",
    modelId: PROVIDERS.openai.defaultId,
    reasoning: PROVIDERS.openai.defaultReasoning,
    timeout: String(PROVIDERS.openai.defaultTimeout),
    contextTokens: PROVIDERS.openai.defaultContext,
    maxOutputTokens: PROVIDERS.openai.defaultMaxOutput,
    mode: "yaml", // "yaml" | "compose-override"
  };

  function selectProvider(key) {
    const spec = PROVIDERS[key];
    if (!spec) return;
    state.providerKey = key;
    state.modelId = spec.defaultId;
    state.reasoning = spec.supportsReasoning ? spec.defaultReasoning : "";
    state.timeout = String(spec.defaultTimeout);
    state.contextTokens = spec.defaultContext;
    state.maxOutputTokens = spec.defaultMaxOutput;

    modelIdInput.value = state.modelId;
    timeoutInput.value = state.timeout;
    contextInput.value = state.contextTokens;

    for (const btn of choiceButtons) {
      btn.setAttribute("aria-pressed", String(btn.dataset.providerChoice === key));
    }

    render();
  }

  function render() {
    const spec = PROVIDERS[state.providerKey];

    // Update metadata card
    metaName.textContent = spec.name;
    metaBadge.textContent = spec.authBadge;
    metaSummary.textContent = spec.summary;
    metaNote.textContent = spec.note;
    metaDocs.href = spec.docsUrl;
    metaDocs.textContent = spec.docsLabel;

    // Reasoning effort availability
    for (const btn of reasoningButtons) {
      const val = btn.dataset.reasoning;
      const disabled = !spec.supportsReasoning && val !== "";
      btn.disabled = disabled;
      btn.setAttribute("aria-pressed", String((spec.supportsReasoning ? state.reasoning : "") === val));
    }
    reasoningHint.textContent = spec.supportsReasoning
      ? "Optional: low, medium, or high when supported by your chosen model."
      : `${spec.name} uses the selected model's default reasoning behavior.`;

    // Mode buttons
    for (const btn of modeButtons) {
      btn.setAttribute("aria-pressed", String(btn.dataset.configMode === state.mode));
    }

    const cleanId = (state.modelId || spec.defaultId).trim();
    const timeoutNum = Number(state.timeout);
    const contextNum = Number(state.contextTokens);
    const maxOutNum = Number(state.maxOutputTokens);

    if (state.mode === "yaml") {
      yamlFilename.textContent = "configuration.yaml";
      const lines = [
        "model:",
        `  provider: ${spec.provider}`,
        `  id: ${cleanId}`,
      ];
      if (spec.supportsReasoning && state.reasoning) {
        lines.push(`  reasoning_effort: ${state.reasoning}`);
      }
      if (Number.isInteger(contextNum) && contextNum > 0) {
        lines.push(`  context_tokens: ${contextNum}`);
      }
      if (Number.isInteger(maxOutNum) && maxOutNum > 0) {
        lines.push(`  max_output_tokens: ${maxOutNum}`);
      }
      if (!Number.isNaN(timeoutNum) && timeoutNum > 0 && timeoutNum !== 90) {
        lines.push(`  timeout_seconds: ${timeoutNum}`);
      }
      yamlCode.textContent = lines.join("\n");

      const envLines = [
        "GITLAB_URL=https://gitlab.example.com",
        "GITLAB_TOKEN=your_gitlab_personal_access_token",
        "",
        ...spec.envLines,
      ];
      envCode.textContent = envLines.join("\n");
    } else {
      yamlFilename.textContent = "configuration.yaml (base kept intact)";
      yamlCode.textContent =
        "# Keep your existing configuration.yaml untouched.\n" +
        "# Pydantic Settings applies MODEL__* overrides from .env\n" +
        "# with higher precedence than YAML.";

      const envLines = [
        "GITLAB_URL=https://gitlab.example.com",
        "GITLAB_TOKEN=your_gitlab_personal_access_token",
        "",
        `MODEL__PROVIDER=${spec.provider}`,
        `MODEL__ID=${cleanId}`,
      ];
      if (spec.supportsReasoning && state.reasoning) {
        envLines.push(`MODEL__REASONING_EFFORT=${state.reasoning}`);
      }
      if (Number.isInteger(contextNum) && contextNum > 0) {
        envLines.push(`MODEL__CONTEXT_TOKENS=${contextNum}`);
      }
      if (!Number.isNaN(timeoutNum) && timeoutNum > 0 && timeoutNum !== 90) {
        envLines.push(`MODEL__TIMEOUT_SECONDS=${timeoutNum}`);
      }
      envLines.push("", ...spec.envLines);
      envCode.textContent = envLines.join("\n");
    }
  }

  for (const btn of choiceButtons) {
    btn.addEventListener("click", () => {
      const key = btn.dataset.providerChoice;
      selectProvider(key);
      if (window.history?.replaceState) {
        window.history.replaceState(null, "", `#${key}`);
      }
    });
  }

  modelIdInput.addEventListener("input", () => {
    state.modelId = modelIdInput.value;
    render();
  });

  timeoutInput.addEventListener("input", () => {
    state.timeout = timeoutInput.value;
    render();
  });

  contextInput.addEventListener("input", () => {
    state.contextTokens = contextInput.value;
    render();
  });

  for (const btn of reasoningButtons) {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.reasoning = btn.dataset.reasoning;
      render();
    });
  }

  for (const btn of modeButtons) {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.configMode;
      render();
    });
  }

  // Deep-link support (e.g. providers.html#ollama)
  const hashKey = window.location.hash.replace(/^#/, "");
  if (hashKey && PROVIDERS[hashKey]) {
    selectProvider(hashKey);
  } else {
    selectProvider("openai");
  }
}

/* --------------------------------------------------------------------------
   Boot
   -------------------------------------------------------------------------- */
initThemeToggle();
initNavbar();
initCopyButtons();
initTabs();
initDemoWalkthrough();
initScrollspy();
initReveal();
initProviderConfigurator();
