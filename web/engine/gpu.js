// Getting a WebGPU device, and small helpers for buffers and pipelines.

export async function initGPU() {
  if (!navigator.gpu) {
    throw new Error("This browser doesn't support WebGPU. Try a recent Chrome or Edge.");
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No GPU adapter available.");

  // Ask for the optional features we can use, and for the adapter's largest limits:
  // the default limits (128 MB per buffer binding) are too small for a 311 MB embedding table.
  const wanted = ["subgroups", "shader-f16", "timestamp-query"];
  const features = wanted.filter((f) => adapter.features.has(f));
  const L = adapter.limits;
  const device = await adapter.requestDevice({
    requiredFeatures: features,
    requiredLimits: {
      maxBufferSize: L.maxBufferSize,
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
      maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
      maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX: L.maxComputeWorkgroupSizeX,
    },
  });
  device.lost.then((info) => console.error("WebGPU device lost:", info.message));
  device.addEventListener?.("uncapturederror", (e) => console.error("WebGPU error:", e.error.message));
  const info = adapter.info || {};
  return { device, adapter, features: new Set(features), info };
}

export class GPU {
  constructor({ device, features, info }) {
    this.device = device;
    this.features = features;
    this.info = info;
    this.pipelines = new Map();
  }

  buffer(size, usage = GPUBufferUsage.STORAGE, label = "") {
    return this.device.createBuffer({
      size: Math.max(16, Math.ceil(size / 16) * 16),
      usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      label,
    });
  }

  write(buffer, data, offset = 0) {
    this.device.queue.writeBuffer(buffer, offset, data);
  }

  // Compile a compute shader once and reuse it. `key` names the variant.
  async pipeline(key, code) {
    if (this.pipelines.has(key)) return this.pipelines.get(key);
    const module = this.device.createShaderModule({ code, label: key });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) {
      const lines = code.split("\n");
      const msg = errors.map((m) => `${key}:${m.lineNum}: ${m.message}\n  ${lines[m.lineNum - 1] ?? ""}`).join("\n");
      throw new Error(`Shader didn't compile:\n${msg}`);
    }
    const p = await this.device.createComputePipelineAsync({
      layout: "auto",
      compute: { module, entryPoint: "main" },
      label: key,
    });
    this.pipelines.set(key, p);
    return p;
  }

  // entries: list of buffers, or {buffer, offset, size} objects, in binding order 0, 1, 2...
  bindGroup(pipeline, entries, label = "") {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((e, i) => ({ binding: i, resource: e.buffer ? e : { buffer: e } })),
      label,
    });
  }

  // Copy a GPU buffer back to the CPU. Slow-ish (waits for the GPU), so only for results and tests.
  async read(buffer, size, offset = 0, Type = Float32Array) {
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, offset, staging, 0, size);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Type(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return out;
  }
}

// Format a JS number as a WGSL f32 literal (WGSL needs a decimal point or an exponent).
export function f32(x) {
  const s = String(x);
  return /[.eE]/.test(s) ? s : s + ".0";
}
